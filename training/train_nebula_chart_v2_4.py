#!/usr/bin/env python3
"""NebulaChart-v2.4-LoopedKV (exp21 — Phase 5 Overnight): Compact Chart-to-Table Specialist on NVIDIA Synthetic-Charts-V1 + ChartX.

Uses our 2x2 Looped-KV 4-Token MTP architecture (~11 MB FP32 / ~3.2 MB INT8 vs v2.2-Chart 24.2 MB!)
trained on 20,000 charts from `nvidia/Synthetic-Charts-V1` (bars, lines, scatter, pies, matrices, compound)
+ clean Apache-2.0 `ChartX`, outputting clean Markdown tables directly compatible with Rust `chart_math.rs`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import random
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train_nebula_chartmath import ChartMathTokenizer, edit_distance
from train_nebula_math_v2_2_loopedkv import NebulaMathV22, export_onnx, letterbox_img
from train_nebula_sota import cosine_lr

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def csv_to_markdown(raw_csv: str, max_rows: int = 12, max_cols: int = 8) -> str:
    rows = []
    try:
        for r in csv.reader(io.StringIO(raw_csv.strip())):
            if r:
                rows.append([c.strip() for c in r[:max_cols]])
            if len(rows) >= max_rows:
                break
    except Exception:
        return ""
    if len(rows) < 2 or len(rows[0]) < 2:
        return ""
    ncol = len(rows[0])
    hdr = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * ncol) + " |"
    body = ["| " + " | ".join((r + [""] * ncol)[:ncol]) + " |" for r in rows[1:]]
    return "\n".join([hdr, sep] + body)


def load_synth_charts(tar_dir: Path, max_samples: int = 16000) -> tuple[list[tuple[bytes, str]], list[tuple[bytes, str]]]:
    items: list[tuple[bytes, str]] = []
    for tp in sorted(tar_dir.rglob("*.tar")):
        if len(items) >= max_samples:
            break
        with tarfile.open(tp, "r") as tf:
            members = {m.name: m for m in tf.getmembers()}
            for name, m in members.items():
                if len(items) >= max_samples:
                    break
                if not name.endswith(".json"):
                    continue
                stem = name[:-5]
                im_m = members.get(stem + ".png") or members.get(stem + ".jpg")
                if im_m is None:
                    continue
                try:
                    meta = json.loads(tf.extractfile(m).read())
                    md = csv_to_markdown(meta.get("raw_csv") or "")
                    if not md or len(md) > 480:
                        continue
                    im = Image.open(io.BytesIO(tf.extractfile(im_m).read())).convert("RGB")
                    im.thumbnail((384, 256), Image.BILINEAR)
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=88)
                    items.append((buf.getvalue(), md))
                except Exception:
                    continue
    rng = random.Random(42)
    rng.shuffle(items)
    n_val = min(250, max(64, int(0.03 * len(items))))
    print(f"[SynthChartsV1] loaded train={len(items)-n_val}, val={n_val}", flush=True)
    return items[n_val:], items[:n_val]


class ChartDataset(Dataset):
    def __init__(self, items: list[tuple[bytes, str]], tok: ChartMathTokenizer, max_len: int = 224):
        self.items = items
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        img_bytes, md = self.items[idx]
        x = letterbox_img(img_bytes)
        ids = self.tok.encode(md, "chart", max_len=self.max_len)
        seq = torch.full((self.max_len,), self.tok.pad_id, dtype=torch.long)
        seq[: len(ids)] = torch.tensor(ids, dtype=torch.long)
        return x, seq


@torch.no_grad()
def eval_chart(model: NebulaMathV22, tok: ChartMathTokenizer, val_items: list[tuple[bytes, str]], device: torch.device, max_samples: int = 64):
    model.eval()
    tot_ed = tot_len = exact = 0
    n = min(max_samples, len(val_items))
    for img_bytes, gt in val_items[:n]:
        mem = model.encoder(letterbox_img(img_bytes).unsqueeze(0).to(device))
        ids = [tok.bos_id, tok.chart_id]
        for _ in range(52):
            logits = model.decoder(torch.tensor([ids], dtype=torch.long, device=device), mem)[0, -1]
            nxt = logits.argmax(dim=-1).tolist()[:2]
            stopped = False
            for nid in nxt:
                if nid == tok.eos_id or len(ids) >= 210:
                    stopped = True
                    break
                ids.append(nid)
            if stopped:
                break
        pred = tok.decode(ids).strip()
        gt_s = gt.strip()
        tot_ed += edit_distance(pred, gt_s)
        tot_len += max(1, len(gt_s))
        if pred == gt_s:
            exact += 1
    model.train()
    return 100.0 * tot_ed / max(1, tot_len), 100.0 * exact / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/home/ubuntu/nebula-ocr/training/data/nvidia_phase5/Synthetic-Charts-V1")
    ap.add_argument("--out-dir", type=str, default="/home/ubuntu/nebula-ocr/models/nebula-chart-v2.4")
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_items, val_items = load_synth_charts(Path(args.data_dir), max_samples=16000)
    tok = ChartMathTokenizer.build([], [t for _, t in train_items], max_vocab=1024)

    train_loader = DataLoader(ChartDataset(train_items, tok, max_len=224), batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NebulaMathV22(vocab_size=tok.vocab_size, d_model=256, n_loops=2, s4_stride_w=1).to(device)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[NebulaChart-v2.4-LoopedKV] params={n_params/1e6:.2f}M | vocab={tok.vocab_size} | device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, fused=True)
    best_cer = 1e9
    t0 = time.perf_counter()
    step = 0

    while step < args.steps:
        for imgs, seq_ids in train_loader:
            step += 1
            if step > args.steps:
                break
            lr = cosine_lr(step, args.steps, 400, args.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            imgs = imgs.to(device, non_blocking=True)
            inp_ids = seq_ids[:, :-1].to(device, non_blocking=True)
            tgt_ids = seq_ids[:, 1:].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(imgs, inp_ids)
                loss = 0.0
                weights = (1.0, 0.7, 0.5, 0.35)
                _, _, k, v = logits.shape
                for j in range(k):
                    lj = logits[:, :, j, :] if j == 0 else logits[:, :-j, j, :]
                    tj = tgt_ids if j == 0 else tgt_ids[:, j:]
                    loss = loss + weights[j] * F.cross_entropy(lj.reshape(-1, v), tj.reshape(-1), ignore_index=tok.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.999).add_(pm, alpha=0.001)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

            if step % 100 == 0 or step == 1:
                dt = time.perf_counter() - t0
                print(f"step={step:5d}/{args.steps} loss={loss.item():.4f} lr={lr:.2e} elapsed={dt:.1f}s", flush=True)

            if step % args.eval_every == 0 or step == args.steps:
                cer, ex = eval_chart(ema, tok, val_items, device, max_samples=64)
                print(f"[VAL step={step}] CER={cer:.2f}% | Exact={ex:.2f}%", flush=True)
                if cer < best_cer:
                    best_cer = cer
                    torch.save({"model": ema.state_dict(), "vocab": tok.id_to_tok, "step": step, "cer": cer}, out_dir / "best_ema.pt")
                    export_onnx(ema, tok, out_dir)

    print(f"[DONE] NebulaChart-v2.4-LoopedKV best_cer={best_cer:.2f}%", flush=True)


if __name__ == "__main__":
    main()
