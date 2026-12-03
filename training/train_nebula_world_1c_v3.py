#!/usr/bin/env python3
"""NebulaWorld-1C v3 (exp18c — Phase 5 Overnight): Top-5 Spoken + Top-5 Business Multilingual SOTA.

Upgrades NebulaWorld-1C v2 (18.75% CER, 1.97 MB INT8, 3.99 ms/line):
  1. 4 shards per script (Latn, Hans, Deva, Arab, Jpan) -> ~110,000+ balanced line crops!
  2. d=256 + L=3 Weight-Tied Looped Bidirectional Sequence Refiner with FULL per-loop KV + loop LoRA (r=24)
  3. RTL Arabic CTC target reversal + +/-5 deg fine-angle deskew & degraded-scan augmentation
  4. Single-file FP32 (~7 MB) + single-file INT8 (~2.5 MB) ONNX export covering all 5 global scripts.
"""

from __future__ import annotations

import argparse
import copy
import io
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train_nebula_sota import RMSNorm, cosine_lr
from train_nebula_world_1c import (
    SCRIPTS,
    ConvBNReLU,
    DWSepReLU,
    LoopLoRA,
    build_vocab,
    collate_world,
    ctc_greedy_decode,
    edit_distance,
    extract_multilingual_crops,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


class FullKVLoopedSeqRefiner(nn.Module):
    """Weight-tied Looped Bidirectional Transformer (L=3) with FULL per-loop KV + loop LoRA."""

    def __init__(self, d: int = 256, heads: int = 4, n_loops: int = 3, lora_r: int = 24):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.n_loops = n_loops
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w1 = nn.Linear(d, d * 2, bias=False)
        self.w2 = nn.Linear(d * 2, d, bias=False)
        self.loop_emb = nn.Parameter(torch.zeros(n_loops, 1, 1, d))
        self.loras = nn.ModuleList([LoopLoRA(d, lora_r) for _ in range(n_loops)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        scale = self.hd ** -0.5
        for l in range(self.n_loops):
            h = self.n1(x + self.loop_emb[l])
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(b, t, self.heads, self.hd).transpose(1, 2)
            k = k.view(b, t, self.heads, self.hd).transpose(1, 2)
            v = v.view(b, t, self.heads, self.hd).transpose(1, 2)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
            x = x + self.o_proj(out)
            h2 = self.n2(x)
            x = x + self.w2(F.relu(self.w1(h2))) + self.loras[l](h2)
        return x


class NebulaWorld1CV3(nn.Module):
    def __init__(self, vocab_size: int, d: int = 256, n_loops: int = 3):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBNReLU(3, 32, 3, s=(2, 2)),
            DWSepReLU(32, 64, s=(2, 2)),
            DWSepReLU(64, 128, s=(2, 1)),
            DWSepReLU(128, 192, s=(2, 1)),
            DWSepReLU(192, d, s=(3, 1)),
            DWSepReLU(d, d, s=(1, 1)),
        )
        self.refiner = FullKVLoopedSeqRefiner(d=d, heads=4, n_loops=n_loops, lora_r=24)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x).squeeze(2).transpose(1, 2)
        return self.head(self.norm(self.refiner(f)))


class WorldOCRDeskewDataset(Dataset):
    def __init__(self, items, char2id, max_w: int = 448, augment: bool = True):
        self.items = items
        self.char2id = char2id
        self.max_w = max_w
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        img_bytes, txt, script = self.items[idx]
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if self.augment and random.random() < 0.30:
            ang = random.uniform(-5.0, 5.0)
            im = im.rotate(ang, resample=Image.BILINEAR, expand=False, fillcolor=(255, 255, 255))
        w, _ = im.size
        if w > self.max_w:
            im = im.resize((self.max_w, 48), Image.BILINEAR)
            w = self.max_w
        arr = np.asarray(im, dtype=np.float32) / 255.0
        if self.augment:
            if random.random() < 0.45:
                arr = np.clip(arr * random.uniform(0.78, 1.22) + random.uniform(-0.10, 0.10), 0.0, 1.0)
            if random.random() < 0.30:
                arr = np.clip(arr + np.random.normal(0.0, 0.03, arr.shape).astype(np.float32), 0.0, 1.0)
        canvas = np.ones((48, self.max_w, 3), dtype=np.float32)
        canvas[:, :w, :] = arr
        canvas = (canvas - 0.5) / 0.5
        x = torch.from_numpy(canvas.transpose(2, 0, 1))
        ctc_txt = txt[::-1] if script == "Arab" else txt
        ids = [self.char2id[c] for c in ctc_txt if c in self.char2id] or [1]
        return x, torch.tensor(ids, dtype=torch.long), txt, script


class ExportWrap(nn.Module):
    def __init__(self, core: NebulaWorld1CV3):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.core(x), dim=-1)


def export_onnx(model: NebulaWorld1CV3, vocab: list[str], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    wrap = ExportWrap(copy.deepcopy(model).cpu().eval()).eval()
    raw_p = out_dir / "_tmp_w3.onnx"
    fp32_p = out_dir / "nebula_world_1c_v3_fp32.onnx"
    int8_p = out_dir / "nebula_world_1c_v3_int8.onnx"
    torch.onnx.export(
        wrap,
        (torch.randn(1, 3, 48, 448),),
        str(raw_p),
        input_names=["x"],
        output_names=["probs"],
        dynamic_axes={"x": {0: "batch", 3: "width"}, "probs": {0: "batch", 1: "seq"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.save_model(onnx.load(str(raw_p), load_external_data=True), str(fp32_p), save_as_external_data=False)
    for p in out_dir.glob("_tmp_w3.onnx*"): p.unlink(missing_ok=True)
    quantize_dynamic(str(fp32_p), str(int8_p), weight_type=QuantType.QUInt8)
    (out_dir / "nebula_world_dict.txt").write_text("\n".join(vocab[1:]) + "\n", encoding="utf-8")
    print(f"[EXPORT] fp32={fp32_p.stat().st_size/1e6:.2f} MB | int8={int8_p.stat().st_size/1e6:.2f} MB | vocab={len(vocab)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/home/ubuntu/nebula-ocr/training/data/nvidia_phase5/OCR-Synthetic-Multilingual-v2")
    ap.add_argument("--out-dir", type=str, default="/home/ubuntu/nebula-ocr/models/nebula-world-1c-v3")
    ap.add_argument("--max-crops-per-script", type=int, default=28000)
    ap.add_argument("--max-vocab", type=int, default=4000)
    ap.add_argument("--steps", type=int, default=32000)
    ap.add_argument("--batch-size", type=int, default=160)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--eval-every", type=int, default=2000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_items, val_items = extract_multilingual_crops(Path(args.data_root), max_crops_per_script=args.max_crops_per_script, max_w=448)
    vocab, char2id = build_vocab(train_items, max_chars=args.max_vocab)
    print(f"[NebulaWorld-1C-v3] total train={len(train_items)} | val={len(val_items)} | vocab={len(vocab)}", flush=True)

    train_ds = WorldOCRDeskewDataset(train_items, char2id, max_w=448, augment=True)
    val_ds = WorldOCRDeskewDataset(val_items, char2id, max_w=448, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, collate_fn=collate_world)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_world)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NebulaWorld1CV3(vocab_size=len(vocab), d=256, n_loops=3).to(device)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[NebulaWorld-1C-v3] params={n_params/1e6:.2f}M (~{n_params*4/1e6:.2f} MB FP32) | loops=3 FullKV | device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=True)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best_cer = 1e9
    t0 = time.perf_counter()
    step = 0

    while step < args.steps:
        for x, y_cat, y_lens, _, _ in train_loader:
            step += 1
            if step > args.steps:
                break
            lr = cosine_lr(step, args.steps, 600, args.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            x = x.to(device, non_blocking=True)
            y_cat = y_cat.to(device, non_blocking=True)
            y_lens = y_lens.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            in_lens = torch.full((x.size(0),), log_probs.size(0), dtype=torch.long, device=device)
            loss = ctc(log_probs, y_cat, in_lens, y_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.9985).add_(pm, alpha=0.0015)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

            if step % 200 == 0 or step == 1:
                dt = time.perf_counter() - t0
                print(f"step={step:5d}/{args.steps} loss={loss.item():.4f} lr={lr:.2e} elapsed={dt:.1f}s", flush=True)

            if step % args.eval_every == 0 or step == args.steps:
                ema.eval()
                per_ed, per_len = Counter(), Counter()
                tot_ed = tot_len = exact = total = 0
                with torch.no_grad():
                    for vx, _, _, vtxts, vscripts in val_loader:
                        preds = ctc_greedy_decode(ema(vx.to(device)), vocab)
                        for pred, gt, sc in zip(preds, vtxts, vscripts):
                            if sc == "Arab":
                                pred = pred[::-1]
                            ed = edit_distance(pred, gt)
                            ln = max(1, len(gt))
                            tot_ed += ed
                            tot_len += ln
                            per_ed[sc] += ed
                            per_len[sc] += ln
                            if pred == gt:
                                exact += 1
                            total += 1
                cer = 100.0 * tot_ed / max(1, tot_len)
                ex = 100.0 * exact / max(1, total)
                bd = " | ".join(f"{sc}:{100.0*per_ed[sc]/max(1,per_len[sc]):.1f}%" for sc in SCRIPTS)
                print(f"[VAL step={step}] CER={cer:.2f}% | Exact={ex:.2f}% | {bd}", flush=True)
                if cer < best_cer:
                    best_cer = cer
                    torch.save({"model": ema.state_dict(), "vocab": vocab, "step": step, "cer": cer}, out_dir / "best_ema.pt")
                    export_onnx(ema, vocab, out_dir)
                ema.train()

    print(f"[DONE] NebulaWorld-1C-v3 best_cer={best_cer:.2f}%", flush=True)


if __name__ == "__main__":
    main()
