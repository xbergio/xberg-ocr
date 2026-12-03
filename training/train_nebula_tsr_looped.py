#!/usr/bin/env python3
"""NebulaTSR-Looped-v1 (exp17 — Phase 5 Track B): Non-Autoregressive Looped Transformer Table Structure Recognizer.

Drop-in ONNX replacement for `slanet_plus.onnx` (`x [B,3,488,488]` -> `fetch_name_0 [B,T,8]`, `fetch_name_1 [B,T,50]`):
  1. 100% ReLU RepConv + RepDWSep 2D Visual Backbone (`488x488 -> 16x16 = 256` visual tokens, `d=192`).
  2. Weight-Tied Looped 2D Visual Refiner (`L=3` loops + loop-specific LoRA `r=16` + 1st-loop shared KV).
  3. Parallel Non-Autoregressive Slot Decoder (`T=160` structure slots in ONE forward pass — zero sequential GRU!),
     predicting both 50-class HTML structure tokens (`table_structure_dict_ch.txt`) and 8-coord cell boxes.
  4. Trained on `nvidia/Synthetic-Tables-V1` (CC-BY-4.0) HTML tables with spanning headers & merged cells.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import random
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train_nebula_sota import RMSNorm, cosine_lr


TAG_RE = re.compile(r"</?(?:thead|tbody|tr|td|th)[^>]*>", re.IGNORECASE)
COLSPAN_RE = re.compile(r'colspan\s*=\s*["\']?(\d+)["\']?', re.IGNORECASE)
ROWSPAN_RE = re.compile(r'rowspan\s*=\s*["\']?(\d+)["\']?', re.IGNORECASE)


def load_slanet_vocab(dict_path: Path) -> tuple[list[str], dict[str, int]]:
    # Exact oar-ocr / SLANet+ 50-class dict (merge_no_span_structure=True):
    # Remove "<td>", append "<td></td>" at index 48; 0=<sos>/pad, 49=<eos>.
    lines = [l for l in dict_path.read_text().splitlines() if l]
    if "<td></td>" not in lines:
        lines.append("<td></td>")
    if "<td>" in lines:
        lines.remove("<td>")
    vocab = ["<sos>"] + lines + ["<eos>"]
    return vocab, {t: i for i, t in enumerate(vocab)}


def html_to_slanet_tokens(html: str, tok2id: dict[str, int], max_len: int = 160) -> list[int]:
    """Convert raw HTML <table>...</table> into exact SLANet+/oar-ocr 50-class token IDs."""
    ids: list[int] = []
    has_tbody = "<tbody" in html.lower()
    if not has_tbody:
        ids.append(tok2id["<tbody>"])
    in_span_td = False
    for m in TAG_RE.finditer(html):
        tag = m.group(0).strip()
        tl = tag.lower()
        if tl.startswith("<thead"):
            ids.append(tok2id["<thead>"])
        elif tl.startswith("</thead"):
            ids.append(tok2id["</thead>"])
        elif tl.startswith("<tbody"):
            ids.append(tok2id["<tbody>"])
        elif tl.startswith("</tbody"):
            ids.append(tok2id["</tbody>"])
        elif tl.startswith("<tr"):
            ids.append(tok2id["<tr>"])
        elif tl.startswith("</tr"):
            ids.append(tok2id["</tr>"])
        elif tl.startswith("</td") or tl.startswith("</th"):
            if in_span_td:
                ids.append(tok2id["</td>"])
                in_span_td = False
        elif tl.startswith("<td") or tl.startswith("<th"):
            cm = COLSPAN_RE.search(tag)
            rm = ROWSPAN_RE.search(tag)
            cs = int(cm.group(1)) if cm else 1
            rs = int(rm.group(1)) if rm else 1
            if cs <= 1 and rs <= 1:
                ids.append(tok2id["<td></td>"])
                in_span_td = False
            else:
                ids.append(tok2id["<td"])
                if 2 <= cs <= 20:
                    ids.append(tok2id[f' colspan="{cs}"'])
                if 2 <= rs <= 20:
                    ids.append(tok2id[f' rowspan="{rs}"'])
                ids.append(tok2id[">"])
                in_span_td = True
        if len(ids) >= max_len - 2:
            break
    if not has_tbody:
        ids.append(tok2id["</tbody>"])
    ids.append(49)  # <eos>
    return ids[:max_len]


class SynthTablesDataset(Dataset):
    """Loads cropped table images + HTML token sequences from nvidia/Synthetic-Tables-V1 tar shards."""

    def __init__(self, tar_dir: Path, tok2id: dict[str, int], max_len: int = 160, split: str = "train"):
        self.tok2id = tok2id
        self.max_len = max_len
        self.samples: list[tuple[bytes, list[int]]] = []
        tars = sorted(tar_dir.rglob("*.tar"))
        for tp in tars:
            with tarfile.open(tp, "r") as tf:
                members = {m.name: m for m in tf.getmembers()}
                for name, m in members.items():
                    if not name.endswith(".json"):
                        continue
                    stem = name[:-5]
                    img_m = members.get(stem + ".png") or members.get(stem + ".jpg")
                    if img_m is None:
                        continue
                    meta = json.loads(tf.extractfile(m).read())
                    htmls = meta.get("table_html") or []
                    boxes = meta.get("block_boxes") or []
                    classes = meta.get("block_classes") or []
                    t_indices = meta.get("block_table_indices") or []
                    if not htmls:
                        continue
                    img_bytes = tf.extractfile(img_m).read()
                    # Find first table box matching htmls[0]
                    tbox = None
                    for b, c, ti in zip(boxes, classes, t_indices):
                        if c == "Table" and ti == 0:
                            tbox = b
                            break
                    if tbox is None:
                        continue
                    toks = html_to_slanet_tokens(htmls[0], tok2id, max_len=max_len)
                    if len(toks) < 6:
                        continue
                    # Crop table immediately to save RAM
                    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    w, h = im.size
                    x1 = max(0, int(tbox[0]) - 6)
                    y1 = max(0, int(tbox[1]) - 6)
                    x2 = min(w, int(tbox[2]) + 6)
                    y2 = min(h, int(tbox[3]) + 6)
                    if x2 - x1 < 24 or y2 - y1 < 24:
                        continue
                    crop = im.crop((x1, y1, x2, y2)).resize((488, 488), Image.BILINEAR)
                    buf = io.BytesIO()
                    crop.save(buf, format="JPEG", quality=92)
                    self.samples.append((buf.getvalue(), toks))
        rng = random.Random(42)
        rng.shuffle(self.samples)
        n_val = max(64, int(0.08 * len(self.samples)))
        if split == "val":
            self.samples = self.samples[:n_val]
        else:
            self.samples = self.samples[n_val:]
        print(f"[SynthTablesV1] split={split}: {len(self.samples)} tables loaded", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_bytes, toks = self.samples[idx]
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        arr = (np.asarray(im, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = torch.from_numpy(arr.transpose(2, 0, 1))
        y = torch.zeros((self.max_len,), dtype=torch.long)  # pad with 0 after <eos>=49 matching SLANet+
        y[: len(toks)] = torch.tensor(toks, dtype=torch.long)
        mask = torch.zeros(self.max_len, dtype=torch.float32)
        mask[: len(toks)] = 1.0
        return x, y, mask


class ConvBNReLU(nn.Module):
    def __init__(self, ci: int, co: int, k: int = 3, s: int = 1, g: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(ci, co, k, stride=s, padding=k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(co)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class DWSepReLU(nn.Module):
    def __init__(self, ci: int, co: int, s: int = 1):
        super().__init__()
        self.dw = ConvBNReLU(ci, ci, 3, s=s, g=ci)
        self.pw = ConvBNReLU(ci, co, 1, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class LoopLoRA(nn.Module):
    def __init__(self, d: int, r: int = 16):
        super().__init__()
        self.down = nn.Linear(d, r, bias=False)
        self.up = nn.Linear(r, d, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.relu(self.down(x)))


class LoopedVisualRefiner(nn.Module):
    """Weight-tied Looped Transformer (L=3) with 1st-loop shared KV + loop-specific LoRA."""

    def __init__(self, d: int = 192, heads: int = 4, n_loops: int = 3, lora_r: int = 16):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.n_loops = n_loops
        self.n1 = RMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w1 = nn.Linear(d, d * 2, bias=False)
        self.w2 = nn.Linear(d * 2, d, bias=False)
        self.loop_emb = nn.Parameter(torch.zeros(n_loops, 1, 1, d))
        self.loras = nn.ModuleList([LoopLoRA(d, lora_r) for _ in range(n_loops)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        scale = self.hd ** -0.5
        k_sh = v_sh = None
        for l in range(self.n_loops):
            h = self.n1(x + self.loop_emb[l])
            q = self.q_proj(h).view(b, n, self.heads, self.hd).transpose(1, 2)
            if l == 0:
                k, v = self.kv_proj(h).chunk(2, dim=-1)
                k_sh = k.view(b, n, self.heads, self.hd).transpose(1, 2)
                v_sh = v.view(b, n, self.heads, self.hd).transpose(1, 2)
            attn = F.softmax(torch.matmul(q, k_sh.transpose(-2, -1)) * scale, dim=-1)
            out = torch.matmul(attn, v_sh).transpose(1, 2).contiguous().view(b, n, d)
            x = x + self.o_proj(out)
            h2 = self.n2(x)
            x = x + self.w2(F.relu(self.w1(h2))) + self.loras[l](h2)
        return x


class NebulaTSRLoopedV1(nn.Module):
    """Drop-in SLANet+ replacement: x [B,3,488,488] -> (boxes [B,T,8], logits [B,T,50])."""

    def __init__(self, d: int = 192, max_len: int = 160, n_classes: int = 50, n_loops: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(3, 32, 3, s=2),     # 244
            DWSepReLU(32, 64, s=2),        # 122
            DWSepReLU(64, 96, s=2),        # 61
            DWSepReLU(96, 128, s=2),       # 31
            DWSepReLU(128, d, s=2),        # 16
            DWSepReLU(d, d, s=1),
        )
        self.pos2d = nn.Parameter(torch.randn(1, 256, d) * 0.02)
        self.refiner = LoopedVisualRefiner(d=d, heads=4, n_loops=n_loops, lora_r=16)

        # Parallel non-autoregressive slot decoder (1 cross-attn pass!)
        self.slot_q = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        self.cross_kv = nn.Linear(d, 2 * d, bias=False)
        self.cross_q = nn.Linear(d, d, bias=False)
        self.cross_o = nn.Linear(d, d, bias=False)
        self.slot_norm = RMSNorm(d)
        self.cls_head = nn.Linear(d, n_classes)
        self.box_head = nn.Linear(d, 8)
        self.heads = 4
        self.hd = d // 4

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.stem(x)  # [B, d, 16, 16]
        b, d, h, w = f.shape
        mem = f.flatten(2).transpose(1, 2) + self.pos2d[:, : h * w, :]
        mem = self.refiner(mem)

        q = self.cross_q(self.slot_q.expand(b, -1, -1)).view(b, -1, self.heads, self.hd).transpose(1, 2)
        mk, mv = self.cross_kv(mem).chunk(2, dim=-1)
        mk = mk.view(b, -1, self.heads, self.hd).transpose(1, 2)
        mv = mv.view(b, -1, self.heads, self.hd).transpose(1, 2)
        attn = F.softmax(torch.matmul(q, mk.transpose(-2, -1)) * (self.hd ** -0.5), dim=-1)
        slots = self.slot_norm(self.cross_o(torch.matmul(attn, mv).transpose(1, 2).contiguous().view(b, -1, d)))
        boxes = torch.sigmoid(self.box_head(slots))
        logits = self.cls_head(slots)
        return boxes, logits


def export_onnx(model: NebulaTSRLoopedV1, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    m = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, 3, 488, 488)
    onnx_path = out_dir / "nebula_tsr_looped_v1.onnx"
    torch.onnx.export(
        m,
        (dummy,),
        str(onnx_path),
        input_names=["x"],
        output_names=["fetch_name_0", "fetch_name_1"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"[EXPORT] {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB FP32)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/home/ubuntu/nebula-ocr/training/data/nvidia_phase5/Synthetic-Tables-V1")
    ap.add_argument("--dict-path", type=str, default="/home/ubuntu/nebula-ocr/models/layout/table_structure_dict_ch.txt")
    ap.add_argument("--out-dir", type=str, default="/home/ubuntu/nebula-ocr/models/nebula-tsr-looped-v1")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, tok2id = load_slanet_vocab(Path(args.dict_path))

    train_ds = SynthTablesDataset(Path(args.data_dir), tok2id, max_len=160, split="train")
    val_ds = SynthTablesDataset(Path(args.data_dir), tok2id, max_len=160, split="val")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NebulaTSRLoopedV1(d=192, max_len=160, n_classes=50, n_loops=3).to(device)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[NebulaTSR-Looped-v1] params={n_params/1e6:.2f}M (~{n_params*4/1e6:.2f} MB FP32) | loops=3 | device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_acc = 0.0
    t0 = time.perf_counter()
    step = 0

    while step < args.steps:
        for x, y, mask in train_loader:
            step += 1
            if step > args.steps:
                break
            lr = cosine_lr(step, args.steps, 300, args.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            x, y, mask = x.to(device, non_blocking=True), y.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, logits = model(x)
                ce = F.cross_entropy(logits.reshape(-1, 50), y.reshape(-1), reduction="none").view_as(y)
                # Weight active tokens + EOS padding slightly
                w = mask + 0.15 * (1.0 - mask)
                loss = (ce * w).sum() / w.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.998).add_(pm, alpha=0.002)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

            if step % 100 == 0 or step == 1:
                dt = time.perf_counter() - t0
                print(f"step={step:5d}/{args.steps} loss={loss.item():.4f} lr={lr:.2e} elapsed={dt:.1f}s", flush=True)

            if step % args.eval_every == 0 or step == args.steps:
                ema.eval()
                correct = total = 0
                with torch.no_grad():
                    for vx, vy, vmask in val_loader:
                        vx, vy, vmask = vx.to(device), vy.to(device), vmask.to(device)
                        _, vlogits = ema(vx)
                        preds = vlogits.argmax(dim=-1)
                        active = vmask > 0.5
                        correct += (preds[active] == vy[active]).sum().item()
                        total += active.sum().item()
                acc = 100.0 * correct / max(1, total)
                cer = 100.0 - acc
                print(f"[VAL step={step}] CER={cer:.2f}% | Exact={acc:.2f}%", flush=True)
                if acc > best_acc:
                    best_acc = acc
                    torch.save({"model": ema.state_dict(), "step": step, "tok_acc": acc}, out_dir / "best_ema.pt")
                    export_onnx(ema, out_dir)
                ema.train()

    print(f"[DONE] NebulaTSR-Looped-v1 best_tok_acc={best_acc:.2f}%", flush=True)


if __name__ == "__main__":
    main()
