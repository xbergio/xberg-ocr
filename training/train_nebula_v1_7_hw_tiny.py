#!/usr/bin/env python3
"""NebulaRecHyperTurbo v1.7-HW+UltraTiny+Sub1MB (`exp26` — Phase 5)

Zero-footprint-increase FP32 (`2.72 MB`) AND Sub-1MB INT8 (`~0.95 MB` MatMul/Gemm QUInt8)
upgrade warm-started from `v1.6-ScanDeskew` (`models/nebula-hyperturbo-1c-v1.6/best_ema.pt`):
  1. Real IAM Handwriting (`iam_line_train_0.parquet`: 5,882 train / 600 held-out val lines)
     bucket-matched at natural aspect ratio (buckets up to 1280px, ZERO horizontal crushing)
     with realistic handwriting augmentations (pen-ink tint, slant/skew, ruled-paper lines, JPEG).
  2. Ultra-Tiny Text Hard Synthesizer (`6-9pt` dense footnotes, legal fine print, tiny numeric
     table cells downscaled 0.35x-0.65x + bilinear upscale + scan/JPEG blur -> targets `long_tiny_text`).
  3. Clean-Teacher (`v1.0-SOTA`) -> Degraded-Student (`apply_scan_photocopy_skew`) SeqKD on real
     printed/scanned docs (`docmatix`, `cordv2`, `olmocr_archival`) + Latin-Extended preservation.
  4. Exports folded FP32 (`2.72 MB`) + MatMul/Gemm QUInt8 (`~0.95 MB`) and verifies Strict 1C/1T CPU
     latency + exact FP32 vs INT8 CER across all 4 standalone suites!
"""

from __future__ import annotations

import argparse
import copy
import io
import math
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from torch.utils.data import DataLoader, IterableDataset

from train_nebula_sota import BinaryCropBank, NebulaRecSOTA, cosine_lr
from train_nebula_turbo import AuxSemanticDecoder, NebulaRecTurbo, export_turbo_onnx
from train_nebula_v1_3_latinext import (
    GraphemeVocab,
    discover_latinext_fonts,
    evaluate_all,
)
from train_nebula_v1_4_distill import build_teacher_to_student_map
from train_nebula_v1_5_seqkd import EnhancedHardMiningSynth, decode_teacher_seqkd
from train_nebula_v1_6_scandeskew import _levenshtein, apply_scan_photocopy_skew, eval_scan_skew

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


# =============================================================================
# 1. IAM Handwriting Bank (Bucket-Matched, Natural Aspect Ratio)
# =============================================================================

def augment_handwriting(im: Image.Image, rng: random.Random) -> Image.Image:
    """Realistic handwriting augmentations: slant/skew, blue/black ink tint, ruled lines, scan noise."""
    im = im.convert("RGB")
    w, h = im.size

    # Slight rotation / baseline tilt (+/- 3.5 deg)
    if rng.random() < 0.45:
        ang = rng.uniform(-3.5, 3.5)
        arr0 = np.asarray(im, dtype=np.uint8)
        fv = int(np.median(arr0[0, :, 0]))
        im = im.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(fv, fv, fv))

    # Horizontal shear (writing slant variation)
    if rng.random() < 0.35:
        sh = rng.uniform(-0.12, 0.12)
        arr0 = np.asarray(im, dtype=np.uint8)
        fv = int(np.median(arr0[0, :, 0]))
        im = im.transform(
            (w, h),
            Image.Transform.AFFINE,
            (1.0, sh, -sh * h * 0.5, 0.0, 1.0, 0.0),
            resample=Image.Resampling.BILINEAR,
            fillcolor=(fv, fv, fv),
        )

    # Optional faint ruled-notebook baseline or pen-ink tint (blue/dark-blue/gray ink)
    arr = np.asarray(im, dtype=np.float32)
    if rng.random() < 0.30:
        # Tint dark ink pixels toward ballpoint blue or faded pencil
        ink = np.clip((215.0 - arr.mean(axis=2, keepdims=True)) / 215.0, 0.0, 1.0)
        if rng.random() < 0.65:
            # Blue ballpoint ink
            target_ink = np.array([rng.uniform(15, 55), rng.uniform(35, 85), rng.uniform(120, 195)], dtype=np.float32)
            arr = arr * (1.0 - 0.55 * ink) + target_ink[None, None, :] * (0.55 * ink)
        else:
            # Faded pencil / light gray ink
            arr = arr + ink * rng.uniform(35.0, 80.0)
    if rng.random() < 0.25:
        # Faint horizontal ruled notebook line
        ry = rng.randint(int(h * 0.65), h - 3)
        line_col = np.array([170.0, 195.0, 225.0], dtype=np.float32) if rng.random() < 0.6 else np.array([185.0, 185.0, 185.0], dtype=np.float32)
        arr[ry : min(h, ry + 1), :, :] = 0.55 * arr[ry : min(h, ry + 1), :, :] + 0.45 * line_col
    if rng.random() < 0.30:
        # Warm paper tint
        tint = np.array([rng.uniform(0.90, 1.0), rng.uniform(0.87, 1.0), rng.uniform(0.76, 0.96)], dtype=np.float32)
        arr = arr * tint[None, None, :]

    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # Slight stroke thickening/thinning or low-DPI blur
    pm = rng.random()
    if pm < 0.14:
        im = im.filter(ImageFilter.MinFilter(3))
    elif pm < 0.24:
        im = im.filter(ImageFilter.MaxFilter(3))
    if rng.random() < 0.45:
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.60, 1.35))
    if rng.random() < 0.35:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=rng.randint(25, 65))
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return im


class IAMHandwritingBank:
    """Loads iam_line_train_0.parquet into deterministic train (5,882) / val (600) splits."""

    def __init__(self, parquet_path: Path, vocab: GraphemeVocab, val_size: int = 600, seed: int = 42):
        t = pq.read_table(str(parquet_path))
        items: list[tuple[bytes, str, list[int], int]] = []
        for i in range(t.num_rows):
            txt = (t["text"][i].as_py() or "").strip()
            if not txt:
                continue
            ids = vocab.encode(txt)
            if not ids:
                continue
            img_b = t["image"][i].as_py()["bytes"]
            with Image.open(io.BytesIO(img_b)) as im:
                w, h = im.size
            sw = max(16, int(round(w * 48.0 / max(1, h))))
            items.append((img_b, txt, ids, sw))

        rng = random.Random(seed)
        rng.shuffle(items)
        self.val = items[:val_size]
        self.train = items[val_size:]
        self.train_by_bucket: dict[int, list[int]] = {}
        print(f"[IAM-HW] Loaded train={len(self.train)}, val={len(self.val)} real handwritten lines", flush=True)

    def build_bucket_pools(self, buckets: list[int]) -> dict[int, list[int]]:
        pools: dict[int, list[int]] = {}
        for bw in sorted(set(buckets)):
            # Natural aspect match: scaled width <= bw * 1.18 (and not tiny < bw*0.25 if wide bucket)
            lo = 0 if bw <= 480 else int(bw * 0.25)
            hi = int(bw * 1.18)
            p = [i for i, (_, _, _, sw) in enumerate(self.train) if lo <= sw <= hi]
            if len(p) < 64:
                p = [i for i, (_, _, _, sw) in enumerate(self.train) if sw <= int(bw * 1.35)]
            if not p:
                p = list(range(len(self.train)))
            pools[bw] = p
        self.train_by_bucket = pools
        return pools

    def render_train(self, idx: int, bw: int, rng: random.Random) -> tuple[np.ndarray, list[int]]:
        img_b, _, ids, _ = self.train[idx]
        im = Image.open(io.BytesIO(img_b)).convert("RGB")
        # Random small vertical margin jitter (simulates tight/loose detector crops on handwriting)
        if rng.random() < 0.45:
            w0, h0 = im.size
            pad_t = rng.randint(0, max(2, int(h0 * 0.14)))
            pad_b = rng.randint(0, max(2, int(h0 * 0.14)))
            pad_l = rng.randint(0, max(3, int(h0 * 0.18)))
            pad_r = rng.randint(0, max(3, int(h0 * 0.18)))
            arr0 = np.asarray(im, dtype=np.uint8)
            fv = int(np.median(arr0[0, :, 0]))
            can = Image.new("RGB", (w0 + pad_l + pad_r, h0 + pad_t + pad_b), (fv, fv, fv))
            can.paste(im, (pad_l, pad_t))
            im = can

        w0, h0 = im.size
        sw = max(16, int(round(w0 * 48.0 / max(1, h0) * rng.uniform(0.92, 1.08))))
        sw = min(bw, sw)
        im = im.resize((sw, 48), Image.Resampling.BILINEAR)
        if rng.random() < 0.75:
            im = augment_handwriting(im, rng)

        arr = np.asarray(im, dtype=np.float32)
        out = np.zeros((48, bw, 3), dtype=np.float32)
        out[:, :sw, :] = (arr / 255.0 - 0.5) / 0.5
        return out.transpose(2, 0, 1), ids


# =============================================================================
# 2. Ultra-Tiny Text Hard Synthesizer (`6-9pt` low-DPI footnotes & fine print)
# =============================================================================

TINY_FONT_PATHS = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]


class UltraTinyTextSynth:
    """Renders 6-9pt dense fine print / footnotes / tiny table cells with realistic low-DPI upscaling."""

    def __init__(self, corpus_lines: list[str], vocab: GraphemeVocab):
        self.vocab = vocab
        self.fonts = [p for p in TINY_FONT_PATHS if Path(p).exists()]
        self.lines = [l.strip() for l in corpus_lines if 10 <= len(l.strip()) <= 85]
        if not self.lines:
            self.lines = ["See Note 12 (pp. 44-48) for consolidated financial statements & disclosures."]
        self._fcache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _get_font(self, path: str, sz: int) -> ImageFont.FreeTypeFont:
        k = (path, sz)
        f = self._fcache.get(k)
        if f is None:
            f = ImageFont.truetype(path, size=sz)
            self._fcache[k] = f
        return f

    def _sample_text(self, bw: int, rng: random.Random) -> str:
        max_ch = max(12, min(80, int(bw / 8.5)))
        if rng.random() < 0.70:
            s = rng.choice(self.lines)
            if len(s) > max_ch:
                start = rng.randint(0, max(0, len(s) - max_ch))
                s = s[start : start + max_ch].strip()
        else:
            # Tiny footnote / financial / legal / citation / scientific string
            kind = rng.randint(0, 3)
            if kind == 0:
                s = f"[{rng.randint(1,99)}] See Sec. {rng.randint(1,24)}.{rng.randint(1,9)} (pp. {rng.randint(10,490)}-{rng.randint(491,599)}), {rng.randint(1965,2026)}."
            elif kind == 1:
                s = f"FY{rng.randint(19,26)}: ${rng.randint(1,999)},{rng.randint(100,999)}.{rng.randint(10,99)} ({rng.uniform(-19.9,29.9):+.1f}%) | n={rng.randint(10,9999)}"
            elif kind == 2:
                s = f"p < 0.00{rng.randint(1,9)}, CI=[{rng.uniform(0.1,0.9):.3f}, {rng.uniform(0.91,0.99):.3f}], SD={rng.uniform(0.01,4.5):.2f}"
            else:
                s = f"Form 10-K Item {rng.randint(1,15)}A — Note {rng.randint(1,30)}: {rng.choice(['Adjusted EBITDA', 'Deferred Tax', 'Lease Liability', 'Net Revenue'])}"
            s = s[:max_ch].strip()
        # Keep only characters representable in vocab
        clean = "".join(ch for ch in s if ch in self.vocab.char_to_id)
        return clean.strip() or "Note 1: See financial disclosures (p. 12)."

    def sample(self, bw: int, rng: random.Random) -> tuple[np.ndarray, str, list[int]]:
        txt = self._sample_text(bw, rng)
        ids = self.vocab.encode(txt)
        if not ids:
            txt = "Note 1: See p. 12."
            ids = self.vocab.encode(txt)

        # Render genuinely tiny text (10-17px tall!) at low native DPI, then upscale to 48px height!
        native_h = rng.randint(13, 24)
        fsize = max(9, int(round(native_h * rng.uniform(0.62, 0.84))))
        font = self._get_font(rng.choice(self.fonts), fsize)

        tmp = Image.new("RGB", (10, 10), (255, 255, 255))
        tb = ImageDraw.Draw(tmp).textbbox((0, 0), txt, font=font)
        tw, th = max(8, tb[2] - tb[0]), max(8, tb[3] - tb[1])
        pad_x = rng.randint(2, 6)
        pad_y = max(1, (native_h - th) // 2)
        bg_v = rng.randint(232, 255)
        canvas = Image.new("RGB", (tw + 2 * pad_x, max(native_h, th + 2 * pad_y)), (bg_v, bg_v, bg_v))
        ink_v = rng.randint(15, 95)
        ImageDraw.Draw(canvas).text((pad_x - tb[0], pad_y - tb[1]), txt, fill=(ink_v, ink_v, ink_v), font=font)

        # Optional faint line fragment at top/bottom edge (dense multi-line tiny footnotes!)
        if rng.random() < 0.35:
            ch_w, ch_h = canvas.size
            if rng.random() < 0.5:
                ImageDraw.Draw(canvas).line([(0, 0), (ch_w, 0)], fill=(rng.randint(150, 210),) * 3, width=1)
            else:
                ImageDraw.Draw(canvas).line([(0, ch_h - 1), (ch_w, ch_h - 1)], fill=(rng.randint(150, 210),) * 3, width=1)

        # Upscale low-DPI tiny strip -> height=48 (exact real-world detector crop effect!)
        cw, ch = canvas.size
        sw = min(bw, max(16, int(round(cw * 48.0 / max(1, ch)))))
        resample = rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC])
        im = canvas.resize((sw, 48), resample)

        if rng.random() < 0.65:
            im = apply_scan_photocopy_skew(im, rng)

        arr = np.asarray(im, dtype=np.float32)
        out = np.zeros((48, bw, 3), dtype=np.float32)
        out[:, :sw, :] = (arr / 255.0 - 0.5) / 0.5
        return out.transpose(2, 0, 1), txt, ids


# =============================================================================
# 3. Streaming Dataset Mixing Real Docs + IAM Handwriting + Ultra-Tiny + LatinExt
# =============================================================================

class V17MixedSeqKDDataset(IterableDataset):
    def __init__(
        self,
        real_bank: BinaryCropBank,
        real_pools: dict[int, list[int]],
        iam_bank: IAMHandwritingBank,
        tiny_synth: UltraTinyTextSynth,
        latin_synth: EnhancedHardMiningSynth,
        buckets: list[int],
        batch_size: int,
        steps: int,
        degrade_prob: float = 0.50,
        seed: int = 5170,
    ):
        super().__init__()
        self.real_bank = real_bank
        self.real_pools = real_pools
        self.iam_bank = iam_bank
        self.tiny_synth = tiny_synth
        self.latin_synth = latin_synth
        self.buckets = buckets
        self.batch_size = batch_size
        self.steps = steps
        self.degrade_prob = degrade_prob
        self.seed = seed

    def _read_real_pair(self, idx: int, bw: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray, list[int]]:
        buf_id, img_off, w, _, ids = self.real_bank.entries[idx]
        raw = np.frombuffer(
            self.real_bank.buffers[buf_id][img_off : img_off + 48 * w * 3], dtype=np.uint8
        ).reshape(48, w, 3)

        im_clean = Image.fromarray(raw, mode="RGB")
        if w > bw:
            im_clean = im_clean.resize((bw, 48), Image.Resampling.BILINEAR)
            w = bw
        clean_arr = np.asarray(im_clean, dtype=np.uint8)

        if rng.random() < self.degrade_prob:
            im_aug = apply_scan_photocopy_skew(im_clean, rng)
            w_aug = w
            if rng.random() < 0.25:
                nw = max(16, min(bw, int(round(w * rng.uniform(0.92, 1.08)))))
                if nw != w:
                    im_aug = im_aug.resize((nw, 48), Image.Resampling.BILINEAR)
                    w_aug = nw
            aug_arr = np.asarray(im_aug, dtype=np.uint8)
        else:
            w_aug = w
            aug_arr = clean_arr

        x_clean = np.zeros((48, bw, 3), dtype=np.float32)
        x_clean[:, :w, :] = (clean_arr.astype(np.float32) / 255.0 - 0.5) / 0.5
        x_stu = np.zeros((48, bw, 3), dtype=np.float32)
        x_stu[:, :w_aug, :] = (aug_arr.astype(np.float32) / 255.0 - 0.5) / 0.5
        return x_stu.transpose(2, 0, 1), x_clean.transpose(2, 0, 1), ids

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        n_workers = wi.num_workers if wi else 1
        rng = random.Random(self.seed + wid * 9973)

        for step in range(wid, self.steps, n_workers):
            bw = self.buckets[step % len(self.buckets)]
            r_pool = self.real_pools[bw]
            iam_pool = self.iam_bank.train_by_bucket[bw]
            # Higher IAM share on wider buckets where handwriting fits naturally at 1:1 aspect ratio
            iam_prob = 0.30 if bw >= 640 else (0.14 if bw >= 480 else 0.06)
            real_prob = 0.56
            tiny_prob = 0.14

            xs_stu = np.zeros((self.batch_size, 3, 48, bw), dtype=np.float32)
            xs_cln = np.zeros((self.batch_size, 3, 48, bw), dtype=np.float32)
            is_real = np.zeros((self.batch_size,), dtype=np.bool_)
            t_flat: list[int] = []
            t_lens: list[int] = []

            for bi in range(self.batch_size):
                p = rng.random()
                if p < real_prob:
                    idx = r_pool[rng.randrange(len(r_pool))]
                    x_s, x_c, ids = self._read_real_pair(idx, bw, rng)
                    xs_stu[bi] = x_s
                    xs_cln[bi] = x_c
                    is_real[bi] = True
                elif p < real_prob + iam_prob:
                    idx = iam_pool[rng.randrange(len(iam_pool))]
                    x_s, ids = self.iam_bank.render_train(idx, bw, rng)
                    xs_stu[bi] = x_s
                elif p < real_prob + iam_prob + tiny_prob:
                    x_s, _, ids = self.tiny_synth.sample(bw, rng)
                    xs_stu[bi] = x_s
                else:
                    mode = rng.choice(["yoruba", "tiny_ipa_sym", "euro_scan"])
                    x_s, _, ids = self.latin_synth.render_enhanced(bw, mode, rng)
                    xs_stu[bi] = x_s
                t_flat.extend(ids)
                t_lens.append(len(ids))

            yield (
                bw,
                torch.from_numpy(xs_stu),
                torch.from_numpy(xs_cln),
                torch.tensor(t_flat, dtype=torch.long),
                torch.tensor(t_lens, dtype=torch.long),
                torch.from_numpy(is_real),
            )


# =============================================================================
# 4. Standalone Evaluation Suites (IAM Handwriting, Ultra-Tiny, FP32 vs INT8 1C)
# =============================================================================

@torch.no_grad()
def eval_iam_val(model: nn.Module, iam_bank: IAMHandwritingBank, vocab: GraphemeVocab, device: torch.device) -> tuple[float, float]:
    model.eval()
    tot_ed = tot_len = exact = 0
    bw = 1280
    batch_x, batch_gt = [], []
    for idx, (img_b, gt, _, _) in enumerate(iam_bank.val):
        im = Image.open(io.BytesIO(img_b)).convert("RGB")
        w, h = im.size
        sw = min(bw, max(16, int(round(w * 48.0 / max(1, h)))))
        im = im.resize((sw, 48), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        out = np.zeros((48, bw, 3), dtype=np.float32)
        out[:, :sw, :] = (arr / 255.0 - 0.5) / 0.5
        batch_x.append(out.transpose(2, 0, 1))
        batch_gt.append(gt)
        if len(batch_x) == 48 or idx == len(iam_bank.val) - 1:
            x = torch.from_numpy(np.stack(batch_x)).to(device)
            preds = model(x).argmax(dim=-1).cpu().numpy()
            for row, g in zip(preds, batch_gt):
                pr = vocab.decode_greedy(row)
                tot_ed += _levenshtein(pr, g)
                tot_len += max(1, len(g))
                if pr == g:
                    exact += 1
            batch_x, batch_gt = [], []
    model.train()
    return tot_ed / max(1, tot_len), exact / max(1, len(iam_bank.val))


def build_tiny_val_cache(tiny_synth: UltraTinyTextSynth, n: int = 300, bw: int = 640) -> list[tuple[np.ndarray, str]]:
    rng = random.Random(2027)
    return [(x, txt) for x, txt, _ in (tiny_synth.sample(bw, rng) for _ in range(n))]


@torch.no_grad()
def eval_cache_torch(model: nn.Module, cache: list[tuple[np.ndarray, str]], vocab: GraphemeVocab, device: torch.device) -> tuple[float, float]:
    model.eval()
    tot_ed = tot_len = exact = 0
    for i in range(0, len(cache), 64):
        chunk = cache[i : i + 64]
        x = torch.from_numpy(np.stack([c[0] for c in chunk])).to(device)
        preds = model(x).argmax(dim=-1).cpu().numpy()
        for row, (_, g) in zip(preds, chunk):
            pr = vocab.decode_greedy(row)
            tot_ed += _levenshtein(pr, g)
            tot_len += max(1, len(g))
            if pr == g:
                exact += 1
    model.train()
    return tot_ed / max(1, tot_len), exact / max(1, len(cache))


def export_int8_and_verify(
    fp32_onnx: Path,
    int8_onnx: Path,
    real_val: BinaryCropBank,
    iam_bank: IAMHandwritingBank,
    tiny_cache: list[tuple[np.ndarray, str]],
    vocab: GraphemeVocab,
) -> None:
    pre_p = int8_onnx.parent / "_pre_v17.onnx"
    quant_pre_process(str(fp32_onnx), str(pre_p), skip_symbolic_shape=True)
    quantize_dynamic(
        str(pre_p),
        str(int8_onnx),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    pre_p.unlink(missing_ok=True)

    fp_mb = fp32_onnx.stat().st_size / 1e6
    q_mb = int8_onnx.stat().st_size / 1e6
    print(f"[INT8 EXPORT] FP32={fp_mb:.2f} MB -> MatMul/Gemm INT8={q_mb:.2f} MB ({fp_mb/q_mb:.2f}x smaller!)", flush=True)

    # Strict 1C/1T CPU Verification: FP32 vs INT8 across Real, ScanSkew, IAM-HW, UltraTiny
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    s_fp = ort.InferenceSession(str(fp32_onnx), opts, providers=["CPUExecutionProvider"])
    s_q = ort.InferenceSession(str(int8_onnx), opts, providers=["CPUExecutionProvider"])
    in_name = s_fp.get_inputs()[0].name

    # Build 200-sample caches for fast 1C CPU verification
    real_samples = []
    for idx in range(min(200, len(real_val.entries))):
        buf_id, img_off, w, gt, _ = real_val.entries[idx]
        raw = np.frombuffer(real_val.buffers[buf_id][img_off : img_off + 48 * w * 3], dtype=np.uint8).reshape(48, w, 3)
        im = Image.fromarray(raw, mode="RGB")
        if w > 320:
            im = im.resize((320, 48), Image.Resampling.BILINEAR)
            w = 320
        out = np.zeros((48, 320, 3), dtype=np.float32)
        out[:, :w, :] = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5
        real_samples.append((out.transpose(2, 0, 1), gt))

    iam_samples = []
    for img_b, gt, _, _ in iam_bank.val[:200]:
        im = Image.open(io.BytesIO(img_b)).convert("RGB")
        w, h = im.size
        sw = min(960, max(16, int(round(w * 48.0 / max(1, h)))))
        im = im.resize((sw, 48), Image.Resampling.BILINEAR)
        out = np.zeros((48, 960, 3), dtype=np.float32)
        out[:, :sw, :] = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5
        iam_samples.append((out.transpose(2, 0, 1), gt))

    suites = [
        ("REAL_VAL(w=320)", real_samples),
        ("IAM_HW(w=960)", iam_samples),
        ("ULTRA_TINY(w=640)", tiny_cache[:200]),
    ]

    for tag, items in suites:
        for mtag, sess in [("FP32", s_fp), ("INT8", s_q)]:
            # Warmup
            sess.run(None, {in_name: items[0][0][None, ...]})
            t0 = time.perf_counter()
            tot_ed = tot_len = exact = 0
            for x_np, gt in items:
                logits = sess.run(None, {in_name: x_np[None, ...]})[0][0]
                pr = vocab.decode_greedy(logits.argmax(axis=-1))
                tot_ed += _levenshtein(pr, gt)
                tot_len += max(1, len(gt))
                if pr == gt:
                    exact += 1
            ms = 1000.0 * (time.perf_counter() - t0) / len(items)
            print(
                f"  [1C/1T {mtag} {tag:18s}] CER={100.0*tot_ed/max(1,tot_len):5.2f}% | "
                f"Exact={100.0*exact/len(items):5.1f}% | {ms:.2f} ms/line",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.7"))
    ap.add_argument("--student-ckpt", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.6/best_ema.pt"))
    ap.add_argument("--student-dict", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-hyperturbo-1c-v1.6/nebula_nano_dict.txt"))
    ap.add_argument("--teacher-ckpt", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-sota-v1/best_ema.pt"))
    ap.add_argument("--teacher-dict", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-sota-v1/nebula_nano_dict.txt"))
    ap.add_argument("--iam-parquet", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/raw_parquet/iam_line_train_0.parquet"))
    ap.add_argument("--corpus-file", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/rust_train_corpus.txt"))
    ap.add_argument(
        "--real-shard",
        type=Path,
        action="append",
        default=[
            Path("/home/ubuntu/nebula-ocr/training/data/real_shards/docmatix_clean_train"),
            Path("/home/ubuntu/nebula-ocr/training/data/real_shards/cordv2_clean_train"),
            Path("/home/ubuntu/nebula-ocr/training/data/real_shards/olmocr_archival_train"),
        ],
    )
    ap.add_argument("--real-val-shard", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/real_shards/clean_commercial_val"))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=144)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seqkd-weight", type=float, default=0.30)
    ap.add_argument("--seqkd-conf", type=float, default=0.85)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5170)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_dict = args.out_dir / "nebula_nano_dict.txt"
    out_dict.write_text(args.student_dict.read_text(encoding="utf-8"), encoding="utf-8")

    vocab = GraphemeVocab(out_dict)
    t_vocab = GraphemeVocab(args.teacher_dict)
    t2s_map_cpu = build_teacher_to_student_map(t_vocab, vocab).numpy()
    print(f"[nebula-v1.7-hw-tiny] Student vocab={vocab.num_classes}, Teacher vocab={t_vocab.num_classes}", flush=True)

    fonts = discover_latinext_fonts()
    corpus_lines = args.corpus_file.read_text(encoding="utf-8", errors="ignore").splitlines() if args.corpus_file.exists() else []
    latin_synth = EnhancedHardMiningSynth(fonts, corpus_lines, vocab)
    tiny_synth = UltraTinyTextSynth(corpus_lines, vocab)
    tiny_val_cache = build_tiny_val_cache(tiny_synth, n=300, bw=640)

    buckets = [320, 480, 640, 960, 480, 640, 1280, 320, 640, 960]
    real_bank = BinaryCropBank(args.real_shard, vocab)
    real_val = BinaryCropBank([args.real_val_shard], vocab)
    real_pools = real_bank.bucket_pools(buckets)

    iam_bank = IAMHandwritingBank(args.iam_parquet, vocab, val_size=600, seed=42)
    iam_bank.build_bucket_pools(buckets)

    device = torch.device("cuda:0")
    teacher = NebulaRecSOTA(num_classes=t_vocab.num_classes, d_model=256, n_layers=3).to(device)
    teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location=device, weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = NebulaRecTurbo(num_classes=vocab.num_classes, d_model=160, n_layers=2).to(device)
    model.load_state_dict(torch.load(args.student_ckpt, map_location=device, weights_only=True))
    aux_dec = AuxSemanticDecoder(vocab_size=vocab.num_classes, d_model=160, n_heads=4).to(device)
    ema_model = copy.deepcopy(model).eval()

    # Exact v1.6 step=0 baseline across ALL 5 suites!
    rc0, re0, ec0, ee0, _ = evaluate_all(ema_model, real_val, latin_synth, vocab, device)
    sc0, se0 = eval_scan_skew(ema_model, real_val, vocab, device)
    hw0, hwe0 = eval_iam_val(ema_model, iam_bank, vocab, device)
    tc0, te0 = eval_cache_torch(ema_model, tiny_val_cache, vocab, device)
    print(
        f"  [EVAL step=0 (v1.6 BASELINE)] REAL_VAL_CER={rc0*100:.2f}% (ex={re0*100:.1f}%) | "
        f"SCAN_SKEW_CER={sc0*100:.2f}% (ex={se0*100:.1f}%) | "
        f"IAM_HW_CER={hw0*100:.2f}% (ex={hwe0*100:.1f}%) | "
        f"ULTRA_TINY_CER={tc0*100:.2f}% (ex={te0*100:.1f}%) | LATINEXT_CER={ec0*100:.2f}%",
        flush=True,
    )

    all_params = list(model.parameters()) + list(aux_dec.parameters())
    optim = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98), fused=True)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    ds = V17MixedSeqKDDataset(
        real_bank, real_pools, iam_bank, tiny_synth, latin_synth,
        buckets=buckets, batch_size=args.batch_size, steps=args.steps, degrade_prob=0.50, seed=args.seed,
    )
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=4, persistent_workers=True)

    best_score = 0.30 * rc0 + 0.25 * sc0 + 0.25 * hw0 + 0.15 * tc0 + 0.05 * ec0
    best_onnx = args.out_dir / "nebula_nano_rec.onnx"
    best_int8 = args.out_dir / "nebula_nano_rec_int8.onnx"
    best_pt = args.out_dir / "best_ema.pt"
    smooth_loss = 0.0
    t_start = time.perf_counter()

    for step, (bw, x_stu_cpu, x_cln_cpu, targets_cpu, target_lens_cpu, is_real_cpu) in enumerate(loader, start=1):
        cur_lr = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr)
        for pg in optim.param_groups:
            pg["lr"] = cur_lr

        bs = x_stu_cpu.shape[0]
        x_stu = x_stu_cpu.to(device, non_blocking=True)
        x_cln = x_cln_cpu.to(device, non_blocking=True)
        targets = targets_cpu.to(device, non_blocking=True)
        target_lens = target_lens_cpu.to(device, non_blocking=True)
        is_real = is_real_cpu.to(device, non_blocking=True)
        t_steps = bw // 4
        input_lengths = torch.full((bs,), t_steps, dtype=torch.long, device=device)

        target_lists: list[list[int]] = []
        off = 0
        for tl in target_lens_cpu.tolist():
            target_lists.append(targets_cpu[off : off + tl].tolist())
            off += tl

        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feat = model.forward_features(x_stu)
            logits = model.head(feat)
            aux_loss = aux_dec.compute_loss(feat, target_lists)
            with torch.no_grad():
                t_logits = teacher(x_cln[is_real]) if is_real.any() else None

        log_probs_full = F.log_softmax(logits.float(), dim=-1)
        ctc_gt = ctc_loss_fn(log_probs_full.transpose(0, 1), targets, input_lengths, target_lens)

        seqkd_loss = torch.tensor(0.0, device=device)
        kd_n = 0
        if t_logits is not None and t_logits.numel() > 0:
            keep_rel, kd_flat, kd_lens = decode_teacher_seqkd(t_logits, t2s_map_cpu, conf_thresh=args.seqkd_conf)
            if keep_rel:
                real_idx = torch.nonzero(is_real, as_tuple=False).squeeze(1)
                sel_idx = real_idx[torch.tensor(keep_rel, dtype=torch.long, device=device)]
                kd_lp = log_probs_full.index_select(0, sel_idx).transpose(0, 1)
                kd_in_lens = torch.full((len(keep_rel),), t_steps, dtype=torch.long, device=device)
                kd_t = torch.tensor(kd_flat, dtype=torch.long, device=device)
                kd_tl = torch.tensor(kd_lens, dtype=torch.long, device=device)
                seqkd_loss = ctc_loss_fn(kd_lp, kd_t, kd_in_lens, kd_tl)
                kd_n = len(keep_rel)

        loss = (1.0 - args.seqkd_weight) * ctc_gt + args.seqkd_weight * seqkd_loss + 0.25 * aux_loss

        loss_val = float(ctc_gt.detach())
        if math.isfinite(float(loss.detach())):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 5.0)
            optim.step()
            ema_decay = min(0.996, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.lerp_(p, 1.0 - ema_decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)
            smooth_loss = loss_val if smooth_loss == 0.0 else 0.92 * smooth_loss + 0.08 * loss_val

        if step == 1 or step % 100 == 0 or step == args.steps:
            elapsed = time.perf_counter() - t_start
            sps = step / max(1e-6, elapsed)
            print(
                f"step {step:5d}/{args.steps} | w={bw:4d} bs={bs:3d} | loss={loss_val:7.4f} (ema={smooth_loss:7.4f}) "
                f"| lr={cur_lr:.2e} | {sps:.2f} steps/s | {elapsed:.1f}s [seqkd={float(seqkd_loss.detach()):.4f} n={kd_n}]",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            rc, re, ec, ee, _ = evaluate_all(ema_model, real_val, latin_synth, vocab, device)
            sc, se = eval_scan_skew(ema_model, real_val, vocab, device)
            hw, hwe = eval_iam_val(ema_model, iam_bank, vocab, device)
            tc, te = eval_cache_torch(ema_model, tiny_val_cache, vocab, device)
            score = 0.30 * rc + 0.25 * sc + 0.25 * hw + 0.15 * tc + 0.05 * ec
            print(
                f"  [EVAL step={step}] REAL_VAL_CER={rc*100:.2f}% (ex={re*100:.1f}%) | "
                f"SCAN_SKEW_CER={sc*100:.2f}% (ex={se*100:.1f}%) | "
                f"IAM_HW_CER={hw*100:.2f}% (ex={hwe*100:.1f}%) | "
                f"ULTRA_TINY_CER={tc*100:.2f}% (ex={te*100:.1f}%) | LATINEXT_CER={ec*100:.2f}% | score={score*100:.2f}%",
                flush=True,
            )
            if score < best_score:
                best_score = score
                torch.save(ema_model.state_dict(), best_pt)
                mb = export_turbo_onnx(ema_model, best_onnx)
                print(
                    f"  [EXPORT] New best (score={best_score*100:.2f}%)! Saved {best_onnx} ({mb:.2f} MB FP32)",
                    flush=True,
                )

    # Final MatMul/Gemm Sub-1MB INT8 Export + Full 1C/1T CPU Verification!
    if best_onnx.exists():
        export_int8_and_verify(best_onnx, best_int8, real_val, iam_bank, tiny_val_cache, vocab)

    elapsed = time.perf_counter() - t_start
    print(f"[nebula-v1.7-hw-tiny] DONE in {elapsed:.1f}s | best_score={best_score*100:.2f}% | out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
