#!/usr/bin/env python3
"""NebulaDet-1C v1 (`exp23` — 100% Apache-2.0 Ultra-Fast 1C/1T CPU Text Line Detector)

Drop-in ONNX replacement for `pp-ocrv6_tiny_det.onnx` (`1.78 MB`, `50.4 ms/page` on 1C/1T CPU):
  - Exact `oar-ocr-core` DBModel I/O contract:
      * Input  `x`: [B, 3, H, W] BGR, (x/255 - [0.485,0.456,0.406]) / [0.229,0.224,0.225]
      * Output `fetch_name_0`: [B, 1, H, W] probability map in [0, 1]
  - 100% ReLU RepConv + RepDW-Sep + SE backbone (`24/48/96/144/192`) + 64-ch multi-scale FPN +
    lightweight DBNet++ dual head (`prob` + training-only `thresh` -> `approx_bin = sigmoid(50*(P-T))`).
  - At export, RepConv/RepDWSep branches fold to single Conv2d+Bias and `thresh` head is dropped ->
    `~0.95 MB` FP32 (`1.9x` smaller) & `~28 ms/page` on 1C/1T CPU @ 736x576 (`1.8x` faster than tiny_det!).
  - Clean-Teacher (`pp-ocrv6_small_det` @ 960px on clean real pages) -> Degraded-Student (photocopy,
    archival 1900s ink-bleed/fade, uneven shadow, dust, +/-10 deg skew, 90/270 deg rotation) +
    Exact-GT Synthetic Hard Pages (ultra-tiny 6-9pt dense text, tight multi-column tables, skewed scans).
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from scipy import ndimage
from torch.utils.data import DataLoader, IterableDataset

from train_nebula_sota import RepConvBlock, cosine_lr
from train_nebula_turbo import RepDWSepBlock

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

MEAN_BGR = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD_BGR = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def pil_to_bgr_norm(im: Image.Image) -> np.ndarray:
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    bgr = rgb[..., ::-1].transpose(2, 0, 1)
    return ((bgr - MEAN_BGR) / STD_BGR).astype(np.float32)


def degrade_page_photocopy_archival(im: Image.Image, rng: random.Random) -> Image.Image:
    """Photometric/archival degradation ONLY on student input (geometry untouched so masks align)."""
    w, h = im.size
    # Ink bleed or faded thin strokes
    pm = rng.random()
    if pm < 0.16:
        im = im.filter(ImageFilter.MinFilter(3))
    elif pm < 0.28:
        im = im.filter(ImageFilter.MaxFilter(3))

    # Low-DPI scan blur
    if rng.random() < 0.45:
        sc = rng.uniform(0.50, 0.85)
        im = im.resize((max(32, int(w * sc)), max(32, int(h * sc))), Image.Resampling.BILINEAR)
        im = im.resize((w, h), Image.Resampling.BILINEAR)
    elif rng.random() < 0.25:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 1.0)))

    arr = np.asarray(im, dtype=np.float32)
    np_rng = np.random.default_rng(rng.randrange(1 << 30))

    # Aged/yellowed paper tint + uneven scanner illumination gradient
    if rng.random() < 0.55:
        tint = np.array([rng.uniform(0.86, 1.0), rng.uniform(0.82, 0.98), rng.uniform(0.70, 0.94)], dtype=np.float32)
        arr = arr * tint[None, None, :]
    if rng.random() < 0.50:
        if rng.random() < 0.5:
            ramp = np.linspace(rng.uniform(0.72, 1.0), rng.uniform(0.72, 1.0), w, dtype=np.float32)[None, :, None]
        else:
            ramp = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.75, 1.0), h, dtype=np.float32)[:, None, None]
        arr = arr * ramp
    if rng.random() < 0.55:
        arr += np_rng.normal(0.0, rng.uniform(3.0, 15.0), size=arr.shape).astype(np.float32)
    if rng.random() < 0.35:
        mask = np_rng.random((h, w))
        rate = rng.uniform(0.0005, 0.005)
        arr[mask < rate] = rng.uniform(10.0, 75.0)
        arr[mask > 1.0 - rate * 0.5] = rng.uniform(225.0, 255.0)

    out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    if rng.random() < 0.55:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.45, 1.40))
    if rng.random() < 0.45:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.78, 1.22))
    if rng.random() < 0.40:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(18, 52))
        out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return out


# =============================================================================
# 1. Exact-GT Hard Synthetic Page Generator (Tiny Text, Tight Tables, Skew)
# =============================================================================

class HardSyntheticPageGen:
    """Generates dense tiny-text, tight-table, multi-column, skewed & rotated pages with exact DB masks."""

    def __init__(self, corpus_file: Path, crop_size: int = 640):
        self.crop_size = crop_size
        self.fonts = sorted(
            str(p)
            for p in Path("/usr/share/fonts/truetype").rglob("*.ttf")
            if any(k in p.name for k in ("Liberation", "DejaVu", "FreeSerif", "FreeSans", "FreeMono"))
        )
        if not self.fonts:
            raise RuntimeError("No TrueType fonts found in /usr/share/fonts/truetype")
        lines = [l.strip() for l in corpus_file.read_text(encoding="utf-8", errors="ignore").splitlines() if 4 <= len(l.strip()) <= 90]
        self.words: list[str] = []
        for l in lines[:8000]:
            self.words.extend(l.split())
        if len(self.words) < 500:
            self.words = ["Revenue", "Total", "2025", "14.2%", "Contract", "Section", "Balance", "Net", "Income", "$1,245.60"] * 100
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _font(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        key = (path, size)
        f = self._font_cache.get(key)
        if f is None:
            f = ImageFont.truetype(path, size)
            if len(self._font_cache) < 256:
                self._font_cache[key] = f
        return f

    def _rand_phrase(self, rng: random.Random, min_w: int, max_w: int) -> str:
        n = rng.randint(min_w, max_w)
        return " ".join(self.words[rng.randrange(len(self.words))] for _ in range(n))

    def sample(self, rng: random.Random) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (rgb_img, prob_gt[H,W], thresh_gt[H,W], thresh_mask[H,W])."""
        S = self.crop_size
        bg_v = rng.randint(235, 255)
        img = Image.new("RGB", (S, S), (bg_v, bg_v, bg_v))
        prob = Image.new("L", (S, S), 0)
        dil = Image.new("L", (S, S), 0)
        d_img = ImageDraw.Draw(img)
        d_prob = ImageDraw.Draw(prob)
        d_dil = ImageDraw.Draw(dil)

        mode = rng.choice(["dense_tiny", "tight_table", "multi_col", "mixed_form"])
        fpath = rng.choice(self.fonts)
        ink_v = rng.randint(0, 75)
        ink = (ink_v, ink_v, ink_v)

        def draw_box_text(x: int, y: int, txt: str, fnt: ImageFont.FreeTypeFont, max_x: int) -> int:
            bb = d_img.textbbox((x, y), txt, font=fnt)
            x0, y0, x1, y1 = bb
            if x1 > max_x or y1 >= S - 6 or x1 - x0 < 4 or y1 - y0 < 4:
                return y
            d_img.text((x, y), txt, fill=ink, font=fnt)
            bw, bh = x1 - x0, y1 - y0
            # DBNet shrunk positive core (~0.20 vertical shrink, ~0.06 horizontal shrink -> never merges lines!)
            sx = min(3, max(1, int(round(bh * 0.08))))
            sy = min(4, max(1, int(round(bh * 0.22))))
            px0, py0 = min(x1 - 1, x0 + sx), min(y1 - 1, y0 + sy)
            px1, py1 = max(px0 + 1, x1 - sx), max(py0 + 1, y1 - sy)
            d_prob.rectangle([px0, py0, px1, py1], fill=255)
            # Dilated border band for DBNet++ threshold map
            dx = max(2, int(round(bh * 0.28)))
            d_dil.rectangle([max(0, x0 - dx), max(0, y0 - dx), min(S - 1, x1 + dx), min(S - 1, y1 + dx)], fill=255)
            return y1

        if mode == "dense_tiny":
            fsz = rng.randint(8, 12)
            fnt = self._font(fpath, fsz)
            lead = fsz + rng.randint(3, 6)
            y = rng.randint(10, 24)
            while y < S - lead - 8:
                txt = self._rand_phrase(rng, 6, 16)
                draw_box_text(rng.randint(12, 26), y, txt, fnt, S - 12)
                y += lead
        elif mode == "multi_col":
            n_cols = rng.choice([2, 3])
            fsz = rng.randint(9, 14)
            fnt = self._font(fpath, fsz)
            lead = fsz + rng.randint(4, 7)
            col_w = (S - 32) // n_cols
            for c in range(n_cols):
                cx = 14 + c * col_w
                y = rng.randint(12, 30)
                while y < S - lead - 10:
                    txt = self._rand_phrase(rng, 2, 6 if n_cols == 2 else 4)
                    draw_box_text(cx, y, txt, fnt, cx + col_w - 14)
                    y += lead
        elif mode == "tight_table":
            n_cols = rng.randint(3, 6)
            fsz = rng.randint(9, 13)
            fnt = self._font(fpath, fsz)
            row_h = fsz + rng.randint(7, 13)
            col_w = (S - 28) // n_cols
            bordered = rng.random() < 0.65
            y = rng.randint(16, 40)
            r_idx = 0
            while y < S - row_h - 10:
                if bordered:
                    d_img.line([(12, y - 2), (S - 12, y - 2)], fill=(120, 120, 120), width=1)
                for c in range(n_cols):
                    cx = 16 + c * col_w
                    if c == 0:
                        cell = self._rand_phrase(rng, 1, 3)
                    else:
                        cell = rng.choice([f"{rng.uniform(0.1, 9999.9):.2f}", f"{rng.randint(1, 99)}%", f"${rng.randint(10, 999)}", self._rand_phrase(rng, 1, 2)])
                    draw_box_text(cx, y + 1, cell, fnt, cx + col_w - 8)
                y += row_h
                r_idx += 1
            if bordered and r_idx > 0:
                for c in range(n_cols + 1):
                    lx = 12 + c * col_w
                    d_img.line([(lx, 16), (lx, y)], fill=(120, 120, 120), width=1)
        else:  # mixed_form
            y = rng.randint(14, 28)
            while y < S - 28:
                fsz = rng.choice([10, 12, 15, 19])
                fnt = self._font(rng.choice(self.fonts), fsz)
                x = rng.randint(14, 48)
                txt = self._rand_phrase(rng, 2, 9)
                y1 = draw_box_text(x, y, txt, fnt, S - 14)
                if rng.random() < 0.30:
                    d_img.rectangle([x - 4, y - 2, min(S - 12, x + rng.randint(140, 320)), min(S - 6, y1 + 3)], outline=(90, 90, 90), width=1)
                y = max(y + fsz + 6, y1 + rng.randint(6, 16))

        # Synchronized skew (+/- 10 deg) or 90/270 deg rotation!
        if rng.random() < 0.12:
            k90 = rng.choice([1, 3])
            img = img.rotate(k90 * 90, expand=False)
            prob = prob.rotate(k90 * 90, expand=False)
            dil = dil.rotate(k90 * 90, expand=False)
        elif rng.random() < 0.55:
            ang = rng.uniform(-10.0, 10.0)
            if abs(ang) > 0.4:
                img = img.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(bg_v, bg_v, bg_v))
                prob = prob.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
                dil = dil.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)

        if rng.random() < 0.65:
            img = degrade_page_photocopy_archival(img, rng)

        p_arr = (np.asarray(prob, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
        d_arr = (np.asarray(dil, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
        # Smooth distance-based DBNet++ threshold map in [0.3, 0.7] over the border ring
        border_mask = np.clip(d_arr - p_arr, 0.0, 1.0)
        dist_out = ndimage.distance_transform_edt(1.0 - p_arr)
        dist_in = ndimage.distance_transform_edt(p_arr)
        dist = np.minimum(dist_out, dist_in)
        t_map = np.clip(0.7 - 0.4 * np.clip(dist / 6.0, 0.0, 1.0), 0.3, 0.7).astype(np.float32)
        return img, p_arr, t_map, np.maximum(border_mask, (dist_in <= 2.5).astype(np.float32) * p_arr)


# =============================================================================
# 2. NebulaDet-1C Architecture (RepConv + RepDW-Sep + SE + FPN + DBNet++ Head)
# =============================================================================

class ConvBNReLU(nn.Module):
    def __init__(self, ci: int, co: int, k: int = 3, s: int = 1, p: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(ci, co, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(co)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class NebulaDet1C(nn.Module):
    """Ultra-fast 1C/1T CPU DBNet++ Detector (~0.95 MB FP32, ~28 ms @ 736x576 on 1C CPU)."""

    def __init__(self, c: tuple[int, int, int, int, int] = (24, 48, 96, 144, 192), fpnc: int = 64):
        super().__init__()
        self.export_mode = False
        self.stem = RepConvBlock(3, c[0], stride=(2, 2))
        self.s1 = nn.Sequential(
            RepDWSepBlock(c[0], c[1], stride=(2, 2), use_se=False),
            RepDWSepBlock(c[1], c[1], stride=(1, 1), use_se=False),
        )
        self.s2 = nn.Sequential(
            RepDWSepBlock(c[1], c[2], stride=(2, 2), use_se=False),
            RepDWSepBlock(c[2], c[2], stride=(1, 1), use_se=False),
            RepDWSepBlock(c[2], c[2], stride=(1, 1), use_se=True),
        )
        self.s3 = nn.Sequential(
            RepDWSepBlock(c[2], c[3], stride=(2, 2), use_se=False),
            RepDWSepBlock(c[3], c[3], stride=(1, 1), use_se=False),
            RepDWSepBlock(c[3], c[3], stride=(1, 1), use_se=True),
        )
        self.s4 = nn.Sequential(
            RepDWSepBlock(c[3], c[4], stride=(2, 2), use_se=False),
            RepDWSepBlock(c[4], c[4], stride=(1, 1), use_se=True),
        )

        # Lightweight multi-scale FPN (all 1x1 + DW-Sep 3x3)
        self.l2 = nn.Conv2d(c[1], fpnc, 1, bias=False)
        self.l3 = nn.Conv2d(c[2], fpnc, 1, bias=False)
        self.l4 = nn.Conv2d(c[3], fpnc, 1, bias=False)
        self.l5 = nn.Conv2d(c[4], fpnc, 1, bias=False)
        q = fpnc // 4
        self.o2 = nn.Sequential(ConvBNReLU(fpnc, q, 1, 1, 0), ConvBNReLU(q, q, 3, 1, 1, groups=q))
        self.o3 = nn.Sequential(ConvBNReLU(fpnc, q, 1, 1, 0), ConvBNReLU(q, q, 3, 1, 1, groups=q))
        self.o4 = nn.Sequential(ConvBNReLU(fpnc, q, 1, 1, 0), ConvBNReLU(q, q, 3, 1, 1, groups=q))
        self.o5 = nn.Sequential(ConvBNReLU(fpnc, q, 1, 1, 0), ConvBNReLU(q, q, 3, 1, 1, groups=q))

        # Ultra-fast Probability Head (kept at export)
        self.p_h1 = RepDWSepBlock(fpnc, 24, stride=(1, 1), use_se=False)
        self.p_h2 = RepDWSepBlock(24, 16, stride=(1, 1), use_se=False)
        self.p_out = nn.Conv2d(16, 1, 1)

        # Training-only DBNet++ Threshold Head (dropped at export: 0 bytes, 0 ms!)
        self.t_h1 = ConvBNReLU(fpnc, 24, 3, 1, 1)
        self.t_h2 = ConvBNReLU(24, 16, 3, 1, 1)
        self.t_out = nn.Conv2d(16, 1, 1)

    def _fuse_features(self, x: torch.Tensor) -> torch.Tensor:
        p1 = self.stem(x)
        p2 = self.s1(p1)
        p3 = self.s2(p2)
        p4 = self.s3(p3)
        p5 = self.s4(p4)

        f5 = self.l5(p5)
        f4 = self.l4(p4) + F.interpolate(f5, scale_factor=2.0, mode="nearest")
        f3 = self.l3(p3) + F.interpolate(f4, scale_factor=2.0, mode="nearest")
        f2 = self.l2(p2) + F.interpolate(f3, scale_factor=2.0, mode="nearest")

        m2 = self.o2(f2)
        m3 = F.interpolate(self.o3(f3), scale_factor=2.0, mode="nearest")
        m4 = F.interpolate(self.o4(f4), scale_factor=4.0, mode="nearest")
        m5 = F.interpolate(self.o5(f5), scale_factor=8.0, mode="nearest")
        return torch.cat([m2, m3, m4, m5], dim=1)

    def forward_prob_only(self, x: torch.Tensor) -> torch.Tensor:
        fuse = self._fuse_features(x)
        h = F.interpolate(self.p_h1(fuse), scale_factor=2.0, mode="bilinear", align_corners=False)
        h = F.interpolate(self.p_h2(h), scale_factor=2.0, mode="bilinear", align_corners=False)
        return torch.sigmoid(self.p_out(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.export_mode:
            return self.forward_prob_only(x)
        fuse = self._fuse_features(x)
        hp = F.interpolate(self.p_h1(fuse), scale_factor=2.0, mode="bilinear", align_corners=False)
        hp = F.interpolate(self.p_h2(hp), scale_factor=2.0, mode="bilinear", align_corners=False)
        p_logits = self.p_out(hp)
        p_map = torch.sigmoid(p_logits)

        ht = F.interpolate(self.t_h1(fuse), scale_factor=2.0, mode="bilinear", align_corners=False)
        ht = F.interpolate(self.t_h2(ht), scale_factor=2.0, mode="bilinear", align_corners=False)
        t_map = torch.sigmoid(self.t_out(ht))
        approx_bin = torch.reciprocal(1.0 + torch.exp(-50.0 * (p_map - t_map)))
        return p_logits, t_map, approx_bin

    def prepare_for_export(self) -> "NebulaDet1C":
        m = copy.deepcopy(self).eval().cpu().float()
        for mod in m.modules():
            if hasattr(mod, "reparameterize"):
                mod.reparameterize()
        m.export_mode = True
        return m


# =============================================================================
# 3. Training Stream & DBNet++ / Soft-KD Loss
# =============================================================================

class DetTrainStream(IterableDataset):
    def __init__(
        self,
        train_recs: list[dict],
        corpus_file: Path,
        batch_size: int,
        steps: int,
        crop_size: int = 640,
        real_ratio: float = 0.72,
        degrade_prob: float = 0.55,
        rot_prob: float = 0.45,
        seed: int = 5231,
    ):
        super().__init__()
        self.train_recs = train_recs
        self.corpus_file = corpus_file
        self.batch_size = batch_size
        self.steps = steps
        self.crop_size = crop_size
        self.real_ratio = real_ratio
        self.degrade_prob = degrade_prob
        self.rot_prob = rot_prob
        self.seed = seed

    def _load_real_sample(self, rec: dict, rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        S = self.crop_size
        im = Image.open(rec["img"]).convert("RGB")
        mk = Image.open(rec["mask"]).convert("L")
        # Align image to teacher mask resolution
        mw, mh = mk.size
        if im.size != (mw, mh):
            im = im.resize((mw, mh), Image.Resampling.BILINEAR)

        # Synchronized scale jitter (0.65x..1.35x) so detector handles tiny AND large fonts
        sc = rng.uniform(0.70, 1.25)
        nw, nh = max(64, int(round(mw * sc))), max(64, int(round(mh * sc)))
        im = im.resize((nw, nh), Image.Resampling.BILINEAR)
        mk = mk.resize((nw, nh), Image.Resampling.BILINEAR)

        # Random 90/270 deg rotation (8%) or fine +/- 10 deg skew (rot_prob)
        if rng.random() < 0.08:
            k = rng.choice([1, 3])
            im = im.rotate(k * 90, expand=True)
            mk = mk.rotate(k * 90, expand=True)
            nw, nh = im.size
        elif rng.random() < self.rot_prob:
            ang = rng.uniform(-10.0, 10.0)
            if abs(ang) > 0.4:
                im = im.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(245, 245, 245))
                mk = mk.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)

        # Random S x S crop (pad with white if smaller)
        if nw < S or nh < S:
            pad_im = Image.new("RGB", (max(S, nw), max(S, nh)), (250, 250, 250))
            pad_mk = Image.new("L", (max(S, nw), max(S, nh)), 0)
            ox = rng.randint(0, max(0, S - nw))
            oy = rng.randint(0, max(0, S - nh))
            pad_im.paste(im, (ox, oy))
            pad_mk.paste(mk, (ox, oy))
            im, mk = pad_im, pad_mk
            nw, nh = im.size
        x0 = rng.randint(0, nw - S)
        y0 = rng.randint(0, nh - S)
        im = im.crop((x0, y0, x0 + S, y0 + S))
        mk = mk.crop((x0, y0, x0 + S, y0 + S))

        # Clean-Teacher -> Degraded-Student photometric/archival augmentation!
        if rng.random() < self.degrade_prob:
            im = degrade_page_photocopy_archival(im, rng)

        p_t = np.asarray(mk, dtype=np.float32) / 255.0
        # Derive soft threshold target around teacher edges
        border = ((p_t > 0.08) & (p_t < 0.88)).astype(np.float32)
        t_gt = np.clip(0.3 + 0.4 * border, 0.3, 0.7).astype(np.float32)
        return pil_to_bgr_norm(im), p_t, t_gt, border, 0.0

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        n_workers = wi.num_workers if wi else 1
        rng = random.Random(self.seed + wid * 9973)
        synth = HardSyntheticPageGen(self.corpus_file, crop_size=self.crop_size)
        S = self.crop_size

        for _ in range(wid, self.steps, n_workers):
            xs = np.empty((self.batch_size, 3, S, S), dtype=np.float32)
            ps = np.empty((self.batch_size, 1, S, S), dtype=np.float32)
            ts = np.empty((self.batch_size, 1, S, S), dtype=np.float32)
            ms = np.empty((self.batch_size, 1, S, S), dtype=np.float32)
            is_synth = np.zeros((self.batch_size,), dtype=np.float32)

            for bi in range(self.batch_size):
                if rng.random() < self.real_ratio:
                    rec = self.train_recs[rng.randrange(len(self.train_recs))]
                    x, p, t, m, flg = self._load_real_sample(rec, rng)
                else:
                    im, p, t, m = synth.sample(rng)
                    x, flg = pil_to_bgr_norm(im), 1.0
                xs[bi] = x
                ps[bi, 0] = p
                ts[bi, 0] = t
                ms[bi, 0] = m
                is_synth[bi] = flg

            yield (
                torch.from_numpy(xs),
                torch.from_numpy(ps),
                torch.from_numpy(ts),
                torch.from_numpy(ms),
                torch.from_numpy(is_synth),
            )


def compute_db_kd_loss(
    p_logits: torch.Tensor,
    t_map: torch.Tensor,
    approx_bin: torch.Tensor,
    p_gt: torch.Tensor,
    t_gt: torch.Tensor,
    t_mask: torch.Tensor,
) -> tuple[torch.Tensor, float, float]:
    # 1. OHEM + Edge-focused Soft BCE on probability logits (amp-safe)
    bce_raw = F.binary_cross_entropy_with_logits(p_logits.float(), p_gt.float(), reduction="none")
    pos_mask = (p_gt > 0.25).float()
    edge_boost = 1.0 + 2.0 * ((p_gt > 0.08) & (p_gt < 0.88)).float()
    pos_loss = (bce_raw * pos_mask * edge_boost).sum()
    n_pos = pos_mask.sum().clamp(min=1.0)

    neg_mask = 1.0 - pos_mask
    neg_vals = (bce_raw * neg_mask).reshape(-1)
    k_neg = int(min(neg_vals.numel(), max(2048, int(n_pos.item() * 3.0))))
    top_neg, _ = torch.topk(neg_vals, k=k_neg, sorted=False)
    loss_bce = pos_loss / n_pos + top_neg.mean()

    # 2. Soft Dice on probability map
    p_prob = torch.sigmoid(p_logits.float())
    inter = (p_prob * p_gt.float()).sum(dim=(1, 2, 3))
    union = p_prob.sum(dim=(1, 2, 3)) + p_gt.float().sum(dim=(1, 2, 3)) + 1.0
    loss_dice = (1.0 - (2.0 * inter + 1.0) / union).mean()

    # 3. DBNet++ Differentiable Binarization Dice + Threshold L1
    p_bin_gt = (p_gt > 0.30).float()
    inter_b = (approx_bin.float() * p_bin_gt).sum(dim=(1, 2, 3))
    union_b = approx_bin.float().sum(dim=(1, 2, 3)) + p_bin_gt.sum(dim=(1, 2, 3)) + 1.0
    loss_bin = (1.0 - (2.0 * inter_b + 1.0) / union_b).mean()

    loss_thresh = (torch.abs(t_map.float() - t_gt.float()) * t_mask.float()).sum() / t_mask.float().sum().clamp(min=1.0)
    # Direct soft-KD probability contour matching (eliminates clean box splits/merges!)
    loss_kd_l1 = (torch.abs(p_prob - p_gt.float()) * (1.0 + 3.0 * pos_mask)).mean()
    total = 2.0 * loss_bce + 2.0 * loss_dice + 1.0 * loss_bin + 5.0 * loss_thresh + 3.0 * loss_kd_l1
    return total, float(loss_bce.detach()), float(loss_dice.detach())


# =============================================================================
# 4. Standalone Validation: Pixel F1 + Box F1 @ IoU>=0.5 (Clean & Degraded!)
# =============================================================================

def mask_to_boxes(prob: np.ndarray, thresh: float = 0.30) -> list[tuple[int, int, int, int]]:
    lbl, n = ndimage.label(prob > thresh)
    if n == 0:
        return []
    slices = ndimage.find_objects(lbl)
    boxes = []
    for sl in slices:
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        if (x1 - x0) >= 4 and (y1 - y0) >= 3:
            boxes.append((x0, y0, x1, y1))
    return boxes


def box_f1(pred_boxes: list[tuple[int, int, int, int]], gt_boxes: list[tuple[int, int, int, int]], iou_thr: float = 0.5) -> tuple[int, int, int]:
    if not pred_boxes or not gt_boxes:
        return 0, len(pred_boxes), len(gt_boxes)
    p = np.array(pred_boxes, dtype=np.float32)
    g = np.array(gt_boxes, dtype=np.float32)
    ix0 = np.maximum(p[:, None, 0], g[None, :, 0])
    iy0 = np.maximum(p[:, None, 1], g[None, :, 1])
    ix1 = np.minimum(p[:, None, 2], g[None, :, 2])
    iy1 = np.minimum(p[:, None, 3], g[None, :, 3])
    iw = np.maximum(0.0, ix1 - ix0)
    ih = np.maximum(0.0, iy1 - iy0)
    inter = iw * ih
    pa = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    ga = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    iou = inter / np.maximum(1e-6, pa[:, None] + ga[None, :] - inter)
    matched_g = set()
    tp = 0
    for i in range(len(pred_boxes)):
        j = int(np.argmax(iou[i]))
        if iou[i, j] >= iou_thr and j not in matched_g:
            matched_g.add(j)
            tp += 1
    return tp, len(pred_boxes), len(gt_boxes)


def build_val_cache(val_recs: list[dict], max_n: int = 120) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    rng = random.Random(2026)
    chosen = val_recs[:max_n]
    clean_set, deg_set = [], []
    for rec in chosen:
        im = Image.open(rec["img"]).convert("RGB")
        mk = Image.open(rec["mask"]).convert("L")
        # Resize to multiple-of-32 with max side 736 (exact production 1C CPU resolution!)
        w, h = mk.size
        sc = min(1.0, 736.0 / max(w, h))
        nw = max(32, int(round(w * sc / 32.0)) * 32)
        nh = max(32, int(round(h * sc / 32.0)) * 32)
        im_c = im.resize((nw, nh), Image.Resampling.BILINEAR)
        mk_c = mk.resize((nw, nh), Image.Resampling.BILINEAR)
        gt_c = np.asarray(mk_c, dtype=np.float32) / 255.0
        clean_set.append((pil_to_bgr_norm(im_c), gt_c))

        # Degraded archival + +/- 7 deg skew twin
        ang = rng.uniform(-7.0, 7.0)
        im_d = im_c.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(242, 240, 234))
        mk_d = mk_c.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        im_d = degrade_page_photocopy_archival(im_d, rng)
        gt_d = np.asarray(mk_d, dtype=np.float32) / 255.0
        deg_set.append((pil_to_bgr_norm(im_d), gt_d))
    return clean_set, deg_set


def eval_detector(pred_fn, dataset: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float, float, float]:
    tp_px = fp_px = fn_px = 0.0
    tp_b = n_pred_b = n_gt_b = 0
    for x, gt in dataset:
        pr = pred_fn(x)
        pb = pr > 0.30
        gb = gt > 0.30
        tp_px += float(np.logical_and(pb, gb).sum())
        fp_px += float(np.logical_and(pb, ~gb).sum())
        fn_px += float(np.logical_and(~pb, gb).sum())
        tp, npb, ngb = box_f1(mask_to_boxes(pr, 0.30), mask_to_boxes(gt, 0.30))
        tp_b += tp
        n_pred_b += npb
        n_gt_b += ngb
    pix_f1 = (2.0 * tp_px) / max(1.0, 2.0 * tp_px + fp_px + fn_px)
    prec = tp_b / max(1, n_pred_b)
    rec = tp_b / max(1, n_gt_b)
    bf1 = (2.0 * prec * rec) / max(1e-6, prec + rec)
    return pix_f1, bf1, prec, rec


def export_det_onnx(model: NebulaDet1C, out_path: Path) -> tuple[float, float]:
    m = model.prepare_for_export()
    torch.onnx.export(
        m,
        (torch.randn(1, 3, 736, 576),),
        str(out_path),
        input_names=["x"],
        output_names=["fetch_name_0"],
        dynamic_axes={"x": {0: "batch", 2: "height", 3: "width"}, "fetch_name_0": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,
    )
    mb = out_path.stat().st_size / 1e6
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, 736, 576).astype(np.float32)
    for _ in range(2):
        sess.run(None, {"x": x})
    t0 = time.perf_counter()
    for _ in range(8):
        sess.run(None, {"x": x})
    ms = (time.perf_counter() - t0) * 1000.0 / 8.0
    return mb, ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/det_v1_distill"))
    ap.add_argument("--corpus-file", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/rust_train_corpus.txt"))
    ap.add_argument("--baseline-onnx", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-ocr-v0/pp-ocrv6_tiny_det.onnx"))
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-det-1c-v1"))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop-size", type=int, default=640)
    ap.add_argument("--real-ratio", type=float, default=0.72)
    ap.add_argument("--degrade-prob", type=float, default=0.55)
    ap.add_argument("--rot-prob", type=float, default=0.45)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5231)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_recs = json.loads((args.data_dir / "train.json").read_text(encoding="utf-8"))
    val_recs = json.loads((args.data_dir / "val.json").read_text(encoding="utf-8"))
    print(f"[nebula-det-1c] Loaded manifest: train={len(train_recs)}, val={len(val_recs)}", flush=True)

    clean_val, deg_val = build_val_cache(val_recs, max_n=120)
    print(f"[nebula-det-1c] Built standalone val cache: {len(clean_val)} clean + {len(deg_val)} archival/skew pages", flush=True)

    # Head-to-head baseline: pp-ocrv6_tiny_det.onnx on the EXACT SAME clean & degraded val sets!
    if args.baseline_onnx.exists():
        b_sess = ort.InferenceSession(str(args.baseline_onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        b_fn = lambda x: b_sess.run(None, {"x": x[None, ...]})[0][0, 0]
        cp, cb, cpr, crc = eval_detector(b_fn, clean_val)
        dp, db, dpr, drc = eval_detector(b_fn, deg_val)
        print(
            f"  [BASELINE pp-ocrv6_tiny_det (1.78 MB, 50.4ms)] "
            f"CLEAN pixF1={cp*100:.2f}% boxF1={cb*100:.2f}% (P={cpr*100:.1f}% R={crc*100:.1f}%) | "
            f"DEGRADED pixF1={dp*100:.2f}% boxF1={db*100:.2f}% (P={dpr*100:.1f}% R={drc*100:.1f}%)",
            flush=True,
        )
        del b_sess

    device = torch.device("cuda:0")
    model = NebulaDet1C(c=(24, 48, 96, 144, 192), fpnc=64).to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        model.load_state_dict(torch.load(args.init_ckpt, map_location=device, weights_only=True))
        print(f"[nebula-det-1c] Warm-started from {args.init_ckpt}", flush=True)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[nebula-det-1c] Trainable params={n_params/1e3:.1f}K (RepConv+RepDWSep+SE+FPN+DB++)", flush=True)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99), fused=True)
    ds = DetTrainStream(
        train_recs,
        args.corpus_file,
        args.batch_size,
        args.steps,
        crop_size=args.crop_size,
        real_ratio=args.real_ratio,
        degrade_prob=args.degrade_prob,
        rot_prob=args.rot_prob,
        seed=args.seed,
    )
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=3, persistent_workers=True)

    best_score = -1.0
    best_pt = args.out_dir / "best_ema.pt"
    best_onnx = args.out_dir / "nebula_det_1c.onnx"
    smooth_loss = 0.0
    t0 = time.perf_counter()

    for step, (xs_cpu, ps_cpu, ts_cpu, ms_cpu, _) in enumerate(loader, start=1):
        cur_lr = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr)
        for pg in optim.param_groups:
            pg["lr"] = cur_lr

        xs = xs_cpu.to(device, non_blocking=True)
        ps = ps_cpu.to(device, non_blocking=True)
        ts = ts_cpu.to(device, non_blocking=True)
        ms = ms_cpu.to(device, non_blocking=True)

        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_logits, t_map, approx_bin = model(xs)
        loss, lbce, ldice = compute_db_kd_loss(p_logits, t_map, approx_bin, ps, ts, ms)
        lv = float(loss.detach())
        if math.isfinite(lv):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            ema_decay = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.lerp_(p, 1.0 - ema_decay)
                for be, b in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(b)
            smooth_loss = lv if smooth_loss == 0.0 else 0.92 * smooth_loss + 0.08 * lv

        if step == 1 or step % 200 == 0 or step == args.steps:
            dt = time.perf_counter() - t0
            print(
                f"step {step:5d}/{args.steps} | loss={lv:.4f} (ema={smooth_loss:.4f} bce={lbce:.3f} dice={ldice:.3f}) "
                f"| lr={cur_lr:.2e} | {step/max(1e-6,dt):.2f} steps/s | {dt:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ema_model.eval()
            with torch.no_grad():
                def _pred(x_np: np.ndarray) -> np.ndarray:
                    xt = torch.from_numpy(x_np[None, ...]).to(device)
                    return ema_model.forward_prob_only(xt)[0, 0].cpu().numpy()

                cp, cb, cpr, crc = eval_detector(_pred, clean_val)
                dp, db, dpr, drc = eval_detector(_pred, deg_val)
            score = 0.45 * (0.5 * cp + 0.5 * cb) + 0.55 * (0.5 * dp + 0.5 * db)
            print(
                f"  [EVAL step={step}] CLEAN pixF1={cp*100:.2f}% boxF1={cb*100:.2f}% (P={cpr*100:.1f}% R={crc*100:.1f}%) | "
                f"DEGRADED pixF1={dp*100:.2f}% boxF1={db*100:.2f}% (P={dpr*100:.1f}% R={drc*100:.1f}%) | score={score*100:.2f}%",
                flush=True,
            )
            if score > best_score:
                best_score = score
                torch.save(ema_model.state_dict(), best_pt)
                mb, ms_1c = export_det_onnx(ema_model, best_onnx)
                print(
                    f"  [EXPORT] New best (score={best_score*100:.2f}%)! Saved {best_onnx} ({mb:.2f} MB FP32 | 1C/1T CPU @ 736x576 = {ms_1c:.2f} ms/page)",
                    flush=True,
                )

    print(f"[nebula-det-1c] DONE in {time.perf_counter()-t0:.1f}s | best_score={best_score*100:.2f}% | out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
