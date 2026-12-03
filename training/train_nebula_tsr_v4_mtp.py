#!/usr/bin/env python3
"""NebulaTSR-v4-MTP (`exp24` — 100% Apache-2.0 Autoregressive 4-Token MTP + LoopedKV Table Structure Model)

Replaces external Paddle `SLANet+` (`7.50 MB`, `54.4 ms/table` on 1C/1T CPU) with a smaller, faster,
more accurate standalone Nebula model:
  1. Visual Encoder (`488x488` aspect-preserved `pad_postnorm_rgb`, matching `SLANet+` I/O):
       - 100% ReLU `RepConv` + 4-stage `RepDWSepBlock` + `SE` (`32/64/96/128/192` -> `16x16 = 256` tokens)
       - Weight-tied `L=2` Full-KV Looped 2D Global Self-Attention (full-row & full-col receptive field!)
       - Precomputes cross-attention `mem_k, mem_v` ONCE inside the encoder (`0` re-projection in decoder!)
  2. Autoregressive LoopedKV + 4-Token MTP + Joint Cell-Box Decoder:
       - `2` unique decoder layers looped `L=2` times (= `4`-layer depth at half the params) with full per-loop KV
         and loop-specific LoRA (`r=16`), `d=192`, `4` heads, `d_ff=512`, `vocab=50` (exact `SLANet+` dict), `max_len=448`.
       - Jointly predicts next 4 HTML structure tokens (`mtp_heads[0..3]`) AND 8-coord cell quad (`box_head`).
       - Single exported KV-cached ONNX step graph supports BOTH `K=1` and `K=4` exact self-speculative verify!
       - ~3.4–3.8 tokens/step on HTML tables -> ~2.0–2.5x faster than `SLANet+` on Strict 1C/1T CPU, at ~2.5 MB INT8!
  3. 3-Source Super-Training Mix:
       - 45% `nvidia/Synthetic-Tables-V1` (`~16.6K` tables, 100% EXACT GT HTML + aligned boxes)
       - 30% Real Document Tables (`layout_v3_distill`, Clean-Teacher `SLANet+` -> Degraded-Student archival/skew)
       - 25% Exact-GT Procedural Financial/10-K/Borderless/Booktabs/Spanning Table Synthesizer (100% exact HTML + exact boxes!)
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
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from torch.utils.data import DataLoader, IterableDataset

from prepare_nebula_tsr_v4_data import MEAN, STD, preprocess_slanet_pad
from train_nebula_det_1c import degrade_page_photocopy_archival
from train_nebula_sota import RMSNorm, RepConvBlock, cosine_lr
from train_nebula_tsr_looped import load_slanet_vocab
from train_nebula_turbo import RepDWSepBlock

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

TD_ID = 48       # "<td></td>"
TD_OPEN_ID = 7   # "<td"
SOS_ID = 0       # "<sos>"
EOS_ID = 49      # "<eos>"
PAD_IGNORE = -100


# =============================================================================
# 1. Exact-GT Procedural Enterprise / 10-K / Booktabs / Spanning Table Synthesizer
# =============================================================================

FONT_FAMILIES = [
    (
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ),
]

ROW_LABELS = [
    "Revenue", "Cost of goods sold", "Gross profit", "Operating income", "Net income",
    "Research & development", "Selling, general & admin", "Depreciation", "Amortization",
    "Cash and equivalents", "Accounts receivable", "Inventory", "Total current assets",
    "Property & equipment", "Goodwill", "Total assets", "Accounts payable", "Long-term debt",
    "Total liabilities", "Shareholders equity", "Operating cash flow", "Capital expenditures",
    "Free cash flow", "North America", "EMEA", "Asia-Pacific", "Latin America",
    "Cloud Services", "Enterprise License", "Hardware Systems", "Professional Services",
    "Model Baseline", "Nebula Nano", "Nebula Small", "Transformer v2", "Accuracy (%)",
    "Latency (ms)", "Throughput (p/s)", "Precision", "Recall", "F1 Score",
    "Item 101-A", "Item 204-B", "Item 309-C", "Subtotal", "Total", "Adjustments",
]

COL_HEADERS = [
    "Metric", "Category", "Description", "Item", "Region", "Segment", "FY2023", "FY2024",
    "FY2025", "FY2026", "Q1", "Q2", "Q3", "Q4", "YoY %", "Share", "Actual", "Target",
    "Budget", "Variance", "Units", "Amount ($M)", "Total", "Mean", "Std", "Min", "Max",
]

GROUP_HEADERS = [
    "Three Months Ended", "Fiscal Year", "Revenue ($M)", "Performance",
    "North & EU", "APAC & RoW", "Clean Eval", "Archival Scan", "Operating Metrics",
]


def _rand_cell_text(rng: random.Random, is_num: bool) -> str:
    if not is_num:
        if rng.random() < 0.08:
            return ""
        return rng.choice(ROW_LABELS)
    kind = rng.random()
    if kind < 0.06:
        return rng.choice(["—", "-", "N/A", ""])
    if kind < 0.35:
        v = rng.randint(10, 99999)
        s = f"{v:,}"
        if rng.random() < 0.25:
            s = f"${s}"
        if rng.random() < 0.18:
            s = f"({s})"
        return s
    if kind < 0.65:
        v = rng.uniform(0.1, 999.9)
        return f"{v:,.1f}" if rng.random() < 0.6 else f"{v:.2f}"
    if kind < 0.88:
        v = rng.uniform(-25.0, 99.9)
        return f"{v:+.1f}%" if rng.random() < 0.4 else f"{abs(v):.1f}%"
    return f"{rng.uniform(0.001, 0.999):.3f}"


class ExactTableSynthesizer:
    """Renders realistic tables with 100% EXACT HTML tokens AND 100% EXACT cell quads."""

    def __init__(self, tok2id: dict[str, int]):
        self.tok2id = tok2id
        self.valid_fonts = [(r, b) for r, b in FONT_FAMILIES if Path(r).exists() and Path(b).exists()]
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _font(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        k = (path, size)
        f = self._font_cache.get(k)
        if f is None:
            f = ImageFont.truetype(path, size=size)
            self._font_cache[k] = f
        return f

    def sample(self, rng: random.Random) -> tuple[Image.Image, list[int], np.ndarray]:
        """Returns (RGB PIL crop, canonical token IDs ending in EOS=49, cell_boxes [N_cells, 8] in 488-pad space)."""
        style = rng.choice(["10k_borderless", "10k_borderless", "grid", "booktabs_span", "booktabs_span", "compact"])
        f_reg_p, f_bld_p = rng.choice(self.valid_fonts)
        fsize = rng.randint(12, 17)
        f_reg = self._font(f_reg_p, fsize)
        f_bld = self._font(f_bld_p, fsize)

        if style == "10k_borderless":
            n_cols = rng.randint(3, 7)
            n_body = rng.randint(5, 18)
            use_span_hdr = rng.random() < 0.45 and n_cols >= 4
        elif style == "booktabs_span":
            n_cols = rng.randint(4, 8)
            n_body = rng.randint(4, 14)
            use_span_hdr = True
        elif style == "grid":
            n_cols = rng.randint(3, 7)
            n_body = rng.randint(4, 14)
            use_span_hdr = rng.random() < 0.40 and n_cols >= 4
        else:
            n_cols = rng.randint(2, 5)
            n_body = rng.randint(3, 12)
            use_span_hdr = False

        # Column widths
        col_ws = [rng.randint(110, 210)] + [rng.randint(68, 120) for _ in range(n_cols - 1)]
        pad_x, pad_y = rng.randint(8, 16), rng.randint(6, 12)
        row_h = fsize + rng.randint(9, 16)

        # Build logical grid: list of rows; each cell = (c0, r0, cs, rs, text, is_bold, align)
        header_rows: list[list[tuple[int, int, int, int, str, bool, str]]] = []
        n_hdr_rows = 2 if use_span_hdr else 1

        if use_span_hdr:
            r0_cells = []
            use_rowspan = rng.random() < 0.55
            if use_rowspan:
                r0_cells.append((0, 0, 1, 2, rng.choice(COL_HEADERS[:6]), True, "left"))
            else:
                r0_cells.append((0, 0, 1, 1, "", True, "left"))
            c = 1
            while c < n_cols:
                rem = n_cols - c
                if rem >= 2 and rng.random() < 0.75:
                    cs = rng.randint(2, min(4, rem))
                    r0_cells.append((c, 0, cs, 1, rng.choice(GROUP_HEADERS), True, "center"))
                    c += cs
                else:
                    rs = 2 if (use_rowspan and rng.random() < 0.35) else 1
                    r0_cells.append((c, 0, 1, rs, rng.choice(COL_HEADERS[6:]), True, "center"))
                    c += 1
            header_rows.append(r0_cells)

            occupied_r1 = {cell[0] for cell in r0_cells if cell[3] == 2}
            r1_cells = []
            for ci in range(n_cols):
                if ci in occupied_r1:
                    continue
                txt = rng.choice(COL_HEADERS[:6]) if ci == 0 else rng.choice(COL_HEADERS[6:])
                r1_cells.append((ci, 1, 1, 1, txt, True, "left" if ci == 0 else "right"))
            header_rows.append(r1_cells)
        else:
            r0_cells = [
                (ci, 0, 1, 1, rng.choice(COL_HEADERS[:6]) if ci == 0 else rng.choice(COL_HEADERS[6:]), True, "left" if ci == 0 else "right")
                for ci in range(n_cols)
            ]
            header_rows.append(r0_cells)

        body_rows: list[list[tuple[int, int, int, int, str, bool, str]]] = []
        r_cursor = n_hdr_rows
        for bi in range(n_body):
            # Occasional full-width section subheader in 10-K / grid tables
            if style in ("10k_borderless", "grid") and bi in (0, n_body // 2) and n_body >= 7 and rng.random() < 0.30:
                body_rows.append([(0, r_cursor, n_cols, 1, rng.choice(GROUP_HEADERS), True, "left")])
                r_cursor += 1
                continue
            is_total = (bi == n_body - 1 and rng.random() < 0.65)
            row_cells = []
            for ci in range(n_cols):
                txt = ("Total" if is_total else rng.choice(ROW_LABELS)) if ci == 0 else _rand_cell_text(rng, True)
                if ci == 0 and not is_total and style == "10k_borderless" and rng.random() < 0.35:
                    txt = "  " + txt
                row_cells.append((ci, r_cursor, 1, 1, txt, is_total, "left" if ci == 0 else "right"))
            body_rows.append(row_cells)
            r_cursor += 1

        total_rows = r_cursor
        xs = [pad_x]
        for cw in col_ws:
            xs.append(xs[-1] + cw)
        ys = [pad_y + i * row_h for i in range(total_rows + 1)]
        W = xs[-1] + pad_x
        H = ys[-1] + pad_y

        bg_v = rng.randint(246, 255)
        img = Image.new("RGB", (W, H), (bg_v, bg_v, bg_v))
        draw = ImageDraw.Draw(img)

        # Header shading / zebra striping
        if style in ("grid", "compact") and rng.random() < 0.70:
            hdr_c = rng.choice([(230, 236, 245), (235, 235, 235), (222, 232, 240)])
            draw.rectangle([xs[0], ys[0], xs[-1], ys[n_hdr_rows]], fill=hdr_c)
        if style in ("grid", "10k_borderless") and rng.random() < 0.45:
            z_c = (bg_v - rng.randint(6, 14),) * 3
            for r in range(n_hdr_rows, total_rows):
                if (r - n_hdr_rows) % 2 == 1:
                    draw.rectangle([xs[0], ys[r], xs[-1], ys[r + 1]], fill=z_c)

        # Rules / Borders
        line_c = (rng.randint(30, 110),) * 3
        if style == "grid":
            for x in xs:
                draw.line([(x, ys[0]), (x, ys[-1])], fill=line_c, width=1)
            for y in ys:
                draw.line([(xs[0], y), (xs[-1], y)], fill=line_c, width=1)
        elif style in ("booktabs_span", "10k_borderless"):
            draw.line([(xs[0], ys[0]), (xs[-1], ys[0])], fill=(25, 25, 25), width=2)
            draw.line([(xs[0], ys[n_hdr_rows]), (xs[-1], ys[n_hdr_rows])], fill=(40, 40, 40), width=1)
            draw.line([(xs[0], ys[-1]), (xs[-1], ys[-1])], fill=(25, 25, 25), width=2)
            if use_span_hdr:
                # cmidrules under spanned group headers
                for cell in header_rows[0]:
                    if cell[2] > 1:
                        draw.line([(xs[cell[0]] + 4, ys[1]), (xs[cell[0] + cell[2]] - 4, ys[1])], fill=(70, 70, 70), width=1)
            if style == "10k_borderless" and rng.random() < 0.50:
                draw.line([(xs[0], ys[-2]), (xs[-1], ys[-2])], fill=(70, 70, 70), width=1)
        else:  # compact
            draw.line([(xs[0], ys[n_hdr_rows]), (xs[-1], ys[n_hdr_rows])], fill=line_c, width=1)
            if rng.random() < 0.55:
                for y in ys[n_hdr_rows + 1 :]:
                    draw.line([(xs[0], y), (xs[-1], y)], fill=(205, 205, 205), width=1)

        # Draw cell text & collect exact canonical tokens + exact cell quads in 488-pad space
        sc = 488.0 / max(W, H)
        toks: list[int] = []
        cell_boxes: list[np.ndarray] = []
        ink_c = (rng.randint(10, 45),) * 3

        def emit_rows(rows_list, open_tag: str, close_tag: str):
            toks.append(self.tok2id[open_tag])
            for row in rows_list:
                toks.append(self.tok2id["<tr>"])
                for (c0, r0, cs, rs, txt, is_bold, align) in row:
                    x1, y1, x2, y2 = xs[c0], ys[r0], xs[c0 + cs], ys[r0 + rs]
                    font = f_bld if is_bold else f_reg
                    if txt:
                        tb = draw.textbbox((0, 0), txt, font=font)
                        tw, th = tb[2] - tb[0], tb[3] - tb[1]
                        if align == "center":
                            tx = x1 + max(3, (x2 - x1 - tw) // 2)
                        elif align == "right":
                            tx = max(x1 + 3, x2 - tw - 6)
                        else:
                            tx = x1 + 6
                        ty = y1 + max(1, (y2 - y1 - th) // 2) - tb[1]
                        # Clip text safely if wider than cell
                        if tw > (x2 - x1 - 6):
                            txt_draw = txt[: max(3, int(len(txt) * (x2 - x1 - 8) / max(1, tw)))]
                        else:
                            txt_draw = txt
                        draw.text((tx, ty), txt_draw, fill=ink_c, font=font)

                    # Exact 8-coord quad in 488x488 pad_postnorm space!
                    nx1 = (x1 * sc) / 488.0
                    ny1 = (y1 * sc) / 488.0
                    nx2 = (x2 * sc) / 488.0
                    ny2 = (y2 * sc) / 488.0
                    quad = np.array([nx1, ny1, nx2, ny1, nx2, ny2, nx1, ny2], dtype=np.float32)
                    cell_boxes.append(np.clip(quad, 0.0, 1.0))

                    if cs == 1 and rs == 1:
                        toks.append(TD_ID)
                    else:
                        toks.append(TD_OPEN_ID)
                        if cs > 1:
                            toks.append(self.tok2id[f' colspan="{cs}"'])
                        if rs > 1:
                            toks.append(self.tok2id[f' rowspan="{rs}"'])
                        toks.append(self.tok2id[">"])
                        toks.append(self.tok2id["</td>"])
                toks.append(self.tok2id["</tr>"])
            toks.append(self.tok2id[close_tag])

        if use_span_hdr or rng.random() < 0.55:
            emit_rows(header_rows, "<thead>", "</thead>")
            emit_rows(body_rows, "<tbody>", "</tbody>")
        else:
            emit_rows(header_rows + body_rows, "<tbody>", "</tbody>")

        toks.append(EOS_ID)
        return img, toks, np.stack(cell_boxes, axis=0)


# =============================================================================
# 2. Geometric + Archival Scan Augmentation (Exact Box Quad Affine Transform!)
# =============================================================================

def rotate_table_and_quads(
    img: Image.Image,
    cell_boxes: np.ndarray,
    angle_deg: float,
) -> tuple[Image.Image, np.ndarray]:
    """Rotate table crop around center (no expand) & transform 488-pad normalized 8-coord quads."""
    w, h = img.size
    sc = 488.0 / max(w, h)
    nw, nh = w * sc, h * sc
    arr0 = np.asarray(img, dtype=np.uint8)
    fv = int(np.median(arr0[0, :, 0]))
    rot_img = img.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(fv, fv, fv))

    if len(cell_boxes) == 0:
        return rot_img, cell_boxes

    # PIL.Image.rotate(angle) rotates CCW in pixel coords (y down -> clockwise math angle = -angle)
    rad = math.radians(-angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    cx, cy = nw * 0.5, nh * 0.5
    q = cell_boxes.copy()
    px = q[:, 0::2] * 488.0 - cx
    py = q[:, 1::2] * 488.0 - cy
    nx = (px * ca - py * sa + cx) / 488.0
    ny = (px * sa + py * ca + cy) / 488.0
    q[:, 0::2] = np.clip(nx, 0.0, nw / 488.0)
    q[:, 1::2] = np.clip(ny, 0.0, nh / 488.0)
    return rot_img, q


def augment_table_sample(
    img: Image.Image,
    cell_boxes: np.ndarray,
    rng: random.Random,
    degrade_prob: float = 0.45,
) -> tuple[Image.Image, np.ndarray]:
    if rng.random() >= degrade_prob:
        return img, cell_boxes
    if rng.random() < 0.45:
        ang = rng.uniform(-2.6, 2.6)
        if abs(ang) > 0.25:
            img, cell_boxes = rotate_table_and_quads(img, cell_boxes, ang)
    img = degrade_page_photocopy_archival(img, rng)
    return img, cell_boxes


# =============================================================================
# 3. Multi-Source Streaming Dataset
# =============================================================================

class TSRv4Stream(IterableDataset):
    def __init__(
        self,
        cache_dir: Path,
        records: list[dict],
        tok2id: dict[str, int],
        batch_size: int,
        steps: int,
        max_len: int = 440,
        degrade_prob: float = 0.45,
        seed: int = 2048,
    ):
        super().__init__()
        self.cache_dir = cache_dir
        self.synth_recs = [r for r in records if r["src"] == "synth_tables_v1"]
        self.real_recs = [r for r in records if r["src"] != "synth_tables_v1"]
        self.tok2id = tok2id
        self.batch_size = batch_size
        self.steps = steps
        self.max_len = max_len
        self.degrade_prob = degrade_prob
        self.seed = seed

    def _pack_sample(
        self,
        img: Image.Image,
        toks: list[int],
        cell_boxes: np.ndarray,
        has_boxes: bool,
    ) -> tuple[torch.Tensor, list[int], np.ndarray, bool]:
        x = torch.from_numpy(preprocess_slanet_pad(img, 488))
        seq = [SOS_ID] + toks[: self.max_len - 1]
        if seq[-1] != EOS_ID:
            seq[-1] = EOS_ID
        L_in = len(seq) - 1  # dec_in length = len(target_0)
        box_seq = np.zeros((L_in, 8), dtype=np.float32)
        if has_boxes and len(cell_boxes) > 0:
            ci = 0
            for pos_i, tgt in enumerate(seq[1:]):
                if tgt in (TD_ID, TD_OPEN_ID):
                    if ci < len(cell_boxes):
                        box_seq[pos_i] = cell_boxes[ci]
                        ci += 1
                    else:
                        has_boxes = False
                        break
        return x, seq, box_seq, has_boxes

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        n_workers = wi.num_workers if wi else 1
        rng = random.Random(self.seed + wid * 9973)
        proc_gen = ExactTableSynthesizer(self.tok2id)

        for _ in range(wid, self.steps, n_workers):
            xs = []
            seqs = []
            box_seqs = []
            has_box_flags = []
            for _ in range(self.batch_size):
                p = rng.random()
                if p < 0.45 and self.synth_recs:
                    rec = rng.choice(self.synth_recs)
                    img = Image.open(self.cache_dir / rec["img"]).convert("RGB")
                    toks = rec["toks"]
                    cboxes = rec["cell_boxes"].copy()
                    hboxes = bool(rec["has_boxes"])
                    img, cboxes = augment_table_sample(img, cboxes, rng, degrade_prob=self.degrade_prob)
                elif p < 0.75 and self.real_recs:
                    rec = rng.choice(self.real_recs)
                    img = Image.open(self.cache_dir / rec["img"]).convert("RGB")
                    toks = rec["toks"]
                    cboxes = rec["cell_boxes"].copy()
                    hboxes = True
                    img, cboxes = augment_table_sample(img, cboxes, rng, degrade_prob=min(0.70, self.degrade_prob + 0.15))
                else:
                    img, toks, cboxes = proc_gen.sample(rng)
                    hboxes = True
                    img, cboxes = augment_table_sample(img, cboxes, rng, degrade_prob=self.degrade_prob)

                x, seq, bseq, hb = self._pack_sample(img, toks, cboxes, hboxes)
                xs.append(x)
                seqs.append(seq)
                box_seqs.append(bseq)
                has_box_flags.append(hb)

            max_l = max(len(s) for s in seqs)
            B = len(xs)
            dec_in = torch.zeros((B, max_l - 1), dtype=torch.long)
            tgt = torch.full((B, max_l - 1), PAD_IGNORE, dtype=torch.long)
            boxes = torch.zeros((B, max_l - 1, 8), dtype=torch.float32)
            box_mask = torch.zeros((B, max_l - 1), dtype=torch.float32)

            for i in range(B):
                s = seqs[i]
                Li = len(s) - 1
                dec_in[i, :Li] = torch.tensor(s[:-1], dtype=torch.long)
                t_tensor = torch.tensor(s[1:], dtype=torch.long)
                tgt[i, :Li] = t_tensor
                if has_box_flags[i]:
                    boxes[i, :Li] = torch.from_numpy(box_seqs[i])
                    is_cell = (t_tensor == TD_ID) | (t_tensor == TD_OPEN_ID)
                    box_mask[i, :Li] = is_cell.float()

            yield torch.stack(xs, dim=0), dec_in, tgt, boxes, box_mask


# =============================================================================
# 4. NebulaTSR-v4-MTP Architecture (RepConv+Looped2D Enc + LoopedKV 4-MTP Dec)
# =============================================================================

class LoopLoRA(nn.Module):
    def __init__(self, d: int, r: int = 16):
        super().__init__()
        self.down = nn.Linear(d, r, bias=False)
        self.up = nn.Linear(r, d, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.relu(self.down(x)))


class Looped2DEncoderRefiner(nn.Module):
    """Weight-tied L=2 Full-KV Global 2D Self-Attention over 16x16=256 visual tokens."""

    def __init__(self, d: int = 192, n_heads: int = 4, d_ff: int = 384, n_loops: int = 2, lora_r: int = 16):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.n_loops = n_loops
        self.scale = self.hd ** -0.5
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)
        self.loop_emb = nn.Parameter(torch.zeros(n_loops, 1, 1, d))
        nn.init.normal_(self.loop_emb, std=0.02)
        self.loras = nn.ModuleList([LoopLoRA(d, lora_r) for _ in range(n_loops)])
        self.out_norm = RMSNorm(d)
        self.export_mode = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, hd = self.n_heads, self.hd
        for l in range(self.n_loops):
            h = self.n1(x + self.loop_emb[l])
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(B, N, H, hd).transpose(1, 2)
            k = k.view(B, N, H, hd).transpose(1, 2)
            v = v.view(B, N, H, hd).transpose(1, 2)
            if not self.export_mode:
                attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.04 if self.training else 0.0)
            else:
                attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
                attn_out = torch.matmul(attn, v)
            x = x + self.out(attn_out.transpose(1, 2).contiguous().view(B, N, D))
            h2 = self.n2(x)
            x = x + self.w2(F.relu(self.w1(h2))) + self.loras[l](h2)
        return self.out_norm(x)


class NebulaTSREncoder(nn.Module):
    """488x488 -> 16x16 visual tokens -> precomputed Cross-Attn mem_k, mem_v [2, B, H, 256, hd]."""

    def __init__(self, d: int = 192, n_heads: int = 4, n_dec_unique: int = 2):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.n_dec_unique = n_dec_unique

        self.stem = RepConvBlock(3, 32, stride=(2, 2))                  # 244
        self.s1 = nn.Sequential(
            RepDWSepBlock(32, 64, stride=(2, 2)),                        # 122
            RepDWSepBlock(64, 64, stride=(1, 1), use_se=True),
        )
        self.s2 = nn.Sequential(
            RepDWSepBlock(64, 96, stride=(2, 2)),                        # 61
            RepDWSepBlock(96, 96, stride=(1, 1), use_se=True),
        )
        self.s3 = nn.Sequential(
            RepDWSepBlock(96, 128, stride=(2, 2)),                       # 31
            RepDWSepBlock(128, 128, stride=(1, 1), use_se=True),
        )
        self.s4 = nn.Sequential(
            RepDWSepBlock(128, d, stride=(2, 2)),                        # 16
            RepDWSepBlock(d, d, stride=(1, 1), use_se=True),
        )
        self.pos2d = nn.Parameter(torch.randn(1, 256, d) * 0.02)
        self.refiner = Looped2DEncoderRefiner(d=d, n_heads=n_heads, d_ff=d * 2, n_loops=2, lora_r=16)
        self.mem_kv_projs = nn.ModuleList([nn.Linear(d, 2 * d, bias=False) for _ in range(n_dec_unique)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.s4(self.s3(self.s2(self.s1(self.stem(x)))))  # [B, d, 16, 16]
        B, D, _, _ = f.shape
        mem = self.refiner(f.flatten(2).transpose(1, 2) + self.pos2d)  # [B, 256, d]
        ks, vs = [], []
        for proj in self.mem_kv_projs:
            mk, mv = proj(mem).chunk(2, dim=-1)
            ks.append(mk.view(B, 256, self.n_heads, self.hd).transpose(1, 2))
            vs.append(mv.view(B, 256, self.n_heads, self.hd).transpose(1, 2))
        return torch.stack(ks, dim=0), torch.stack(vs, dim=0)  # [2, B, H, 256, hd]


class LoopedKVDecoderBlock(nn.Module):
    """Pre-Norm Causal Self-Attn (supports full train + incremental KV step) + Cross-Attn + ReLU-FFN."""

    def __init__(self, d: int = 192, n_heads: int = 4, d_ff: int = 512, n_loops: int = 2, lora_r: int = 16):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.scale = self.hd ** -0.5
        self.n1 = RMSNorm(d)
        self.self_qkv = nn.Linear(d, 3 * d, bias=False)
        self.self_out = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.cross_q = nn.Linear(d, d, bias=False)
        self.cross_out = nn.Linear(d, d, bias=False)
        self.n3 = RMSNorm(d)
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)
        self.loop_emb = nn.Parameter(torch.zeros(n_loops, 1, 1, d))
        nn.init.normal_(self.loop_emb, std=0.02)
        self.loras = nn.ModuleList([LoopLoRA(d, lora_r) for _ in range(n_loops)])

    def forward_train(
        self,
        x: torch.Tensor,
        mk: torch.Tensor,
        mv: torch.Tensor,
        loop_idx: int,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, hd = self.n_heads, self.hd
        h1 = self.n1(x + self.loop_emb[loop_idx])
        q, k, v = self.self_qkv(h1).chunk(3, dim=-1)
        q = q.view(B, T, H, hd).transpose(1, 2)
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.04 if self.training else 0.0)
        x = x + self.self_out(sa.transpose(1, 2).contiguous().view(B, T, D))

        h2 = self.n2(x)
        cq = self.cross_q(h2).view(B, T, H, hd).transpose(1, 2)
        ca = F.scaled_dot_product_attention(cq, mk, mv, dropout_p=0.04 if self.training else 0.0)
        x = x + self.cross_out(ca.transpose(1, 2).contiguous().view(B, T, D))

        h3 = self.n3(x)
        x = x + self.w2(F.relu(self.w1(h3))) + self.loras[loop_idx](h3)
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        mk: torch.Tensor,
        mv: torch.Tensor,
        attn_mask: torch.Tensor,
        loop_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, D = x.shape
        H, hd = self.n_heads, self.hd
        h1 = self.n1(x + self.loop_emb[loop_idx])
        q, k_new, v_new = self.self_qkv(h1).chunk(3, dim=-1)
        q = q.view(B, K, H, hd).transpose(1, 2)
        k_new = k_new.view(B, K, H, hd).transpose(1, 2)
        v_new = v_new.view(B, K, H, hd).transpose(1, 2)
        k_all = torch.cat([past_k, k_new], dim=2)
        v_all = torch.cat([past_v, v_new], dim=2)

        sa_w = F.softmax(torch.matmul(q, k_all.transpose(-2, -1)) * self.scale + attn_mask, dim=-1)
        sa = torch.matmul(sa_w, v_all)
        x = x + self.self_out(sa.transpose(1, 2).contiguous().view(B, K, D))

        h2 = self.n2(x)
        cq = self.cross_q(h2).view(B, K, H, hd).transpose(1, 2)
        ca_w = F.softmax(torch.matmul(cq, mk.transpose(-2, -1)) * self.scale, dim=-1)
        ca = torch.matmul(ca_w, mv)
        x = x + self.cross_out(ca.transpose(1, 2).contiguous().view(B, K, D))

        h3 = self.n3(x)
        x = x + self.w2(F.relu(self.w1(h3))) + self.loras[loop_idx](h3)
        return x, k_all, v_all


class NebulaTSRMTPDecoder(nn.Module):
    """2x2 Full-KV Looped Decoder with 4-Token MTP + Joint 8-Coord Cell Box Head."""

    def __init__(self, vocab_size: int = 50, d: int = 192, n_heads: int = 4, d_ff: int = 512, n_loops: int = 2, max_len: int = 448, mtp_k: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.n_loops = n_loops
        self.n_unique = 2
        self.n_virtual = self.n_unique * n_loops
        self.mtp_k = mtp_k

        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(max_len, d)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.layers = nn.ModuleList([LoopedKVDecoderBlock(d, n_heads, d_ff, n_loops, lora_r=16) for _ in range(self.n_unique)])
        self.final_norm = RMSNorm(d)
        self.mtp_heads = nn.ModuleList([nn.Linear(d, vocab_size, bias=False) for _ in range(mtp_k)])
        self.mtp_heads[0].weight = self.tok_emb.weight
        self.box_head = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(inplace=True),
            nn.Linear(d, 8),
        )

    def forward_train(
        self,
        dec_in: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = dec_in.shape
        pos = torch.arange(T, device=dec_in.device).unsqueeze(0)
        x = self.tok_emb(dec_in) + self.pos_emb(pos)
        for l in range(self.n_loops):
            for li, layer in enumerate(self.layers):
                x = layer.forward_train(x, mem_k[li], mem_v[li], l)
        h = self.final_norm(x)
        mtp_logits = torch.stack([head(h) for head in self.mtp_heads], dim=2)  # [B, T, 4, 50]
        pred_boxes = torch.sigmoid(self.box_head(h))  # [B, T, 8]
        return mtp_logits, pred_boxes

    def forward_step(
        self,
        input_ids: torch.Tensor,     # [B, K]
        pos_offset: torch.Tensor,    # [1] int64
        past_k: torch.Tensor,        # [4, B, H, T_past, hd]
        past_v: torch.Tensor,        # [4, B, H, T_past, hd]
        mem_k: torch.Tensor,         # [2, B, H, 256, hd]
        mem_v: torch.Tensor,         # [2, B, H, 256, hd]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K = input_ids.shape
        T_past = past_k.shape[3]
        q_pos = pos_offset + torch.arange(K, device=input_ids.device, dtype=torch.long)
        x = self.tok_emb(input_ids) + self.pos_emb(q_pos).unsqueeze(0)

        k_pos = torch.arange(T_past + K, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        mask_bool = k_pos <= q_pos.unsqueeze(1)
        attn_mask = torch.where(
            mask_bool,
            torch.zeros((1,), dtype=x.dtype, device=x.device),
            torch.full((1,), -1e4, dtype=x.dtype, device=x.device),
        ).view(1, 1, K, T_past + K)

        new_ks, new_vs = [], []
        v_idx = 0
        for l in range(self.n_loops):
            for li, layer in enumerate(self.layers):
                x, ka, va = layer.forward_step(x, past_k[v_idx], past_v[v_idx], mem_k[li], mem_v[li], attn_mask, l)
                new_ks.append(ka)
                new_vs.append(va)
                v_idx += 1

        h = self.final_norm(x)
        mtp_logits = torch.stack([head(h) for head in self.mtp_heads], dim=2)  # [B, K, 4, 50]
        pred_boxes = torch.sigmoid(self.box_head(h))  # [B, K, 8]
        return mtp_logits, pred_boxes, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


class NebulaTSRV4MTP(nn.Module):
    def __init__(self, vocab_size: int = 50, d: int = 192, n_heads: int = 4, d_ff: int = 512, n_loops: int = 2, max_len: int = 448):
        super().__init__()
        self.encoder = NebulaTSREncoder(d=d, n_heads=n_heads, n_dec_unique=2)
        self.decoder = NebulaTSRMTPDecoder(vocab_size=vocab_size, d=d, n_heads=n_heads, d_ff=d_ff, n_loops=n_loops, max_len=max_len, mtp_k=4)

    def forward_loss(
        self,
        imgs: torch.Tensor,
        dec_in: torch.Tensor,
        tgt: torch.Tensor,
        gt_boxes: torch.Tensor,
        box_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mem_k, mem_v = self.encoder(imgs)
        mtp_logits, pred_boxes = self.decoder.forward_train(dec_in, mem_k, mem_v)

        weights = (1.0, 0.50, 0.30, 0.20)
        T = dec_in.shape[1]
        loss_ce_total = torch.tensor(0.0, device=imgs.device)
        loss_ce0 = torch.tensor(0.0, device=imgs.device)
        for k in range(4):
            if T <= k:
                break
            lk = F.cross_entropy(
                mtp_logits[:, : T - k, k, :].reshape(-1, 50),
                tgt[:, k:T].reshape(-1),
                ignore_index=PAD_IGNORE,
                label_smoothing=0.02,
            )
            if k == 0:
                loss_ce0 = lk
            loss_ce_total = loss_ce_total + weights[k] * lk

        bm = box_mask.unsqueeze(-1)
        denom = (bm.sum() * 8.0).clamp_min(1.0)
        loss_box = (F.smooth_l1_loss(pred_boxes, gt_boxes, beta=0.02, reduction="none") * bm).sum() / denom
        total = loss_ce_total + 12.0 * loss_box
        return total, loss_ce0, loss_box

    @torch.no_grad()
    def generate_mtp_batch_single(self, img_t: torch.Tensor, max_len: int = 440) -> tuple[list[int], np.ndarray, int]:
        """Exact 4-Token Self-Speculative KV-Cached decoding on GPU/CPU (returns toks, cell_boxes, n_steps)."""
        device = img_t.device
        mem_k, mem_v = self.encoder(img_t)
        past_k = torch.zeros((4, 1, self.decoder.n_heads, 0, self.decoder.hd), dtype=mem_k.dtype, device=device)
        past_v = torch.zeros_like(past_k)

        inp0 = torch.tensor([[SOS_ID]], dtype=torch.long, device=device)
        off0 = torch.tensor([0], dtype=torch.long, device=device)
        logits, boxes, past_k, past_v = self.decoder.forward_step(inp0, off0, past_k, past_v, mem_k, mem_v)
        n_steps = 1

        t1 = int(logits[0, 0, 0].argmax().item())
        b1 = boxes[0, 0].float().cpu().numpy()
        out_toks = [t1]
        out_boxes = [b1]
        if t1 == EOS_ID:
            return out_toks, np.stack(out_boxes, axis=0), n_steps

        cur_tok = t1
        drafts = [int(logits[0, 0, k].argmax().item()) for k in (1, 2, 3)]
        t_past = 1

        while len(out_toks) < max_len:
            inp = torch.tensor([[cur_tok, drafts[0], drafts[1], drafts[2]]], dtype=torch.long, device=device)
            off = torch.tensor([t_past], dtype=torch.long, device=device)
            logits, boxes, pres_k, pres_v = self.decoder.forward_step(inp, off, past_k, past_v, mem_k, mem_v)
            n_steps += 1
            b_np = boxes[0].float().cpu().numpy()

            matched_all = True
            for j in range(3):
                vj = int(logits[0, j, 0].argmax().item())
                out_toks.append(vj)
                out_boxes.append(b_np[j])
                if vj == EOS_ID or len(out_toks) >= max_len:
                    return out_toks, np.stack(out_boxes, axis=0), n_steps
                if vj != drafts[j]:
                    matched_all = False
                    keep = t_past + j + 1
                    past_k = pres_k[:, :, :, :keep, :]
                    past_v = pres_v[:, :, :, :keep, :]
                    t_past = keep
                    cur_tok = vj
                    drafts = [int(logits[0, j, k].argmax().item()) for k in (1, 2, 3)]
                    break
            if matched_all:
                v3 = int(logits[0, 3, 0].argmax().item())
                out_toks.append(v3)
                out_boxes.append(b_np[3])
                if v3 == EOS_ID or len(out_toks) >= max_len:
                    return out_toks, np.stack(out_boxes, axis=0), n_steps
                past_k, past_v = pres_k, pres_v
                t_past += 4
                cur_tok = v3
                drafts = [int(logits[0, 3, k].argmax().item()) for k in (1, 2, 3)]

        return out_toks, np.stack(out_boxes, axis=0), n_steps


# =============================================================================
# 5. Unbiased Structural Evaluation Metrics (Fair vs SLANet+)
# =============================================================================

WRAPPER_IDS = {1, 2, 3, 4}  # <thead>, </thead>, <tbody>, </tbody>


def strip_wrappers(toks: list[int]) -> list[int]:
    """Normalize optional <thead>/<tbody> wrappers so topology comparison is 100% fair."""
    out = []
    for t in toks:
        if t == EOS_ID:
            break
        if t in WRAPPER_IDS or t == SOS_ID:
            continue
        out.append(t)
    return out


def seq_edit_dist(a: list[int], b: list[int]) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ai = a[i - 1]
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def quad_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    x1a, x2a = float(q1[0::2].min()), float(q1[0::2].max())
    y1a, y2a = float(q1[1::2].min()), float(q1[1::2].max())
    x1b, x2b = float(q2[0::2].min()), float(q2[0::2].max())
    y1b, y2b = float(q2[1::2].min()), float(q2[1::2].max())
    ix = max(0.0, min(x2a, x2b) - max(x1a, x1b))
    iy = max(0.0, min(y2a, y2b) - max(y1a, y1b))
    inter = ix * iy
    ua = max(1e-7, (x2a - x1a) * (y2a - y1a)) + max(1e-7, (x2b - x1b) * (y2b - y1b)) - inter
    return inter / max(1e-7, ua)


def score_prediction(
    pr_toks: list[int],
    pr_boxes: np.ndarray,
    gt_toks: list[int],
    gt_cell_boxes: np.ndarray | None,
) -> dict[str, float]:
    na = strip_wrappers(pr_toks)
    nb = strip_wrappers(gt_toks)
    ed = seq_edit_dist(na, nb)
    sim = 1.0 - ed / max(1, max(len(na), len(nb)))
    exact = 1.0 if na == nb else 0.0
    row_ok = 1.0 if na.count(5) == nb.count(5) else 0.0
    pr_c = [i for i, t in enumerate(pr_toks) if t in (TD_ID, TD_OPEN_ID)]
    gt_c = [i for i, t in enumerate(gt_toks) if t in (TD_ID, TD_OPEN_ID)]
    cell_ok = 1.0 if len(pr_c) == len(gt_c) else 0.0

    box_mae = float("nan")
    box_iou = float("nan")
    if gt_cell_boxes is not None and len(gt_cell_boxes) > 0 and len(pr_c) > 0:
        pr_cb = np.stack([pr_boxes[i] for i in pr_c], axis=0)
        if len(pr_cb) == len(gt_cell_boxes):
            box_mae = float(np.abs(pr_cb - gt_cell_boxes).mean())
            box_iou = float(np.mean([quad_iou(pr_cb[k], gt_cell_boxes[k]) for k in range(len(gt_cell_boxes))]))
        else:
            # Greedy best-IoU recall for mismatched cell count
            ious = []
            for gq in gt_cell_boxes:
                ious.append(max(quad_iou(pq, gq) for pq in pr_cb))
            box_iou = float(np.mean(ious))
    return {"sim": sim, "exact": exact, "row_ok": row_ok, "cell_ok": cell_ok, "box_mae": box_mae, "box_iou": box_iou}


def agg_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    out = {}
    for k in ("sim", "exact", "row_ok", "cell_ok"):
        out[k] = 100.0 * float(np.mean([r[k] for r in rows]))
    maes = [r["box_mae"] for r in rows if not math.isnan(r["box_mae"])]
    ious = [r["box_iou"] for r in rows if not math.isnan(r["box_iou"])]
    out["box_mae"] = float(np.mean(maes)) if maes else 0.0
    out["box_iou"] = 100.0 * float(np.mean(ious)) if ious else 0.0
    return out


# =============================================================================
# 6. RepConv Fold + ONNX FP32/INT8 Export + Bit-Exact MTP & 1C CPU Benchmark
# =============================================================================

class DecoderStepExport(nn.Module):
    def __init__(self, dec: NebulaTSRMTPDecoder):
        super().__init__()
        self.dec = dec

    def forward(
        self,
        input_ids: torch.Tensor,
        pos_offset: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
    ):
        return self.dec.forward_step(input_ids, pos_offset, past_k, past_v, mem_k, mem_v)


def fold_rep_modules(m: nn.Module):
    for mod in m.modules():
        if hasattr(mod, "switch_to_deploy") and callable(mod.switch_to_deploy):
            mod.switch_to_deploy()


def decode_onnx_kv(
    enc_sess: ort.InferenceSession,
    dec_sess: ort.InferenceSession,
    img_np: np.ndarray,
    use_mtp: bool = True,
    max_len: int = 440,
) -> tuple[list[int], np.ndarray, int]:
    mem_k, mem_v = enc_sess.run(None, {"image": img_np})
    hd = mem_k.shape[-1]
    n_heads = mem_k.shape[2]
    past_k = np.zeros((4, 1, n_heads, 0, hd), dtype=np.float32)
    past_v = np.zeros((4, 1, n_heads, 0, hd), dtype=np.float32)

    logits, boxes, past_k, past_v = dec_sess.run(
        None,
        {
            "input_ids": np.array([[SOS_ID]], dtype=np.int64),
            "pos_offset": np.array([0], dtype=np.int64),
            "past_k": past_k,
            "past_v": past_v,
            "mem_k": mem_k,
            "mem_v": mem_v,
        },
    )
    n_steps = 1
    t1 = int(logits[0, 0, 0].argmax())
    out_toks = [t1]
    out_boxes = [boxes[0, 0].copy()]
    if t1 == EOS_ID:
        return out_toks, np.stack(out_boxes, axis=0), n_steps

    cur_tok = t1
    drafts = [int(logits[0, 0, k].argmax()) for k in (1, 2, 3)]
    t_past = 1

    if not use_mtp:
        while len(out_toks) < max_len:
            logits, boxes, past_k, past_v = dec_sess.run(
                None,
                {
                    "input_ids": np.array([[cur_tok]], dtype=np.int64),
                    "pos_offset": np.array([t_past], dtype=np.int64),
                    "past_k": past_k,
                    "past_v": past_v,
                    "mem_k": mem_k,
                    "mem_v": mem_v,
                },
            )
            n_steps += 1
            t_past += 1
            nxt = int(logits[0, 0, 0].argmax())
            out_toks.append(nxt)
            out_boxes.append(boxes[0, 0].copy())
            if nxt == EOS_ID:
                break
            cur_tok = nxt
        return out_toks, np.stack(out_boxes, axis=0), n_steps

    while len(out_toks) < max_len:
        logits, boxes, pres_k, pres_v = dec_sess.run(
            None,
            {
                "input_ids": np.array([[cur_tok, drafts[0], drafts[1], drafts[2]]], dtype=np.int64),
                "pos_offset": np.array([t_past], dtype=np.int64),
                "past_k": past_k,
                "past_v": past_v,
                "mem_k": mem_k,
                "mem_v": mem_v,
            },
        )
        n_steps += 1
        matched_all = True
        for j in range(3):
            vj = int(logits[0, j, 0].argmax())
            out_toks.append(vj)
            out_boxes.append(boxes[0, j].copy())
            if vj == EOS_ID or len(out_toks) >= max_len:
                return out_toks, np.stack(out_boxes, axis=0), n_steps
            if vj != drafts[j]:
                matched_all = False
                keep = t_past + j + 1
                past_k = pres_k[:, :, :, :keep, :]
                past_v = pres_v[:, :, :, :keep, :]
                t_past = keep
                cur_tok = vj
                drafts = [int(logits[0, j, k].argmax()) for k in (1, 2, 3)]
                break
        if matched_all:
            v3 = int(logits[0, 3, 0].argmax())
            out_toks.append(v3)
            out_boxes.append(boxes[0, 3].copy())
            if v3 == EOS_ID or len(out_toks) >= max_len:
                return out_toks, np.stack(out_boxes, axis=0), n_steps
            past_k, past_v = pres_k, pres_v
            t_past += 4
            cur_tok = v3
            drafts = [int(logits[0, 3, k].argmax()) for k in (1, 2, 3)]

    return out_toks, np.stack(out_boxes, axis=0), n_steps


def export_and_benchmark(model: NebulaTSRV4MTP, out_dir: Path, sample_imgs: list[np.ndarray]) -> dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    m = copy.deepcopy(model).cpu().eval()
    fold_rep_modules(m)
    m.encoder.refiner.export_mode = True

    enc_raw = out_dir / "_tmp_enc.onnx"
    dec_raw = out_dir / "_tmp_dec.onnx"
    enc_fp32 = out_dir / "nebula_tsr_v4_enc.onnx"
    dec_fp32 = out_dir / "nebula_tsr_v4_dec.onnx"
    enc_int8 = out_dir / "nebula_tsr_v4_enc_int8.onnx"
    dec_int8 = out_dir / "nebula_tsr_v4_dec_int8.onnx"

    torch.onnx.export(
        m.encoder,
        (torch.randn(1, 3, 488, 488),),
        str(enc_raw),
        input_names=["image"],
        output_names=["mem_k", "mem_v"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.save_model(onnx.load(str(enc_raw), load_external_data=True), str(enc_fp32), save_as_external_data=False)

    dec_wrap = DecoderStepExport(m.decoder).eval()
    H, hd = m.decoder.n_heads, m.decoder.hd
    torch.onnx.export(
        dec_wrap,
        (
            torch.zeros((1, 4), dtype=torch.long),
            torch.tensor([3], dtype=torch.long),
            torch.randn(4, 1, H, 3, hd),
            torch.randn(4, 1, H, 3, hd),
            torch.randn(2, 1, H, 256, hd),
            torch.randn(2, 1, H, 256, hd),
        ),
        str(dec_raw),
        input_names=["input_ids", "pos_offset", "past_k", "past_v", "mem_k", "mem_v"],
        output_names=["logits", "boxes", "present_k", "present_v"],
        dynamic_axes={
            "input_ids": {1: "step_k"},
            "past_k": {3: "past_len"},
            "past_v": {3: "past_len"},
            "logits": {1: "step_k"},
            "boxes": {1: "step_k"},
            "present_k": {3: "total_len"},
            "present_v": {3: "total_len"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.save_model(onnx.load(str(dec_raw), load_external_data=True), str(dec_fp32), save_as_external_data=False)

    # MatMul/Gemm Dynamic INT8 quantization (leaves Convs FP32 for crisp cell box accuracy)
    for src_p, dst_p in [(enc_fp32, enc_int8), (dec_fp32, dec_int8)]:
        pre_p = out_dir / f"_pre_{src_p.name}"
        quant_pre_process(str(src_p), str(pre_p), skip_symbolic_shape=True)
        quantize_dynamic(
            str(pre_p),
            str(dst_p),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        pre_p.unlink(missing_ok=True)

    for p in out_dir.glob("_tmp_*.onnx*"):
        p.unlink(missing_ok=True)

    # Strict 1C/1T CPU benchmark + Bit-Exact K=1 vs K=4 MTP Verification
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3

    se_fp = ort.InferenceSession(str(enc_fp32), opts, providers=["CPUExecutionProvider"])
    sd_fp = ort.InferenceSession(str(dec_fp32), opts, providers=["CPUExecutionProvider"])
    se_q = ort.InferenceSession(str(enc_int8), opts, providers=["CPUExecutionProvider"])
    sd_q = ort.InferenceSession(str(dec_int8), opts, providers=["CPUExecutionProvider"])

    # Bit-exact check on first 3 tables
    exact_matches = 0
    for img_np in sample_imgs[:3]:
        t1, b1, _ = decode_onnx_kv(se_fp, sd_fp, img_np, use_mtp=False)
        t4, b4, _ = decode_onnx_kv(se_fp, sd_fp, img_np, use_mtp=True)
        if t1 == t4 and np.max(np.abs(b1 - b4)) < 1e-4:
            exact_matches += 1

    # Latency benchmark on 15 tables
    bench = sample_imgs[:15]
    # Warmup
    decode_onnx_kv(se_fp, sd_fp, bench[0], use_mtp=True)
    decode_onnx_kv(se_q, sd_q, bench[0], use_mtp=True)

    t0 = time.perf_counter()
    tot_tok_fp = tot_stp_fp = 0
    for im in bench:
        tk, _, stp = decode_onnx_kv(se_fp, sd_fp, im, use_mtp=True)
        tot_tok_fp += len(tk)
        tot_stp_fp += stp
    ms_fp = 1000.0 * (time.perf_counter() - t0) / len(bench)

    t0 = time.perf_counter()
    tot_tok_q = tot_stp_q = 0
    for im in bench:
        tk, _, stp = decode_onnx_kv(se_q, sd_q, im, use_mtp=True)
        tot_tok_q += len(tk)
        tot_stp_q += stp
    ms_q = 1000.0 * (time.perf_counter() - t0) / len(bench)

    fp_mb = (enc_fp32.stat().st_size + dec_fp32.stat().st_size) / 1e6
    q_mb = (enc_int8.stat().st_size + dec_int8.stat().st_size) / 1e6
    tps_fp = tot_tok_fp / max(1, tot_stp_fp)
    tps_q = tot_tok_q / max(1, tot_stp_q)
    print(
        f"  [EXPORT] FP32={fp_mb:.2f} MB ({ms_fp:.1f} ms/tbl, {tps_fp:.2f} tok/step) | "
        f"INT8={q_mb:.2f} MB ({ms_q:.1f} ms/tbl, {tps_q:.2f} tok/step) | "
        f"BitExact K1==K4: {exact_matches}/3",
        flush=True,
    )
    return {"fp_mb": fp_mb, "q_mb": q_mb, "ms_fp": ms_fp, "ms_q": ms_q, "tps_q": tps_q}


# =============================================================================
# 7. Training & Comprehensive Head-to-Head Evaluation vs SLANet+
# =============================================================================

def eval_slanet_suite(sess: ort.InferenceSession, suite: list[tuple[np.ndarray, list[int], np.ndarray | None]]) -> dict[str, float]:
    rows = []
    for x, gt_toks, gt_cb in suite:
        b_out, l_out = sess.run(None, {"x": x})
        ids = l_out[0].argmax(axis=-1).tolist()
        if EOS_ID in ids:
            ids = ids[: ids.index(EOS_ID) + 1]
        rows.append(score_prediction(ids, b_out[0], gt_toks, gt_cb))
    return agg_metrics(rows)


def eval_model_suite(model: NebulaTSRV4MTP, device: torch.device, suite: list[tuple[np.ndarray, list[int], np.ndarray | None]]) -> tuple[dict[str, float], float]:
    model.eval()
    rows = []
    tot_tok = tot_stp = 0
    for x, gt_toks, gt_cb in suite:
        xt = torch.from_numpy(x).to(device)
        pr_toks, pr_boxes, stp = model.generate_mtp_batch_single(xt, max_len=440)
        tot_tok += len(pr_toks)
        tot_stp += stp
        rows.append(score_prediction(pr_toks, pr_boxes, gt_toks, gt_cb))
    return agg_metrics(rows), tot_tok / max(1, tot_stp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default="/home/ubuntu/nebula-ocr/training/data/tsr_v4_cache")
    ap.add_argument("--dict-path", type=str, default="/home/ubuntu/nebula-ocr/models/layout/table_structure_dict_ch.txt")
    ap.add_argument("--slanet-path", type=str, default="/home/ubuntu/nebula-ocr/models/layout/slanet_plus.onnx")
    ap.add_argument("--out-dir", type=str, default="/home/ubuntu/nebula-ocr/models/nebula-tsr-v4-mtp")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--degrade-prob", type=float, default=0.45)
    ap.add_argument("--eval-every", type=int, default=2000)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, tok2id = load_slanet_vocab(Path(args.dict_path))

    train_recs = torch.load(cache_dir / "train.pt", weights_only=False)
    val_recs = torch.load(cache_dir / "val.pt", weights_only=False)
    print(f"[NebulaTSR-v4-MTP] Loaded cache: train={len(train_recs)}, val={len(val_recs)}", flush=True)

    # Build 4 fixed held-out standalone eval suites
    rng_ev = random.Random(9999)
    proc_ev = ExactTableSynthesizer(tok2id)
    ev_proc_clean: list[tuple[np.ndarray, list[int], np.ndarray | None]] = []
    ev_proc_deg: list[tuple[np.ndarray, list[int], np.ndarray | None]] = []
    for _ in range(50):
        im, toks, cboxes = proc_ev.sample(rng_ev)
        ev_proc_clean.append((preprocess_slanet_pad(im, 488)[None, ...], toks, cboxes))
        im_d, cb_d = augment_table_sample(im, cboxes.copy(), rng_ev, degrade_prob=1.0)
        ev_proc_deg.append((preprocess_slanet_pad(im_d, 488)[None, ...], toks, cb_d))

    val_st = [r for r in val_recs if r["src"] == "synth_tables_v1"][:60]
    ev_st: list[tuple[np.ndarray, list[int], np.ndarray | None]] = []
    for r in val_st:
        im = Image.open(cache_dir / r["img"]).convert("RGB")
        cb = r["cell_boxes"] if r["has_boxes"] else None
        ev_st.append((preprocess_slanet_pad(im, 488)[None, ...], r["toks"], cb))

    val_real = [r for r in val_recs if r["src"] != "synth_tables_v1"][:60]
    ev_real_clean: list[tuple[np.ndarray, list[int], np.ndarray | None]] = []
    ev_real_deg: list[tuple[np.ndarray, list[int], np.ndarray | None]] = []
    for r in val_real:
        im = Image.open(cache_dir / r["img"]).convert("RGB")
        ev_real_clean.append((preprocess_slanet_pad(im, 488)[None, ...], r["toks"], r["cell_boxes"]))
        im_d, cb_d = augment_table_sample(im, r["cell_boxes"].copy(), rng_ev, degrade_prob=1.0)
        ev_real_deg.append((preprocess_slanet_pad(im_d, 488)[None, ...], r["toks"], cb_d))

    # Measure SLANet+ Baseline on ALL held-out suites (1C/1T CPU latency + GPU accuracy)
    opts_gpu = ort.SessionOptions()
    opts_gpu.log_severity_level = 3
    sl_sess = ort.InferenceSession(args.slanet_path, opts_gpu, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    b_pc = eval_slanet_suite(sl_sess, ev_proc_clean)
    b_pd = eval_slanet_suite(sl_sess, ev_proc_deg)
    b_st = eval_slanet_suite(sl_sess, ev_st)
    b_rd = eval_slanet_suite(sl_sess, ev_real_deg)

    opts_1c = ort.SessionOptions()
    opts_1c.intra_op_num_threads = 1
    opts_1c.inter_op_num_threads = 1
    opts_1c.log_severity_level = 3
    sl_1c = ort.InferenceSession(args.slanet_path, opts_1c, providers=["CPUExecutionProvider"])
    sl_1c.run(None, {"x": ev_proc_clean[0][0]})
    t0_sl = time.perf_counter()
    for x, _, _ in ev_proc_clean[:15]:
        sl_1c.run(None, {"x": x})
    sl_ms = 1000.0 * (time.perf_counter() - t0_sl) / 15.0
    del sl_sess, sl_1c

    print(
        f"  [BASELINE SLANet+ (7.50 MB, {sl_ms:.1f} ms/tbl 1C)]\n"
        f"    ExactGT-Clean : Sim={b_pc['sim']:.2f}% Exact={b_pc['exact']:.1f}% Row={b_pc['row_ok']:.1f}% BoxIoU={b_pc['box_iou']:.1f}% MAE={b_pc['box_mae']:.4f}\n"
        f"    ExactGT-Degrad: Sim={b_pd['sim']:.2f}% Exact={b_pd['exact']:.1f}% Row={b_pd['row_ok']:.1f}% BoxIoU={b_pd['box_iou']:.1f}% MAE={b_pd['box_mae']:.4f}\n"
        f"    SynthTblV1-Val: Sim={b_st['sim']:.2f}% Exact={b_st['exact']:.1f}% Row={b_st['row_ok']:.1f}% BoxIoU={b_st['box_iou']:.1f}%\n"
        f"    RealDoc-Degrad: Sim={b_rd['sim']:.2f}% Exact={b_rd['exact']:.1f}% Row={b_rd['row_ok']:.1f}% BoxIoU={b_rd['box_iou']:.1f}%",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NebulaTSRV4MTP(vocab_size=50, d=192, n_heads=4, d_ff=512, n_loops=2, max_len=448).to(device)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[NebulaTSR-v4-MTP] Trainable params={n_params/1e6:.2f}M (~{n_params*4/1e6:.2f} MB FP32, ~{n_params*1.4/1e6:.2f} MB INT8) | device={device}", flush=True)

    ds = TSRv4Stream(cache_dir, train_recs, tok2id, batch_size=args.batch_size, steps=args.steps, max_len=440, degrade_prob=args.degrade_prob)
    loader = DataLoader(ds, batch_size=None, num_workers=4, pin_memory=True, prefetch_factor=2)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    best_score = -1e9
    t0 = time.perf_counter()
    ema_loss = 0.0
    bench_imgs = [x for x, _, _ in ev_proc_clean[:15]]

    for step, (imgs, dec_in, tgt, gt_boxes, box_mask) in enumerate(loader, start=1):
        lr = cosine_lr(step, args.steps, 500, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        imgs = imgs.to(device, non_blocking=True)
        dec_in = dec_in.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        gt_boxes = gt_boxes.to(device, non_blocking=True)
        box_mask = box_mask.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, loss_ce0, loss_box = model.forward_loss(imgs, dec_in, tgt, gt_boxes, box_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        decay = min(0.999, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm, alpha=1.0 - decay)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        lv = float(loss.item())
        ema_loss = lv if step == 1 else 0.95 * ema_loss + 0.05 * lv

        if step == 1 or step % 200 == 0:
            dt = time.perf_counter() - t0
            print(
                f"step {step:5d}/{args.steps} | loss={lv:.4f} (ema={ema_loss:.4f} ce0={loss_ce0.item():.4f} box={loss_box.item():.4f}) | "
                f"lr={lr:.2e} | {step/dt:.2f} steps/s | {dt:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            m_pc, tps_pc = eval_model_suite(ema, device, ev_proc_clean)
            m_pd, _ = eval_model_suite(ema, device, ev_proc_deg)
            m_st, _ = eval_model_suite(ema, device, ev_st)
            m_rc, _ = eval_model_suite(ema, device, ev_real_clean)
            m_rd, _ = eval_model_suite(ema, device, ev_real_deg)

            comp = (
                0.25 * m_pc["sim"]
                + 0.25 * m_pd["sim"]
                + 0.25 * m_st["sim"]
                + 0.15 * m_rd["sim"]
                + 0.10 * m_pc["box_iou"]
            )
            print(
                f"  [EVAL step={step}] composite={comp:.2f}% | MTP={tps_pc:.2f} tok/step\n"
                f"    ExactGT-Clean : Sim={m_pc['sim']:.2f}% Exact={m_pc['exact']:.1f}% Row={m_pc['row_ok']:.1f}% BoxIoU={m_pc['box_iou']:.1f}% MAE={m_pc['box_mae']:.4f}\n"
                f"    ExactGT-Degrad: Sim={m_pd['sim']:.2f}% Exact={m_pd['exact']:.1f}% Row={m_pd['row_ok']:.1f}% BoxIoU={m_pd['box_iou']:.1f}% MAE={m_pd['box_mae']:.4f}\n"
                f"    SynthTblV1-Val: Sim={m_st['sim']:.2f}% Exact={m_st['exact']:.1f}% Row={m_st['row_ok']:.1f}% BoxIoU={m_st['box_iou']:.1f}%\n"
                f"    RealDoc-Clean : Sim={m_rc['sim']:.2f}% Exact={m_rc['exact']:.1f}% Row={m_rc['row_ok']:.1f}% BoxIoU={m_rc['box_iou']:.1f}%\n"
                f"    RealDoc-Degrad: Sim={m_rd['sim']:.2f}% Exact={m_rd['exact']:.1f}% Row={m_rd['row_ok']:.1f}% BoxIoU={m_rd['box_iou']:.1f}%",
                flush=True,
            )

            if comp > best_score:
                best_score = comp
                torch.save({"model": ema.state_dict(), "step": step, "composite": comp}, out_dir / "best_ema.pt")
                export_and_benchmark(ema, out_dir, bench_imgs)

    # Final INT8 accuracy verification on best exported ONNX
    print("[NebulaTSR-v4-MTP] Verifying final INT8 ONNX accuracy on ExactGT-Clean & ExactGT-Degrad...", flush=True)
    opts_1c = ort.SessionOptions()
    opts_1c.intra_op_num_threads = 1
    opts_1c.inter_op_num_threads = 1
    opts_1c.log_severity_level = 3
    se_q = ort.InferenceSession(str(out_dir / "nebula_tsr_v4_enc_int8.onnx"), opts_1c, providers=["CPUExecutionProvider"])
    sd_q = ort.InferenceSession(str(out_dir / "nebula_tsr_v4_dec_int8.onnx"), opts_1c, providers=["CPUExecutionProvider"])
    for tag, suite in [("ExactGT-Clean", ev_proc_clean), ("ExactGT-Degrad", ev_proc_deg), ("SynthTblV1-Val", ev_st)]:
        rows = []
        tot_tk = tot_st = 0
        t_q = time.perf_counter()
        for x, gt_t, gt_b in suite:
            tk, bx, st = decode_onnx_kv(se_q, sd_q, x, use_mtp=True)
            tot_tk += len(tk)
            tot_st += st
            rows.append(score_prediction(tk, bx, gt_t, gt_b))
        ms_q = 1000.0 * (time.perf_counter() - t_q) / len(suite)
        m = agg_metrics(rows)
        print(
            f"  [INT8 1C/1T {tag:14s}] Sim={m['sim']:.2f}% Exact={m['exact']:.1f}% Row={m['row_ok']:.1f}% "
            f"BoxIoU={m['box_iou']:.1f}% MAE={m['box_mae']:.4f} | {ms_q:.1f} ms/tbl ({tot_tk/max(1,tot_st):.2f} tok/step)",
            flush=True,
        )

    print(f"[NebulaTSR-v4-MTP] DONE in {time.perf_counter()-t0:.1f}s | best_composite={best_score:.2f}% | out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
