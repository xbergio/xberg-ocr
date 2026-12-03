#!/usr/bin/env python3
"""NebulaStruct-1C (`exp29` — Phase-5 Unified Model 3 of 3: Tables+Quads + Archival Math + Charts 4-Token MTP).

Unifies THREE separate 2D structured models into ONE `~5 MB` INT8 Looped-KV 4-Token MTP engine:
  - `NebulaTSR-v4-MTP`  (Tables HTML + 8-coord Cell Quads, `<TASK_TABLE>`)
  - `NebulaMath-v2.3`   (Printed + 1900s Archival LaTeX, `<TASK_MATH>`)
  - `NebulaChart-v2.4`  (Charts -> Markdown Tables, `<TASK_CHART>`)

Architecture (`488x488` aspect-preserved RGB -> `16x16=256` tokens, `d=256, 4 heads, d_ff=512`):
  - Shared `RepConv+RepDWSep+SE` + `L=2` Full-KV Looped 2D Encoder precomputing cross-attn `mem_k, mem_v` ONCE.
  - Shared `2x2` Full-KV Looped Decoder with 4-Token MTP (`mtp_heads[0..3]`) + Joint 8-Coord Cell Quad Head.
  - Unified Vocabulary (`V = 824`, saved to `nebula_struct_vocab.json`):
      * `0 = <pad>`, `1 = <eos>`, `2 = <TASK_TABLE>`, `3 = <TASK_MATH>`, `4 = <TASK_CHART>`
      * `5..54`  (`TSR_OFFSET=5`): Exact `50` SLANet+ Table HTML tokens
      * `55..822` (`CM_OFFSET=55`): Exact `768` ChartMathTokenizer BPE/LaTeX/Markdown tokens
  - Single incremental KV-cached ONNX step graph supporting BOTH `K=1` and `K=4` exact self-speculative verify
    (`BitExact K1==K4` verified across ALL 3 tasks on Strict 1C/1T CPU!).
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset

from prepare_nebula_tsr_v4_data import MEAN as IMAGENET_MEAN, STD as IMAGENET_STD, preprocess_slanet_pad
from train_nebula_chartmath import ChartMathCorpus, ChartMathTokenizer, edit_distance
from train_nebula_math_v2_3_archival import ArchivalCalculusSynth, clean_katex_latex, degrade_archival_heavy
from train_nebula_sota import cosine_lr
from train_nebula_tsr_looped import load_slanet_vocab
from train_nebula_tsr_v4_mtp import (
    DecoderStepExport,
    ExactTableSynthesizer,
    NebulaTSREncoder,
    NebulaTSRMTPDecoder,
    TD_ID as TSR_TD_ID,
    TD_OPEN_ID as TSR_TD_OPEN_ID,
    agg_metrics,
    augment_table_sample,
    fold_rep_modules,
    score_prediction,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

PAD_ID = 0
EOS_ID = 1
TASK_TABLE_ID = 2
TASK_MATH_ID = 3
TASK_CHART_ID = 4
TSR_OFFSET = 5
CM_OFFSET = 55
PAD_IGNORE = -100


# =============================================================================
# 1. ChartX Real Loader + Clean High-DPI Procedural Labeled Chart Synthesizer
# =============================================================================

def preprocess_math_band(img: Image.Image, target: int = 488, max_v_stretch: float = 2.6) -> np.ndarray:
    """High-clarity math band preprocessor for 488x488 encoder.

    Tight-crops blank white paper margins, scales wide equation strips with controlled vertical
    boost (up to 2.6x, giving fractions/subscripts 6-9 crisp visual rows instead of 1.5!), and
    centers on a clean white canvas before ImageNet normalization.
    """
    rgb = img.convert("RGB")
    arr0 = np.asarray(rgb, dtype=np.uint8)
    # Tight-crop near-white margins while preserving a safe 6px border
    dark = arr0.min(axis=2) < 238
    ys, xs = np.where(dark)
    if len(ys) > 8:
        y0 = max(0, int(ys.min()) - 6)
        y1 = min(arr0.shape[0], int(ys.max()) + 7)
        x0 = max(0, int(xs.min()) - 6)
        x1 = min(arr0.shape[1], int(xs.max()) + 7)
        rgb = rgb.crop((x0, y0, x1, y1))

    w, h = rgb.size
    if w >= h:
        nw = target - 16
        base_h = h * (nw / max(1.0, float(w)))
        # Boost vertical height up to max_v_stretch so fractions & indices get ~6-9 visual rows
        nh = int(round(min(target - 24, max(base_h, min(base_h * max_v_stretch, target * 0.56)))))
    else:
        nh = target - 16
        nw = int(round(min(target - 16, w * (nh / max(1.0, float(h))))))
    nw = max(16, min(target, nw))
    nh = max(24, min(target, nh))

    r = rgb.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (target, target), (255, 255, 255))
    ox = (target - nw) // 2
    oy = (target - nh) // 2
    canvas.paste(r, (ox, oy))
    arr = (np.asarray(canvas, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)


def warmstart_struct(model: NebulaStruct1C, ckpt_path: Path) -> None:
    """Zero-forgetting warm-start from a previous NebulaStruct-1C checkpoint (exact d=256 shape match)."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd_old = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    cur = model.state_dict()
    copied = 0
    for k, v in sd_old.items():
        if k in cur and cur[k].shape == v.shape:
            cur[k].copy_(v)
            copied += 1
    model.load_state_dict(cur)
    print(f"[nebula-struct-1c] Warm-started {copied}/{len(cur)} exact tensors from {ckpt_path}", flush=True)


def chartx_csv_to_md(raw_csv: str, max_rows: int = 8, max_cols: int = 5) -> str:
    """Converts ChartX tab/newline CSV into compact clean Markdown table."""
    s = str(raw_csv).replace("\\t", "\t").replace("\\n", "\n").strip()
    rows = []
    for line in s.splitlines():
        cols = [c.strip() for c in line.split("\t") if c.strip() != ""]
        if len(cols) >= 2:
            rows.append(cols[:max_cols])
        if len(rows) >= max_rows:
            break
    if len(rows) < 2:
        return ""
    ncol = len(rows[0])
    hdr = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * ncol) + " |"
    body = ["| " + " | ".join((r + [""] * ncol)[:ncol]) + " |" for r in rows[1:]]
    md = "\n".join([hdr, sep] + body)
    return md if len(md) <= 240 else ""


CLEAN_CHARTX_TYPES = {"bar_chart", "bar_chart_num", "line_chart", "line_chart_num", "pie_chart", "area_chart"}


def load_chartx_split(json_path: Path, png_root: Path, max_n: int = 3600) -> list[tuple[Path, str]]:
    if not json_path.exists():
        return []
    recs = json.loads(json_path.read_text(encoding="utf-8"))
    out: list[tuple[Path, str]] = []
    for r in recs:
        ctype = str(r.get("chart_type", "")).lower().strip()
        if ctype and ctype not in CLEAN_CHARTX_TYPES:
            continue
        rel = str(r.get("img", "")).lstrip("./")
        p = png_root / rel
        if not p.exists():
            continue
        md = chartx_csv_to_md(r.get("csv", ""))
        if md:
            out.append((p, md))
        if len(out) >= max_n:
            break
    return out


class LabeledChartSynth:
    """Generates crisp high-DPI labeled bar/grouped-bar/hbar/line charts with exact Markdown GT."""

    CATS = [
        ["Q1", "Q2", "Q3", "Q4"],
        ["2021", "2022", "2023", "2024", "2025"],
        ["North", "South", "East", "West"],
        ["Jan", "Feb", "Mar", "Apr", "May"],
        ["Prod A", "Prod B", "Prod C", "Prod D"],
        ["US", "EU", "APAC", "LATAM"],
    ]
    SERIES = [
        ("Region", ["Rev", "Cost"]),
        ("Year", ["Sales", "Profit"]),
        ("Quarter", ["Actual", "Target"]),
        ("Segment", ["2024", "2025"]),
        ("Metric", ["Score"]),
    ]
    COLORS = ["#2b5c8f", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#4e79a7"]

    def sample(self, rng: random.Random) -> tuple[Image.Image, str]:
        cats = list(rng.choice(self.CATS))
        n_cat = rng.randint(3, min(5, len(cats)))
        cats = cats[:n_cat]
        key_name, ser_pool = rng.choice(self.SERIES)
        n_ser = 1 if (len(ser_pool) == 1 or rng.random() < 0.45) else 2
        sers = ser_pool[:n_ser]

        vals = [[rng.randint(10, 98) for _ in range(n_cat)] for _ in range(n_ser)]
        kind = rng.choice(["bar", "hbar", "line"])

        fig, ax = plt.subplots(figsize=(4.8, 3.6), dpi=110)
        x = np.arange(n_cat)
        if kind == "bar":
            w = 0.72 / n_ser
            for si in range(n_ser):
                off = (si - (n_ser - 1) / 2.0) * w
                bars = ax.bar(x + off, vals[si], width=w * 0.92, label=sers[si], color=self.COLORS[(si + rng.randint(0, 3)) % len(self.COLORS)])
                for b, v in zip(bars, vals[si]):
                    ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=9)
            ax.set_ylim(0, max(max(v) for v in vals) * 1.22)
        elif kind == "hbar":
            h = 0.70 / n_ser
            for si in range(n_ser):
                off = (si - (n_ser - 1) / 2.0) * h
                bars = ax.barh(x + off, vals[si], height=h * 0.90, label=sers[si], color=self.COLORS[(si + rng.randint(0, 3)) % len(self.COLORS)])
                for b, v in zip(bars, vals[si]):
                    ax.text(v + 1.5, b.get_y() + b.get_height() / 2.0, str(v), va="center", ha="left", fontsize=9, fontweight="bold")
            ax.set_yticks(x)
            ax.set_yticklabels(cats, fontsize=9)
            ax.set_xlim(0, max(max(v) for v in vals) * 1.22)
        else:
            for si in range(n_ser):
                c = self.COLORS[(si + rng.randint(0, 3)) % len(self.COLORS)]
                ax.plot(x, vals[si], marker="o", linewidth=2.2, label=sers[si], color=c)
                for xi, v in zip(x, vals[si]):
                    ax.text(xi, v + 2.2, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=9)
            ax.set_ylim(0, max(max(v) for v in vals) * 1.24)

        if n_ser > 1:
            ax.legend(fontsize=8, frameon=True)
        ax.grid(axis="x" if kind == "hbar" else "y", alpha=0.3, linestyle="--")
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110)
        plt.close(fig)
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

        # Exact Markdown table GT
        hdr = "| " + " | ".join([key_name] + sers) + " |"
        sep = "| " + " | ".join(["---"] * (1 + n_ser)) + " |"
        rows = ["| " + " | ".join([cats[ci]] + [str(vals[si][ci]) for si in range(n_ser)]) + " |" for ci in range(n_cat)]
        return im, "\n".join([hdr, sep] + rows)


# =============================================================================
# 2. Unified NebulaStruct-1C Model (d=256, 488x488 -> 16x16, 4-Token MTP + Quads)
# =============================================================================

class NebulaStruct1C(nn.Module):
    def __init__(self, vocab_size: int = 824, d: int = 256, n_heads: int = 4, d_ff: int = 512, n_loops: int = 2, max_len: int = 448):
        super().__init__()
        self.vocab_size = vocab_size
        self.encoder = NebulaTSREncoder(d=d, n_heads=n_heads, n_dec_unique=2)
        self.decoder = NebulaTSRMTPDecoder(
            vocab_size=vocab_size, d=d, n_heads=n_heads, d_ff=d_ff, n_loops=n_loops, max_len=max_len, mtp_k=4
        )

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
                mtp_logits[:, : T - k, k, :].reshape(-1, self.vocab_size),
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
        total = loss_ce_total + (12.0 * loss_box if bm.sum() > 0 else 0.0 * loss_box)
        return total, loss_ce0, loss_box

    @torch.no_grad()
    def generate_mtp(self, img_t: torch.Tensor, task_id: int, max_len: int = 384) -> tuple[list[int], np.ndarray, int]:
        """Exact 4-Token Self-Speculative KV-Cached decoding conditioned on task_id."""
        device = img_t.device
        mem_k, mem_v = self.encoder(img_t)
        past_k = torch.zeros((4, 1, self.decoder.n_heads, 0, self.decoder.hd), dtype=mem_k.dtype, device=device)
        past_v = torch.zeros_like(past_k)

        inp0 = torch.tensor([[task_id]], dtype=torch.long, device=device)
        off0 = torch.tensor([0], dtype=torch.long, device=device)
        logits, boxes, past_k, past_v = self.decoder.forward_step(inp0, off0, past_k, past_v, mem_k, mem_v)
        n_steps = 1

        tok0 = int(logits[0, 0, 0].argmax().item())
        out_toks = [tok0]
        out_boxes = [boxes[0, 0].float().cpu().numpy()]
        if tok0 == EOS_ID:
            return out_toks, np.stack(out_boxes, axis=0), n_steps

        drafts = [int(logits[0, 0, k].argmax().item()) for k in (1, 2, 3)]
        cur_tok = tok0
        t_past = 1

        while len(out_toks) < max_len:
            inp = torch.tensor([[cur_tok, drafts[0], drafts[1], drafts[2]]], dtype=torch.long, device=device)
            off = torch.tensor([t_past], dtype=torch.long, device=device)
            logits, boxes, pres_k, pres_v = self.decoder.forward_step(inp, off, past_k, past_v, mem_k, mem_v)
            n_steps += 1

            matched_all = True
            for j in range(3):
                vj = int(logits[0, j, 0].argmax().item())
                out_toks.append(vj)
                out_boxes.append(boxes[0, j].float().cpu().numpy())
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
                out_boxes.append(boxes[0, 3].float().cpu().numpy())
                if v3 == EOS_ID or len(out_toks) >= max_len:
                    return out_toks, np.stack(out_boxes, axis=0), n_steps
                past_k, past_v = pres_k, pres_v
                t_past += 4
                cur_tok = v3
                drafts = [int(logits[0, 3, k].argmax().item()) for k in (1, 2, 3)]

        return out_toks, np.stack(out_boxes, axis=0), n_steps


# =============================================================================
# 3. Unified 3-Task Training Stream (45% Tables, 35% Archival Math, 20% Charts)
# =============================================================================

class UnifiedStructStream(IterableDataset):
    def __init__(
        self,
        tsr_cache_dir: Path,
        tsr_train: list[dict],
        tsr_tok2id: dict[str, int],
        math_train: list[tuple[bytes, str]],
        chartx_train: list[tuple[Path, str]],
        cm_tok: ChartMathTokenizer,
        batch_size: int,
        steps: int,
        max_len: int = 384,
        seed: int = 9291,
    ):
        super().__init__()
        self.tsr_cache_dir = tsr_cache_dir
        self.tsr_train = tsr_train
        self.tsr_synth_recs = [r for r in tsr_train if r["src"] == "synth_tables_v1"]
        self.tsr_real_recs = [r for r in tsr_train if r["src"] != "synth_tables_v1"]
        self.tsr_tok2id = tsr_tok2id
        self.math_train = math_train
        self.chartx_train = chartx_train
        self.cm_tok = cm_tok
        self.batch_size = batch_size
        self.steps = steps
        self.max_len = max_len
        self.seed = seed

    def _encode_table(self, rng: random.Random, proc_tbl: ExactTableSynthesizer):
        u = rng.random()
        if u < 0.45 and self.tsr_synth_recs:
            r = self.tsr_synth_recs[rng.randrange(len(self.tsr_synth_recs))]
            im = Image.open(self.tsr_cache_dir / r["img"]).convert("RGB")
            toks_old = list(r["toks"])
            cboxes = r["cell_boxes"].copy() if r["has_boxes"] else None
        elif u < 0.72 and self.tsr_real_recs:
            r = self.tsr_real_recs[rng.randrange(len(self.tsr_real_recs))]
            im = Image.open(self.tsr_cache_dir / r["img"]).convert("RGB")
            toks_old = list(r["toks"])
            cboxes = r["cell_boxes"].copy() if r["has_boxes"] else None
        else:
            im, toks_old, cboxes = proc_tbl.sample(rng)

        if cboxes is not None:
            im, cboxes = augment_table_sample(im, cboxes, rng, degrade_prob=0.45)
        elif rng.random() < 0.45:
            im, _ = augment_table_sample(im, np.zeros((0, 8), dtype=np.float32), rng, degrade_prob=1.0)

        x = preprocess_slanet_pad(im, 488)
        # Strip old <sos>=0 and <eos>=49, remap to [TSR_OFFSET + tid], append unified EOS_ID
        body = [TSR_OFFSET + t for t in toks_old if t not in (0, 49)][: self.max_len - 2]
        dec_in = [TASK_TABLE_ID] + body
        tgt = body + [EOS_ID]

        T = len(dec_in)
        boxes = np.zeros((T, 8), dtype=np.float32)
        bmask = np.zeros((T,), dtype=np.float32)
        if cboxes is not None and len(cboxes) > 0:
            ci = 0
            for pos, tid in enumerate(tgt):
                if tid in (TSR_OFFSET + TSR_TD_ID, TSR_OFFSET + TSR_TD_OPEN_ID) and ci < len(cboxes):
                    boxes[pos] = cboxes[ci]
                    bmask[pos] = 1.0
                    ci += 1
        return x, dec_in, tgt, boxes, bmask

    def _encode_math(self, rng: random.Random, arch_synth: ArchivalCalculusSynth):
        if rng.random() < 0.50:
            im, tex = arch_synth.sample(rng, degrade=True)
        else:
            b, tex = self.math_train[rng.randrange(len(self.math_train))]
            im = Image.open(io.BytesIO(b)).convert("RGB")
            if rng.random() < 0.45:
                im = degrade_archival_heavy(im, rng)
        x = preprocess_math_band(im, 488)
        raw_ids = self.cm_tok.encode(tex, task="math", max_len=self.max_len)
        cm_ids = [i for i in raw_ids if i not in (self.cm_tok.pad_id, self.cm_tok.bos_id, self.cm_tok.eos_id, self.cm_tok.math_id, self.cm_tok.chart_id)][: self.max_len - 2]
        body = [CM_OFFSET + i for i in cm_ids]
        dec_in = [TASK_MATH_ID] + body
        tgt = body + [EOS_ID]
        T = len(dec_in)
        return x, dec_in, tgt, np.zeros((T, 8), dtype=np.float32), np.zeros((T,), dtype=np.float32)

    def _encode_chart(self, rng: random.Random, chart_synth: LabeledChartSynth):
        if rng.random() < 0.78 or not self.chartx_train:
            im, md = chart_synth.sample(rng)
        else:
            p, md = self.chartx_train[rng.randrange(len(self.chartx_train))]
            im = Image.open(p).convert("RGB")
        x = preprocess_slanet_pad(im, 488)
        raw_ids = self.cm_tok.encode(md, task="chart", max_len=self.max_len)
        cm_ids = [i for i in raw_ids if i not in (self.cm_tok.pad_id, self.cm_tok.bos_id, self.cm_tok.eos_id, self.cm_tok.math_id, self.cm_tok.chart_id)][: self.max_len - 2]
        body = [CM_OFFSET + i for i in cm_ids]
        dec_in = [TASK_CHART_ID] + body
        tgt = body + [EOS_ID]
        T = len(dec_in)
        return x, dec_in, tgt, np.zeros((T, 8), dtype=np.float32), np.zeros((T,), dtype=np.float32)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        n_workers = wi.num_workers if wi else 1
        rng = random.Random(self.seed + wid * 9973)
        proc_tbl = ExactTableSynthesizer(self.tsr_tok2id)
        arch_synth = ArchivalCalculusSynth()
        chart_synth = LabeledChartSynth()

        for _ in range(wid, self.steps, n_workers):
            samples = []
            for _ in range(self.batch_size):
                u = rng.random()
                if u < 0.35:
                    samples.append(self._encode_table(rng, proc_tbl))
                elif u < 0.75:
                    samples.append(self._encode_math(rng, arch_synth))
                else:
                    samples.append(self._encode_chart(rng, chart_synth))

            max_t = max(len(s[1]) for s in samples)
            B = len(samples)
            imgs = np.stack([s[0] for s in samples], axis=0)
            dec_in = np.full((B, max_t), PAD_ID, dtype=np.int64)
            tgt = np.full((B, max_t), PAD_IGNORE, dtype=np.int64)
            gt_boxes = np.zeros((B, max_t, 8), dtype=np.float32)
            box_mask = np.zeros((B, max_t), dtype=np.float32)
            for bi, (_, di, tg, bx, bm) in enumerate(samples):
                L = len(di)
                dec_in[bi, :L] = di
                tgt[bi, :L] = tg
                gt_boxes[bi, :L] = bx
                box_mask[bi, :L] = bm
            yield (
                torch.from_numpy(imgs),
                torch.from_numpy(dec_in),
                torch.from_numpy(tgt),
                torch.from_numpy(gt_boxes),
                torch.from_numpy(box_mask),
            )


# =============================================================================
# 4. Full 3-Pillar Held-Out Evaluation + BitExact ONNX INT8 Benchmark
# =============================================================================

def decode_cm_tokens(toks: list[int], cm_tok: ChartMathTokenizer) -> str:
    ids = []
    for t in toks:
        if t == EOS_ID:
            break
        if t >= CM_OFFSET:
            ids.append(t - CM_OFFSET)
    return cm_tok.decode(ids)


def decode_tsr_tokens_old(toks: list[int]) -> list[int]:
    out = []
    for t in toks:
        if t == EOS_ID:
            out.append(49)
            break
        if TSR_OFFSET <= t < CM_OFFSET:
            out.append(t - TSR_OFFSET)
    return out


@torch.no_grad()
def evaluate_all_3_pillars(
    model: NebulaStruct1C,
    ev_tbl_clean: list[tuple[np.ndarray, list[int], np.ndarray | None]],
    ev_tbl_deg: list[tuple[np.ndarray, list[int], np.ndarray | None]],
    ev_math_real: list[tuple[np.ndarray, str]],
    ev_math_arch: list[tuple[np.ndarray, str]],
    ev_chart: list[tuple[np.ndarray, str]],
    cm_tok: ChartMathTokenizer,
    device: torch.device,
) -> dict[str, float]:
    model.eval()

    # 1. Tables
    def _eval_tbl(suite):
        rows = []
        tot_tok = tot_stp = 0
        for x, gt_old, gt_cb in suite:
            pr_u, pr_b, stp = model.generate_mtp(torch.from_numpy(x).to(device), TASK_TABLE_ID, max_len=360)
            tot_tok += len(pr_u)
            tot_stp += stp
            rows.append(score_prediction(decode_tsr_tokens_old(pr_u), pr_b, gt_old, gt_cb))
        return agg_metrics(rows), tot_tok / max(1, tot_stp)

    m_tc, tps_t = _eval_tbl(ev_tbl_clean)
    m_td, _ = _eval_tbl(ev_tbl_deg)

    # 2. Math & 3. Charts
    def _eval_seq(suite, task_id: int, max_len: int):
        tot_ed = tot_len = exact = tot_tok = tot_stp = 0
        for x, gt in suite:
            pr_u, _, stp = model.generate_mtp(torch.from_numpy(x).to(device), task_id, max_len=max_len)
            pr = decode_cm_tokens(pr_u, cm_tok)
            tot_ed += edit_distance(pr, gt)
            tot_len += max(1, len(gt))
            if pr == gt:
                exact += 1
            tot_tok += len(pr_u)
            tot_stp += stp
        return 100.0 * tot_ed / max(1, tot_len), 100.0 * exact / max(1, len(suite)), tot_tok / max(1, tot_stp)

    m_real_cer, m_real_ex, tps_m = _eval_seq(ev_math_real, TASK_MATH_ID, 200)
    m_arch_cer, m_arch_ex, _ = _eval_seq(ev_math_arch, TASK_MATH_ID, 200)
    c_cer, c_ex, tps_c = _eval_seq(ev_chart, TASK_CHART_ID, 240)

    # Higher-is-better composite across all 3 structured pillars (agg_metrics already returns 0..100!)
    tbl_s = 0.5 * (m_tc["sim"] + m_td["sim"])
    math_s = max(0.0, 100.0 - 0.5 * (m_real_cer + m_arch_cer))
    chart_s = max(0.0, 100.0 - c_cer)
    comp = 0.40 * tbl_s + 0.35 * math_s + 0.25 * chart_s
    return {
        "comp": comp,
        "tbl_clean_sim": m_tc["sim"],
        "tbl_clean_iou": m_tc["box_iou"],
        "tbl_deg_sim": m_td["sim"],
        "tbl_deg_iou": m_td["box_iou"],
        "math_real_cer": m_real_cer,
        "math_arch_cer": m_arch_cer,
        "math_arch_ex": m_arch_ex,
        "chart_cer": c_cer,
        "chart_ex": c_ex,
        "tps_t": tps_t,
        "tps_m": tps_m,
        "tps_c": tps_c,
    }


def ort_generate_struct(
    enc_sess: ort.InferenceSession,
    dec_sess: ort.InferenceSession,
    img_np: np.ndarray,
    task_id: int,
    use_mtp: bool = True,
    max_len: int = 360,
    n_heads: int = 4,
    hd: int = 64,
) -> tuple[list[int], int]:
    mem_k, mem_v = enc_sess.run(None, {"image": img_np})
    past_k = np.zeros((4, 1, n_heads, 0, hd), dtype=np.float32)
    past_v = np.zeros_like(past_k)
    logits, _, past_k, past_v = dec_sess.run(
        None,
        {
            "input_ids": np.array([[task_id]], dtype=np.int64),
            "pos_offset": np.array([0], dtype=np.int64),
            "past_k": past_k, "past_v": past_v, "mem_k": mem_k, "mem_v": mem_v,
        },
    )
    n_steps = 1
    tok0 = int(logits[0, 0, 0].argmax())
    out_toks = [tok0]
    if tok0 == EOS_ID:
        return out_toks, n_steps
    drafts = [int(logits[0, 0, k].argmax()) for k in (1, 2, 3)]
    cur_tok, t_past = tok0, 1

    if not use_mtp:
        while len(out_toks) < max_len:
            logits, _, past_k, past_v = dec_sess.run(
                None,
                {
                    "input_ids": np.array([[cur_tok]], dtype=np.int64),
                    "pos_offset": np.array([t_past], dtype=np.int64),
                    "past_k": past_k, "past_v": past_v, "mem_k": mem_k, "mem_v": mem_v,
                },
            )
            n_steps += 1
            t_past += 1
            nxt = int(logits[0, 0, 0].argmax())
            out_toks.append(nxt)
            if nxt == EOS_ID:
                break
            cur_tok = nxt
        return out_toks, n_steps

    while len(out_toks) < max_len:
        logits, _, pres_k, pres_v = dec_sess.run(
            None,
            {
                "input_ids": np.array([[cur_tok, drafts[0], drafts[1], drafts[2]]], dtype=np.int64),
                "pos_offset": np.array([t_past], dtype=np.int64),
                "past_k": past_k, "past_v": past_v, "mem_k": mem_k, "mem_v": mem_v,
            },
        )
        n_steps += 1
        matched_all = True
        for j in range(3):
            vj = int(logits[0, j, 0].argmax())
            out_toks.append(vj)
            if vj == EOS_ID or len(out_toks) >= max_len:
                return out_toks, n_steps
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
            if v3 == EOS_ID or len(out_toks) >= max_len:
                return out_toks, n_steps
            past_k, past_v = pres_k, pres_v
            t_past += 4
            cur_tok = v3
            drafts = [int(logits[0, 3, k].argmax()) for k in (1, 2, 3)]
    return out_toks, n_steps


def export_struct_onnx_and_bench(
    model: NebulaStruct1C,
    out_dir: Path,
    sample_tbl: np.ndarray,
    sample_math: np.ndarray,
    sample_chart: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    m = copy.deepcopy(model).cpu().eval()
    fold_rep_modules(m)
    m.encoder.refiner.export_mode = True

    enc_raw = out_dir / "_tmp_enc.onnx"
    dec_raw = out_dir / "_tmp_dec.onnx"
    enc_fp32 = out_dir / "nebula_struct_1c_enc.onnx"
    dec_fp32 = out_dir / "nebula_struct_1c_dec.onnx"
    enc_int8 = out_dir / "nebula_struct_1c_enc_int8.onnx"
    dec_int8 = out_dir / "nebula_struct_1c_dec_int8.onnx"

    torch.onnx.export(
        m.encoder, (torch.randn(1, 3, 488, 488),), str(enc_raw),
        input_names=["image"], output_names=["mem_k", "mem_v"],
        opset_version=17, do_constant_folding=True, dynamo=False,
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
            "input_ids": {1: "step_k"}, "past_k": {3: "past_len"}, "past_v": {3: "past_len"},
            "logits": {1: "step_k"}, "boxes": {1: "step_k"},
            "present_k": {3: "total_len"}, "present_v": {3: "total_len"},
        },
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    onnx.save_model(onnx.load(str(dec_raw), load_external_data=True), str(dec_fp32), save_as_external_data=False)
    enc_raw.unlink(missing_ok=True)
    dec_raw.unlink(missing_ok=True)

    for src, dst in [(enc_fp32, enc_int8), (dec_fp32, dec_int8)]:
        pre = out_dir / f"_pre_{src.name}"
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        quantize_dynamic(str(pre), str(dst), op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QUInt8)
        pre.unlink(missing_ok=True)

    fp_mb = (enc_fp32.stat().st_size + dec_fp32.stat().st_size) / 1e6
    i8_mb = (enc_int8.stat().st_size + dec_int8.stat().st_size) / 1e6
    print(
        f"[EXPORT NebulaStruct-1C] FP32={fp_mb:.2f} MB (enc={enc_fp32.stat().st_size/1e6:.2f}, dec={dec_fp32.stat().st_size/1e6:.2f}) -> "
        f"INT8={i8_mb:.2f} MB (enc={enc_int8.stat().st_size/1e6:.2f}, dec={dec_int8.stat().st_size/1e6:.2f})",
        flush=True,
    )

    # Strict 1C/1T CPU BitExact K1==K4 + Latency Verification across ALL 3 tasks!
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    e_i8 = ort.InferenceSession(str(enc_int8), so, providers=["CPUExecutionProvider"])
    d_i8 = ort.InferenceSession(str(dec_int8), so, providers=["CPUExecutionProvider"])

    exact_cnt = 0
    for name, img, tid in [("TABLE", sample_tbl, TASK_TABLE_ID), ("MATH", sample_math, TASK_MATH_ID), ("CHART", sample_chart, TASK_CHART_ID)]:
        t1, s1 = ort_generate_struct(e_i8, d_i8, img, tid, use_mtp=False, max_len=240, n_heads=H, hd=hd)
        t0 = time.perf_counter()
        t4, s4 = ort_generate_struct(e_i8, d_i8, img, tid, use_mtp=True, max_len=240, n_heads=H, hd=hd)
        ms = (time.perf_counter() - t0) * 1000.0
        ok = (t1 == t4)
        exact_cnt += int(ok)
        print(
            f"  [1C/1T INT8 {name:5s}] BitExact(K1==K4)={ok} | toks={len(t4):3d} in {s4:2d} steps ({len(t4)/max(1,s4):.2f} tok/step) | {ms:.1f} ms/crop",
            flush=True,
        )
    print(f"  [BitExact Summary] {exact_cnt}/3 tasks bit-identical K1==K4!", flush=True)


# =============================================================================
# 5. Main Training Loop
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-struct-1c-v2"))
    ap.add_argument("--init-ckpt", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-struct-1c/best_ema.pt"))
    ap.add_argument("--tsr-cache", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/tsr_v4_cache"))
    ap.add_argument("--tsr-dict", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/layout/table_structure_dict_ch.txt"))
    ap.add_argument("--cm-vocab", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-math-v2.3/chartmath_vocab.json"))
    ap.add_argument("--raw-chartmath", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/raw_chartmath"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--lr", type=float, default=9.0e-4)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=9292)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tsr_vocab, tsr_tok2id = load_slanet_vocab(args.tsr_dict)
    cm_tok = ChartMathTokenizer.load(args.cm_vocab)
    vocab_size = CM_OFFSET + cm_tok.vocab_size
    (args.out_dir / "nebula_struct_vocab.json").write_text(
        json.dumps({
            "vocab_size": vocab_size,
            "pad_id": PAD_ID, "eos_id": EOS_ID,
            "task_table_id": TASK_TABLE_ID, "task_math_id": TASK_MATH_ID, "task_chart_id": TASK_CHART_ID,
            "tsr_offset": TSR_OFFSET, "cm_offset": CM_OFFSET,
            "tsr_vocab": tsr_vocab,
        }, indent=2),
        encoding="utf-8",
    )
    cm_tok.save(args.out_dir / "chartmath_vocab.json")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = NebulaStruct1C(vocab_size=vocab_size, d=256, n_heads=4, d_ff=512, n_loops=2, max_len=448).to(device)
    if args.init_ckpt and args.init_ckpt.exists():
        warmstart_struct(model, args.init_ckpt)
    print(f"[nebula-struct-1c] Params={sum(p.numel() for p in model.parameters())/1e6:.3f}M | vocab={vocab_size}", flush=True)

    if args.dry_run:
        imgs = torch.randn(2, 3, 488, 488, device=device)
        di = torch.randint(0, vocab_size, (2, 16), device=device)
        tg = torch.randint(0, vocab_size, (2, 16), device=device)
        bx = torch.rand(2, 16, 8, device=device)
        bm = torch.ones(2, 16, device=device)
        loss, l0, lb = model.forward_loss(imgs, di, tg, bx, bm)
        loss.backward()
        tmp_x = np.random.randn(1, 3, 488, 488).astype(np.float32)
        export_struct_onnx_and_bench(model, args.out_dir / "_dry", tmp_x, tmp_x, tmp_x)
        import shutil
        shutil.rmtree(args.out_dir / "_dry", ignore_errors=True)
        print(f"[DRY-RUN OK] loss={loss.item():.3f} ce0={l0.item():.3f} box={lb.item():.3f}", flush=True)
        return

    # Load ALL 3 data pillars
    tsr_train = torch.load(args.tsr_cache / "train.pt", weights_only=False)
    tsr_val = torch.load(args.tsr_cache / "val.pt", weights_only=False)
    corpus = ChartMathCorpus(args.raw_chartmath, max_styled=70000)
    math_train = [(b, clean_katex_latex(t)) for b, t in corpus.math_train if t]
    math_val_raw = [(b, clean_katex_latex(t)) for b, t in corpus.math_val if t]
    chartx_train = load_chartx_split(args.raw_chartmath / "chartx/ChartX_annotation_val.json", args.raw_chartmath / "chartx/ChartX_png", max_n=3600)
    chartx_val = load_chartx_split(args.raw_chartmath / "chartx/ChartX_annotation_test.json", args.raw_chartmath / "chartx/ChartX_png", max_n=60)
    print(
        f"[nebula-struct-1c] Data: TSR(train={len(tsr_train)}, val={len(tsr_val)}) | "
        f"Math(train={len(math_train)}, val={len(math_val_raw)}) | ChartX(train={len(chartx_train)}, val={len(chartx_val)})",
        flush=True,
    )

    # Fixed held-out validation suites across ALL 3 pillars
    rng_ev = random.Random(2026)
    proc_ev = ExactTableSynthesizer(tsr_tok2id)
    ev_tbl_clean, ev_tbl_deg = [], []
    for _ in range(25):
        im, toks, cboxes = proc_ev.sample(rng_ev)
        ev_tbl_clean.append((preprocess_slanet_pad(im, 488)[None, ...], toks, cboxes))
        im_d, cb_d = augment_table_sample(im, cboxes.copy(), rng_ev, degrade_prob=1.0)
        ev_tbl_deg.append((preprocess_slanet_pad(im_d, 488)[None, ...], toks, cb_d))

    ev_math_real = []
    for idx in rng_ev.sample(range(len(math_val_raw)), min(40, len(math_val_raw))):
        im = Image.open(io.BytesIO(math_val_raw[idx][0])).convert("RGB")
        ev_math_real.append((preprocess_math_band(im, 488)[None, ...], math_val_raw[idx][1]))

    arch_ev = ArchivalCalculusSynth()
    ev_math_arch = []
    for _ in range(30):
        im, tex = arch_ev.sample(rng_ev, degrade=True)
        ev_math_arch.append((preprocess_math_band(im, 488)[None, ...], tex))

    chart_ev = LabeledChartSynth()
    ev_chart = []
    for _ in range(30):
        im, md = chart_ev.sample(rng_ev)
        ev_chart.append((preprocess_slanet_pad(im, 488)[None, ...], md))

    ema_model = copy.deepcopy(model).eval()
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98), fused=True)
    stream = UnifiedStructStream(
        args.tsr_cache, tsr_train, tsr_tok2id, math_train, chartx_train, cm_tok,
        args.batch_size, args.steps, max_len=384, seed=args.seed,
    )
    loader = DataLoader(stream, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=3, persistent_workers=True)

    best_comp = -1e9
    best_pt = args.out_dir / "best_ema.pt"
    sm_l = sm_ce = sm_bx = 0.0
    t0 = time.perf_counter()

    for step, (imgs, dec_in, tgt, gt_boxes, box_mask) in enumerate(loader, start=1):
        if step > args.steps:
            break
        model.train()
        lr_now = cosine_lr(step, args.steps, args.warmup_steps, args.lr)
        optim.param_groups[0]["lr"] = lr_now

        imgs = imgs.to(device, non_blocking=True)
        dec_in = dec_in.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        gt_boxes = gt_boxes.to(device, non_blocking=True)
        box_mask = box_mask.to(device, non_blocking=True)

        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, l_ce0, l_box = model.forward_loss(imgs, dec_in, tgt, gt_boxes, box_mask)

        if math.isfinite(float(loss.detach())):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optim.step()
            decay = min(0.997, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)

        lv, cev, bxv = float(loss.detach()), float(l_ce0.detach()), float(l_box.detach())
        sm_l = lv if step == 1 else 0.95 * sm_l + 0.05 * lv
        sm_ce = cev if step == 1 else 0.95 * sm_ce + 0.05 * cev
        sm_bx = bxv if step == 1 else 0.95 * sm_bx + 0.05 * bxv

        if step % 200 == 0 or step == 1:
            el = time.perf_counter() - t0
            print(f"step {step:5d}/{args.steps} | loss={sm_l:.3f} ce0={sm_ce:.3f} box={sm_bx:.4f} | lr={lr_now:.2e} | {step/el:.2f} steps/s | {el:.1f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_all_3_pillars(ema_model, ev_tbl_clean, ev_tbl_deg, ev_math_real, ev_math_arch, ev_chart, cm_tok, device)
            print(
                f"  [EVAL step={step}] COMP={ev['comp']:.2f}% || "
                f"TBL(Clean={ev['tbl_clean_sim']:.2f}% IoU={ev['tbl_clean_iou']:.1f}% | Deg={ev['tbl_deg_sim']:.2f}% IoU={ev['tbl_deg_iou']:.1f}% | {ev['tps_t']:.2f}t/s) || "
                f"MATH(RealCER={ev['math_real_cer']:.2f}% ArchCER={ev['math_arch_cer']:.2f}% ArchEx={ev['math_arch_ex']:.1f}% | {ev['tps_m']:.2f}t/s) || "
                f"CHART(CER={ev['chart_cer']:.2f}% Ex={ev['chart_ex']:.1f}% | {ev['tps_c']:.2f}t/s)",
                flush=True,
            )
            if ev["comp"] > best_comp:
                best_comp = ev["comp"]
                torch.save(ema_model.state_dict(), best_pt)
                print(f"  [BEST] Saved {best_pt} (COMP={best_comp:.2f}%)", flush=True)

    # Export FP32 + INT8 ONNX & run BitExact K1==K4 + Strict 1C/1T CPU benchmark!
    ema_model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
    export_struct_onnx_and_bench(ema_model, args.out_dir, ev_tbl_clean[0][0], ev_math_arch[0][0], ev_chart[0][0])
    print(f"[nebula-struct-1c] DONE in {time.perf_counter()-t0:.1f}s | best_comp={best_comp:.2f}%", flush=True)


if __name__ == "__main__":
    main()
