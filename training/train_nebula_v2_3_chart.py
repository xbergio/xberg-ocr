#!/usr/bin/env python3
"""Nebula v2.3-Chart: High-Resolution 384x512 (24x32 = 768 Visual Tokens) Chart-to-Markdown Specialist.

Fixes ALL 3 root causes of v2.2-Chart's 50.03% Real Val CER:
  1. 10.7x higher spatial resolution: 384x512 input with stride-16 encoder -> 24x32 = 768 2D visual tokens
     (vs v2.0/v2.2's blurry 192x384 stride-32 6x12 = 72 tokens where 10pt chart labels were 3px blobs!).
  2. Factorized 2D positional embeddings + 2-layer global visual self-attention so bars/lines/slices attend
     directly to their title, x/y axis ticks, legend, and value labels.
  3. Zero-memorization Infinite-Diversity Compositional Synthetic Charts (6,000+ unique Matplotlib charts
     pre-rendered in parallel across CPU cores) + 100% clean commercial Apache-2.0 InternScience/ChartX,
     paired with a character-grounded vocab (512 tokens) that spells visible labels instead of hallucinating.

Exports drop-in ONNX (`chartmath_encoder.onnx`, `chartmath_decoder_mtp.onnx`, `chartmath_vocab.json` with
`img_h: 384, img_w: 512`) compatible with Rust `NebulaChartMathEngine` (4-Token MTP decoding).
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset

from train_nebula_chartmath import (
    SPECIAL_TOKENS,
    FastMHA,
    SwiGLU,
    chartx_csv_to_markdown,
    edit_distance,
)
from train_nebula_sota import RMSNorm, RepConvBlock, cosine_lr
from train_nebula_turbo import RepDWSepBlock

IMG_H = 384
IMG_W = 512
GRID_H = IMG_H // 16  # 24
GRID_W = IMG_W // 16  # 32
NUM_VIS_TOKENS = GRID_H * GRID_W  # 768


# =============================================================================
# 1. Character-Grounded Chart Tokenizer (vocab=512, zero caption hallucination)
# =============================================================================

class ChartV23Tokenizer:
    def __init__(self, vocab: list[str], img_h: int = IMG_H, img_w: int = IMG_W):
        self.id_to_tok = list(vocab)
        self.tok_to_id = {t: i for i, t in enumerate(self.id_to_tok)}
        self.img_h = img_h
        self.img_w = img_w
        self.pad_id = self.tok_to_id["<pad>"]
        self.bos_id = self.tok_to_id["<bos>"]
        self.eos_id = self.tok_to_id["<eos>"]
        self.unk_id = self.tok_to_id["<unk>"]
        self.math_id = self.tok_to_id["<math>"]
        self.chart_id = self.tok_to_id["<chart>"]
        self.max_tok_len = max(len(t) for t in self.id_to_tok if not (t.startswith("<") and t.endswith(">")))

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_tok)

    @classmethod
    def build(cls, texts: list[str], max_vocab: int = 512) -> "ChartV23Tokenizer":
        counts: Counter[str] = Counter()
        # Only allow short subwords (2..5 chars) + numbers (2..4 digits) + table tags so the decoder
        # MUST visually read and spell out chart titles/categories rather than hallucinating long phrases.
        tok_re = re.compile(r"<caption>|</caption>|\|\s*---\s*|\s*\|\s*|[A-Za-z]{2,5}|\d{2,4}|\s+|.")
        for txt in texts:
            for m in tok_re.findall(txt):
                if len(m) <= 5 or m in SPECIAL_TOKENS:
                    counts[m] += 1

        vocab = list(SPECIAL_TOKENS)
        seen = set(vocab)
        for code in range(32, 127):
            ch = chr(code)
            if ch not in seen:
                vocab.append(ch)
                seen.add(ch)
        for tok, _ in counts.most_common():
            if len(vocab) >= max_vocab:
                break
            if tok not in seen:
                vocab.append(tok)
                seen.add(tok)
        return cls(vocab)

    def encode(self, text: str, max_len: int = 280) -> list[int]:
        ids = [self.bos_id, self.chart_id]
        i = 0
        n = len(text)
        while i < n and len(ids) < max_len - 1:
            matched = False
            # Check special tags first
            if text[i] == "<":
                for sp in ("<caption>", "</caption>"):
                    if text.startswith(sp, i):
                        ids.append(self.tok_to_id[sp])
                        i += len(sp)
                        matched = True
                        break
                if matched:
                    continue
            # Longest-match up to max_tok_len
            hi = min(self.max_tok_len, n - i)
            for l in range(hi, 0, -1):
                sub = text[i : i + l]
                tid = self.tok_to_id.get(sub)
                if tid is not None:
                    ids.append(tid)
                    i += l
                    matched = True
                    break
            if not matched:
                ids.append(self.unk_id)
                i += 1
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id, self.math_id, self.chart_id):
                continue
            if 0 <= idx < len(self.id_to_tok):
                out.append(self.id_to_tok[idx])
        return "".join(out)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {"vocab": self.id_to_tok, "img_h": self.img_h, "img_w": self.img_w},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


# =============================================================================
# 2. High-Res Letterbox & Chart-Safe Augmentation
# =============================================================================

def letterbox_chart(img: Image.Image, target_h: int = IMG_H, target_w: int = IMG_W) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    cw, ch = img.size
    if cw < 1 or ch < 1:
        return Image.new("RGB", (target_w, target_h), (255, 255, 255))
    scale = min(target_w / cw, target_h / ch)
    nw = max(1, min(target_w, int(round(cw * scale))))
    nh = max(1, min(target_h, int(round(ch * scale))))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
    return canvas


def augment_chart_pil(img: Image.Image, rng: random.Random) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    # Mild random margin pad / scale jitter (keeps 100% of text visible!)
    if rng.random() < 0.5:
        pad_x = int(w * rng.uniform(0.0, 0.06))
        pad_y = int(h * rng.uniform(0.0, 0.06))
        bg = (rng.randint(245, 255), rng.randint(245, 255), rng.randint(245, 255))
        canvas = Image.new("RGB", (w + 2 * pad_x, h + 2 * pad_y), bg)
        canvas.paste(img, (pad_x, pad_y))
        img = canvas
    if rng.random() < 0.35:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.90, 1.08))
    if rng.random() < 0.35:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.88, 1.15))
    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.55)))
    if rng.random() < 0.30:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(68, 92))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32)
    arr = (arr / 255.0 - 0.5) * 2.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


# =============================================================================
# 3. Infinite-Diversity Compositional Matplotlib Chart Engine (Parallel!)
# =============================================================================

METRICS = [
    "Revenue", "Sales", "Profit", "Operating Cost", "Market Share", "User Growth",
    "Active Users", "Throughput", "Latency", "Accuracy", "Error Rate", "Energy Output",
    "Carbon Emissions", "Production Volume", "Export Value", "Import Share", "Funding",
    "Budget Allocation", "Adoption Rate", "Retention", "Satisfaction", "Efficiency",
    "Productivity", "Employment", "Enrollment", "Attendance", "Capacity", "Utilization",
    "Spending", "Investment", "Output Index", "Service Index", "Traffic Share", "Demand",
    "Supply", "Inventory", "Margin", "Yield", "Consumption", "Temperature", "Rainfall",
    "Population", "Life Expectancy", "Literacy Rate", "Access Rate", "Coverage",
]

SUBJECTS = [
    "Region", "Department", "Sector", "Country", "Quarter", "Year", "Product Line",
    "Platform", "Category", "Energy Source", "Industry", "Age Group", "Channel",
    "Service Type", "Model Version", "Device Class", "Market Segment", "Program",
    "Division", "City", "State", "Institution", "Research Field", "Crop Type",
    "Transport Mode", "Fuel Type", "Media Format", "Customer Tier", "Asset Class",
]

UNITS = ["($M)", "($K)", "(%)", "(K)", "(M)", "(ms)", "(pts)", "(GWh)", "(tons)", "(USD)", ""]

CAT_POOLS = [
    ["Q1", "Q2", "Q3", "Q4"],
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"],
    ["2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"],
    ["USA", "China", "Germany", "India", "Japan", "Brazil", "UK", "France", "Canada", "Korea"],
    ["North", "South", "East", "West", "Central", "EMEA", "APAC", "LATAM", "MEA"],
    ["Solar", "Wind", "Hydro", "Gas", "Coal", "Nuclear", "Biomass", "Geothermal"],
    ["Tech", "Finance", "Health", "Retail", "Energy", "Media", "Auto", "Telecom"],
    ["Eng", "Sales", "Ops", "R&D", "HR", "Legal", "Support", "Marketing", "Product"],
    ["Mobile", "Web", "Desktop", "API", "Cloud", "Edge", "IoT", "TV"],
    ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Sigma", "Omega"],
    ["Model A", "Model B", "Model C", "Model D", "Model E", "Model F"],
    ["Plan 1", "Plan 2", "Plan 3", "Plan 4", "Plan 5"],
    ["AI", "Bio", "Chem", "Phys", "Math", "Econ", "Law", "Art"],
    ["Food", "Water", "Power", "Steel", "Wood", "Paper", "Glass", "Oil"],
    ["IF", "CP", "SP", "TEC", "EPI", "OSI", "HCI", "TII"],
    ["Agency", "CIO", "Structure", "Links", "Portal", "Data", "Policy"],
    ["Rail", "Road", "Air", "Sea", "Metro", "Bus", "Bike"],
    ["Wheat", "Corn", "Rice", "Soy", "Barley", "Oats", "Cotton"],
]

SERIES_POOLS = [
    ["2023", "2024", "2025"],
    ["Actual", "Target", "Forecast"],
    ["Baseline", "Current", "Projected"],
    ["North", "South", "West"],
    ["Global", "LDCs", "SIDS"],
    ["Mobile", "Web", "API"],
    ["CPU", "GPU", "TPU"],
    ["Q1", "Q2", "Q3"],
    ["Group A", "Group B", "Group C"],
    ["Public", "Private", "Hybrid"],
    ["Low", "Medium", "High"],
    ["Value", "Share", "Rate"],
]

PALETTES = [
    ["#2563eb", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899"],
    ["#1d4e68", "#f4b400", "#3a539b", "#0089ba", "#c8963e", "#6b7280", "#2a9d8f"],
    ["#0d9488", "#e11d48", "#4f46e5", "#d97706", "#059669", "#7c3aed", "#0284c7"],
    ["#334155", "#64748b", "#0f766e", "#b45309", "#9f1239", "#1d4ed8", "#4d7c0f"],
    ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"],
]


def _fmt_number(rng: random.Random, mode: str) -> tuple[float, str]:
    if mode == "int_small":
        v = rng.randint(5, 99)
        return float(v), str(v)
    if mode == "int_med":
        v = rng.randint(10, 850)
        return float(v), str(v)
    if mode == "pct0":
        v = rng.randint(5, 98)
        return float(v), f"{v}%"
    if mode == "pct1":
        v = round(rng.uniform(2.0, 96.0), 1)
        return v, f"{v:.1f}%"
    if mode == "dec1":
        v = round(rng.uniform(1.0, 120.0), 1)
        return v, f"{v:.1f}"
    if mode == "dec2":
        v = round(rng.uniform(0.10, 25.0), 2)
        return v, f"{v:.2f}"
    v = round(rng.uniform(0.10, 0.98), 4)
    return v, f"{v:.4f}"


def _render_chart_worker(args: tuple[int, int]) -> list[tuple[bytes, str]]:
    """Render a chunk of diverse compositional charts into JPEG bytes + Markdown GT."""
    worker_seed, count = args
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = random.Random(worker_seed)
    out: list[tuple[bytes, str]] = []
    num_modes = ["int_small", "int_med", "pct0", "pct1", "dec1", "dec2", "dec4"]
    kinds = ["bar", "bar", "grouped_bar", "stacked_bar", "hbar", "line", "multi_line", "pie", "area"]

    for _ in range(count):
        metric = rng.choice(METRICS)
        subj = rng.choice(SUBJECTS)
        unit = rng.choice(UNITS)
        year_tag = f" ({rng.randint(2018, 2026)})" if rng.random() < 0.35 else ""
        t_style = rng.randint(0, 3)
        if t_style == 0:
            title = f"{metric} by {subj} {unit}".strip()
        elif t_style == 1:
            title = f"{metric} Across {subj}s{year_tag}"
        elif t_style == 2:
            title = f"Annual {metric} {unit}{year_tag}".strip()
        else:
            title = f"{metric} Comparison - {subj}"
        title = re.sub(r"\s+", " ", title).strip()

        pool = list(rng.choice(CAT_POOLS))
        k_cats = rng.randint(3, min(6, len(pool)))
        if pool[0] in ("Q1", "Jan", "2019", "Plan 1", "Model A"):
            start = rng.randint(0, max(0, len(pool) - k_cats))
            cats = pool[start : start + k_cats]
        else:
            cats = rng.sample(pool, k=k_cats)

        kind = rng.choice(kinds)
        s_pool = rng.choice(SERIES_POOLS)
        if kind in ("bar", "hbar", "line", "pie", "area"):
            series = [rng.choice(s_pool)]
        else:
            series = list(s_pool[: rng.randint(2, min(3, len(s_pool)))])

        mode = rng.choice(num_modes)
        if kind == "pie":
            raw = [rng.randint(8, 45) for _ in cats]
            tot = sum(raw)
            pcts = [round(100.0 * r / tot, 1) for r in raw]
            vals_num = {series[0]: pcts}
            vals_str = {series[0]: [f"{p:.1f}%" for p in pcts]}
        else:
            vals_num = {}
            vals_str = {}
            for s in series:
                pairs = [_fmt_number(rng, mode) for _ in cats]
                vals_num[s] = [p[0] for p in pairs]
                vals_str[s] = [p[1] for p in pairs]

        fw = rng.uniform(4.8, 6.4)
        fh = rng.uniform(3.4, 4.6)
        dpi = rng.choice([96, 108, 120])
        fig, ax = plt.subplots(figsize=(fw, fh), dpi=dpi)
        pal = rng.choice(PALETTES)
        colors = [pal[i % len(pal)] for i in range(max(len(series), len(cats)))]
        x = np.arange(len(cats))
        show_title = rng.random() < 0.85
        fsize_tick = rng.choice([8, 9, 10])
        fsize_lbl = rng.choice([7, 8, 9])

        if kind == "bar":
            bar_cols = colors[: len(cats)] if rng.random() < 0.35 else colors[0]
            bars = ax.bar(x, vals_num[series[0]], color=bar_cols, width=rng.uniform(0.45, 0.70))
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=fsize_tick, rotation=rng.choice([0, 0, 0, 20]))
            for b, vs, vn in zip(bars, vals_str[series[0]], vals_num[series[0]]):
                ax.text(b.get_x() + b.get_width() / 2, vn, vs, ha="center", va="bottom", fontsize=fsize_lbl)
            ax.set_ylim(0, max(vals_num[series[0]]) * 1.18)
        elif kind == "grouped_bar":
            w = 0.76 / len(series)
            ymax = 0.0
            for si, s in enumerate(series):
                bars = ax.bar(x + (si - (len(series) - 1) / 2) * w, vals_num[s], width=w * 0.9, label=s, color=colors[si])
                ymax = max(ymax, max(vals_num[s]))
                for b, vs, vn in zip(bars, vals_str[s], vals_num[s]):
                    ax.text(b.get_x() + b.get_width() / 2, vn, vs, ha="center", va="bottom", fontsize=max(6, fsize_lbl - 1))
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=fsize_tick)
            ax.set_ylim(0, ymax * 1.20)
            ax.legend(fontsize=8, frameon=False, ncol=len(series), loc="upper right")
        elif kind == "stacked_bar":
            bottom = np.zeros(len(cats), dtype=np.float64)
            for si, s in enumerate(series):
                arr = np.array(vals_num[s], dtype=np.float64)
                bars = ax.bar(x, arr, bottom=bottom, width=0.56, label=s, color=colors[si])
                for b, vs, vn, bt in zip(bars, vals_str[s], arr, bottom):
                    ax.text(b.get_x() + b.get_width() / 2, bt + vn * 0.5, vs, ha="center", va="center", fontsize=max(6, fsize_lbl - 1), color="white", fontweight="bold")
                bottom += arr
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=fsize_tick)
            ax.set_ylim(0, float(bottom.max()) * 1.16)
            ax.legend(fontsize=8, frameon=False, ncol=len(series), loc="upper right")
        elif kind == "hbar":
            y = np.arange(len(cats))
            bars = ax.barh(y, vals_num[series[0]], color=colors[0], height=0.58)
            ax.set_yticks(y)
            ax.set_yticklabels(cats, fontsize=fsize_tick)
            ax.invert_yaxis()
            xmax = max(vals_num[series[0]])
            for b, vs, vn in zip(bars, vals_str[series[0]], vals_num[series[0]]):
                ax.text(vn + xmax * 0.015, b.get_y() + b.get_height() / 2, vs, ha="left", va="center", fontsize=fsize_lbl)
            ax.set_xlim(0, xmax * 1.24)
        elif kind == "line":
            ax.plot(x, vals_num[series[0]], marker="o", linewidth=2.0, color=colors[0])
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=fsize_tick)
            ymax = max(vals_num[series[0]])
            for xi, vs, vn in zip(x, vals_str[series[0]], vals_num[series[0]]):
                ax.text(xi, vn + ymax * 0.03, vs, ha="center", va="bottom", fontsize=fsize_lbl)
            ax.set_ylim(0, ymax * 1.22)
        elif kind == "area":
            ax.fill_between(x, vals_num[series[0]], color=colors[0], alpha=0.35)
            ax.plot(x, vals_num[series[0]], marker="o", linewidth=2.0, color=colors[0])
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=fsize_tick)
            ymax = max(vals_num[series[0]])
            for xi, vs, vn in zip(x, vals_str[series[0]], vals_num[series[0]]):
                ax.text(xi, vn + ymax * 0.03, vs, ha="center", va="bottom", fontsize=fsize_lbl)
            ax.set_ylim(0, ymax * 1.22)
        elif kind == "multi_line":
            ymax = 0.0
            for si, s in enumerate(series):
                ax.plot(x, vals_num[s], marker=rng.choice(["o", "s", "^"]), linewidth=1.8, label=s, color=colors[si])
                ymax = max(ymax, max(vals_num[s]))
                for xi, vs, vn in zip(x, vals_str[s], vals_num[s]):
                    ax.text(xi, vn, vs, ha="center", va="bottom", fontsize=max(6, fsize_lbl - 1))
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=fsize_tick)
            ax.set_ylim(0, ymax * 1.22)
            ax.legend(fontsize=8, frameon=False, ncol=len(series), loc="upper right")
        else:  # pie
            ax.pie(
                vals_num[series[0]],
                labels=[f"{c} ({v})" for c, v in zip(cats, vals_str[series[0]])],
                colors=colors[: len(cats)],
                textprops={"fontsize": fsize_lbl},
                startangle=rng.choice([0, 45, 90, 140]),
            )

        if show_title:
            ax.set_title(title, fontsize=rng.choice([10, 11, 12]), fontweight="bold", pad=8)
        if kind != "pie":
            ax.grid(axis="x" if kind == "hbar" else "y", linestyle="--", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="jpeg", dpi=dpi, pil_kwargs={"quality": 90})
        plt.close(fig)

        # Ground-truth LlamaParse-style markdown table
        col0 = subj if rng.random() < 0.45 else "Category"
        lines: list[str] = []
        if show_title:
            lines.append(f"<caption>{title}</caption>")
        lines.append("| " + " | ".join([col0] + series) + " |")
        lines.append("| " + " | ".join(["---"] * (1 + len(series))) + " |")
        for ci, c in enumerate(cats):
            lines.append("| " + " | ".join([c] + [vals_str[s][ci] for s in series]) + " |")
        out.append((buf.getvalue(), "\n".join(lines)))
    return out


# =============================================================================
# 4. Clean Commercial Apache-2.0 ChartX Loader + Hybrid Dataset
# =============================================================================

def load_chartx_clean(chartx_root: Path, val_size: int = 300) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    items: list[tuple[Path, str]] = []
    seen_paths: set[str] = set()
    for fn in ("ChartX_annotation_val.json", "ChartX_annotation_test.json"):
        jf = chartx_root / fn
        if not jf.exists():
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        for row in data:
            if not isinstance(row, dict):
                continue
            rel = str(row.get("img", "")).lstrip("./")
            if not rel or rel in seen_paths:
                continue
            p = chartx_root / "ChartX_png" / rel
            if not p.exists():
                continue
            md = chartx_csv_to_markdown(
                str(row.get("title", "")),
                str(row.get("chart_type", "")),
                str(row.get("csv", "")),
                str(row.get("description", "")),
                drop_prose_caption=True,
            )
            if md and len(md) <= 640:
                seen_paths.add(rel)
                items.append((p, md))
    # Exact same deterministic seed=42 split as v2.2 so REAL_CER is 100% apples-to-apples!
    rng = random.Random(42)
    rng.shuffle(items)
    n_val = min(val_size, max(100, len(items) // 12))
    return items[n_val:], items[:n_val]


class HybridChartDataset(Dataset):
    def __init__(
        self,
        real_items: list[tuple[Path, str]],
        synth_items: list[tuple[bytes, str]],
        tok: ChartV23Tokenizer,
        real_prob: float = 0.45,
        epoch_samples: int = 16000,
        max_len: int = 280,
    ):
        self.real_items = real_items
        self.synth_items = synth_items
        self.tok = tok
        self.real_prob = real_prob
        self.epoch_samples = epoch_samples
        self.max_len = max_len

    def __len__(self) -> int:
        return self.epoch_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, list[int]]:
        rng = random.Random((idx * 1000003) ^ random.randrange(1 << 30))
        if self.real_items and rng.random() < self.real_prob:
            p, gt = rng.choice(self.real_items)
            pil = Image.open(p).convert("RGB")
        else:
            raw, gt = rng.choice(self.synth_items)
            pil = Image.open(io.BytesIO(raw)).convert("RGB")
        pil = augment_chart_pil(pil, rng)
        pil = letterbox_chart(pil, IMG_H, IMG_W)
        return pil_to_tensor(pil), self.tok.encode(gt, max_len=self.max_len)


def make_collate(pad_id: int):
    def _collate(batch: list[tuple[torch.Tensor, list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        imgs = torch.stack([b[0] for b in batch], dim=0)
        max_l = max(len(b[1]) for b in batch)
        seqs = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        for i, (_, ids) in enumerate(batch):
            seqs[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        return imgs, seqs
    return _collate


# =============================================================================
# 5. High-Res 384x512 Stride-16 Visual Encoder (24x32 = 768 Visual Tokens!)
# =============================================================================

class EncoderBlock2D(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 4, drop: float = 0.08):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = FastMHA(d_model, n_heads=n_heads, drop=drop, cross=False)
        self.n2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_model * 2, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x))


class ChartEncoderV23(nn.Module):
    """High-res 2D RepConv + RepDWSep + SE encoder: [B,3,384,512] -> [B,768,256] (24x32 tokens)."""

    def __init__(self, d_model: int = 256, drop: float = 0.08):
        super().__init__()
        self.num_tokens = NUM_VIS_TOKENS
        self.stem = RepConvBlock(3, 32, stride=(2, 2))               # 192x256
        self.s1 = nn.Sequential(
            RepDWSepBlock(32, 64, stride=(2, 2)),                     # 96x128
            RepDWSepBlock(64, 64, stride=(1, 1), use_se=True),
        )
        self.s2 = nn.Sequential(
            RepDWSepBlock(64, 128, stride=(2, 2)),                    # 48x64
            RepDWSepBlock(128, 128, stride=(1, 1), use_se=True),
        )
        self.s3 = nn.Sequential(
            RepDWSepBlock(128, 192, stride=(2, 2)),                   # 24x32 (STRIDE 16!)
            RepDWSepBlock(192, 192, stride=(1, 1), use_se=True),
        )
        self.s4 = nn.Sequential(
            RepDWSepBlock(192, d_model, stride=(1, 1)),               # keep FULL 24x32 resolution!
            RepDWSepBlock(d_model, d_model, stride=(1, 1), use_se=True),
        )
        # Factorized 2D row + col positional embeddings (24 rows + 32 cols)
        self.row_pos = nn.Parameter(torch.randn(1, GRID_H, 1, d_model) * 0.02)
        self.col_pos = nn.Parameter(torch.randn(1, 1, GRID_W, d_model) * 0.02)
        self.blocks = nn.ModuleList([EncoderBlock2D(d_model, n_heads=4, drop=drop) for _ in range(2)])
        self.out_norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.s4(self.s3(self.s2(self.s1(self.stem(x)))))          # [B, D, 24, 32]
        pos = (self.row_pos + self.col_pos).reshape(1, NUM_VIS_TOKENS, -1)
        tok = f.flatten(2).transpose(1, 2) + pos                      # [B, 768, D]
        for blk in self.blocks:
            tok = blk(tok)
        return self.out_norm(tok)


class MTPDecoderLayerV23(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 4, drop: float = 0.10):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.self_attn = FastMHA(d_model, n_heads, drop=drop, cross=False)
        self.n2 = RMSNorm(d_model)
        self.cross_attn = FastMHA(d_model, n_heads, drop=drop, cross=True)
        self.n3 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_model * 2, drop=drop)

    def forward(self, x: torch.Tensor, mem: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.n1(x), causal_mask=causal_mask)
        x = x + self.cross_attn(self.n2(x), mem=mem)
        return x + self.ffn(self.n3(x))


class NebulaChartV23(nn.Module):
    def __init__(
        self,
        vocab_size: int = 512,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        max_len: int = 300,
        mtp: int = 4,
        drop: float = 0.10,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.mtp = mtp
        self.encoder = ChartEncoderV23(d_model=d_model, drop=drop * 0.8)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(drop)
        self.layers = nn.ModuleList([MTPDecoderLayerV23(d_model, n_heads, drop=drop) for _ in range(n_layers)])
        self.dec_norm = RMSNorm(d_model)
        self.mtp_heads = nn.ModuleList([nn.Linear(d_model, vocab_size, bias=False) for _ in range(mtp)])
        self.mtp_heads[0].weight = self.tok_emb.weight

    def decode_hidden(self, tok_ids: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        B, L = tok_ids.shape
        pos = torch.arange(L, device=tok_ids.device).unsqueeze(0)
        x = self.emb_drop(self.tok_emb(tok_ids) + self.pos_emb(pos))
        causal_mask = torch.triu(torch.full((L, L), float("-inf"), device=tok_ids.device, dtype=x.dtype), diagonal=1)
        for layer in self.layers:
            x = layer(x, mem, causal_mask)
        return self.dec_norm(x)

    def forward_loss(self, imgs: torch.Tensor, seq_ids: torch.Tensor, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        mem = self.encoder(imgs)
        dec_in = seq_ids[:, :-1]
        h = self.decode_hidden(dec_in, mem)
        weights = [1.0, 0.40, 0.20, 0.12]
        total = torch.tensor(0.0, device=imgs.device)
        loss_0 = torch.tensor(0.0, device=imgs.device)
        L_in = dec_in.shape[1]
        for k in range(self.mtp):
            if L_in <= k:
                break
            logits_k = self.mtp_heads[k](h[:, : L_in - k, :])
            target_k = seq_ids[:, 1 + k : 1 + L_in]
            lk = F.cross_entropy(logits_k.reshape(-1, self.vocab_size), target_k.reshape(-1), ignore_index=pad_id, label_smoothing=0.05)
            if k == 0:
                loss_0 = lk
            total = total + weights[k] * lk
        return total, loss_0

    @torch.no_grad()
    def generate_greedy_batch(
        self,
        imgs: torch.Tensor,
        prompt_id: int,
        bos_id: int,
        eos_id: int,
        max_new: int = 200,
    ) -> list[list[int]]:
        mem = self.encoder(imgs)
        B = imgs.shape[0]
        ids = torch.tensor([[bos_id, prompt_id]] * B, dtype=torch.long, device=imgs.device)
        done = [False] * B
        for _ in range(max_new):
            h = self.decode_hidden(ids, mem)[:, -1, :]
            nxt = self.mtp_heads[0](h).argmax(dim=-1)
            ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
            for b in range(B):
                if nxt[b].item() == eos_id:
                    done[b] = True
            if all(done):
                break
        return ids.tolist()

    def prepare_for_export(self) -> "NebulaChartV23":
        m = copy.deepcopy(self).eval().cpu().float()
        for mod in m.modules():
            if hasattr(mod, "reparameterize"):
                mod.reparameterize()
            if isinstance(mod, (RMSNorm, FastMHA)):
                mod.export_mode = True
        return m


class DecoderStepWrapper(nn.Module):
    def __init__(self, core: NebulaChartV23):
        super().__init__()
        self.core = core

    def forward(self, tok_ids: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        h = self.core.decode_hidden(tok_ids, mem)[:, -1, :]
        return torch.stack([head(h) for head in self.core.mtp_heads], dim=1)


def export_onnx(model: NebulaChartV23, out_dir: Path) -> tuple[float, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    m = model.prepare_for_export()
    enc_path = out_dir / "chartmath_encoder.onnx"
    dec_path = out_dir / "chartmath_decoder_mtp.onnx"
    torch.onnx.export(
        m.encoder,
        (torch.randn(1, 3, IMG_H, IMG_W),),
        str(enc_path),
        input_names=["image"],
        output_names=["memory"],
        dynamic_axes={"image": {0: "batch"}, "memory": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    dec_wrap = DecoderStepWrapper(m).eval()
    torch.onnx.export(
        dec_wrap,
        (torch.zeros(1, 8, dtype=torch.long), torch.randn(1, NUM_VIS_TOKENS, m.d_model)),
        str(dec_path),
        input_names=["token_ids", "memory"],
        output_names=["mtp_logits"],
        dynamic_axes={
            "token_ids": {0: "batch", 1: "seq_len"},
            "memory": {0: "batch", 1: "mem_len"},
            "mtp_logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    return enc_path.stat().st_size / 1e6, dec_path.stat().st_size / 1e6


@torch.no_grad()
def evaluate(
    model: NebulaChartV23,
    real_val: list[tuple[Path, str]],
    synth_val: list[tuple[bytes, str]],
    tok: ChartV23Tokenizer,
    device: torch.device,
    n_eval: int = 32,
) -> tuple[float, float, float, float, list[tuple[str, str]]]:
    model.eval()
    examples: list[tuple[str, str]] = []

    def _run_batch(items: list[tuple[Any, str]], is_path: bool, tag: str) -> tuple[float, float]:
        errs, chars, exact = 0, 0, 0
        sub = items[:n_eval]
        bs = 16
        for start in range(0, len(sub), bs):
            chunk = sub[start : start + bs]
            imgs = []
            for src, _ in chunk:
                pil = Image.open(src).convert("RGB") if is_path else Image.open(io.BytesIO(src)).convert("RGB")
                imgs.append(pil_to_tensor(letterbox_chart(pil, IMG_H, IMG_W)))
            batch_t = torch.stack(imgs, dim=0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                preds = model.generate_greedy_batch(batch_t, tok.chart_id, tok.bos_id, tok.eos_id, max_new=200)
            for j, ((_, gt), pred_ids) in enumerate(zip(chunk, preds)):
                pred = tok.decode(pred_ids).strip()
                errs += edit_distance(pred, gt)
                chars += max(1, len(gt))
                if pred == gt:
                    exact += 1
                if start + j < 3:
                    examples.append(
                        (
                            f"[{tag}] GT  : {gt.replace(chr(10), ' // ')[:115]}",
                            f"[{tag}] PRED: {pred.replace(chr(10), ' // ')[:115]}",
                        )
                    )
        return errs / max(1, chars), exact / max(1, len(sub))

    r_cer, r_ex = _run_batch(real_val, True, "CHARTX")
    s_cer, s_ex = _run_batch(synth_val, False, "SYNTH ")
    return r_cer, r_ex, s_cer, s_ex, examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/nebula-ocr/models/nebula-chart-v2.3"))
    ap.add_argument("--chartx-root", type=Path, default=Path("/home/ubuntu/nebula-ocr/training/data/raw_chartmath/chartx"))
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=9e-4)
    ap.add_argument("--synth-pool", type=int, default=6400)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    t0 = time.time()
    real_train, real_val = load_chartx_clean(args.chartx_root, val_size=300)
    print(f"[v2.3-chart] Loaded ChartX (Apache-2.0): train={len(real_train)} val={len(real_val)}", flush=True)

    # Pre-render (or load cached) infinite-diversity compositional synthetic charts across CPU workers!
    cache_path = Path("/tmp/nebula_v23_synth_pool.pkl")
    if cache_path.exists():
        import pickle
        with open(cache_path, "rb") as f:
            synth_train, synth_val = pickle.load(f)
        print(f"[v2.3-chart] Loaded cached {len(synth_train)} train + {len(synth_val)} val synth charts in {time.time()-t0:.1f}s!", flush=True)
    else:
        print(f"[v2.3-chart] Pre-rendering {args.synth_pool} diverse compositional charts across {args.workers} CPU workers...", flush=True)
        per_w = args.synth_pool // args.workers
        jobs = [(10000 + i * 7919, per_w) for i in range(args.workers)]
        synth_train: list[tuple[bytes, str]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for chunk in ex.map(_render_chart_worker, jobs):
                synth_train.extend(chunk)
        synth_val = _render_chart_worker((999983, 48))
        import pickle
        with open(cache_path, "wb") as f:
            pickle.dump((synth_train, synth_val), f)
        print(f"[v2.3-chart] Rendered & cached {len(synth_train)} train + {len(synth_val)} unseen val synth charts in {time.time()-t0:.1f}s!", flush=True)

    # Build character-grounded tokenizer (vocab=512, saves img_h=384, img_w=512!)
    all_texts = [gt for _, gt in real_train] + [gt for _, gt in synth_train[:2000]]
    tok = ChartV23Tokenizer.build(all_texts, max_vocab=512)
    tok.save(args.out_dir / "chartmath_vocab.json")
    print(f"[v2.3-chart] Built character-grounded vocab={tok.vocab_size} | input={IMG_H}x{IMG_W} -> {GRID_H}x{GRID_W}={NUM_VIS_TOKENS} visual tokens!", flush=True)

    model = NebulaChartV23(vocab_size=tok.vocab_size, d_model=256, n_layers=4, n_heads=4, max_len=300, mtp=4, drop=0.10).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v2.3-chart] Model params={n_params:,} (~{n_params*4/1e6:.2f} MB FP32)", flush=True)

    ds = HybridChartDataset(real_train, synth_train, tok, real_prob=0.42, epoch_samples=args.steps * args.batch_size * args.grad_accum + 1024)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=make_collate(tok.pad_id), drop_last=True)
    it = iter(dl)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=4e-2, betas=(0.9, 0.98))
    ema_loss = None
    best_score = 1e9
    t_train = time.time()

    for step in range(1, args.steps + 1):
        if step <= 250:
            lr = args.lr * (step / 250.0)
        else:
            prog = (step - 250) / max(1, args.steps - 250)
            lr = args.lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                imgs, seqs = next(it)
            except StopIteration:
                it = iter(dl)
                imgs, seqs = next(it)
            imgs = imgs.to(device, non_blocking=True)
            seqs = seqs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, loss0 = model.forward_loss(imgs, seqs, tok.pad_id)
                loss_scaled = loss / args.grad_accum
            loss_scaled.backward()
            step_loss += float(loss0.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        decay = min(0.996, (1 + step) / (15 + step))
        with torch.no_grad():
            for ep, mp in zip(ema.parameters(), model.parameters()):
                ep.mul_(decay).add_(mp, alpha=1.0 - decay)

        ema_loss = step_loss if ema_loss is None else 0.92 * ema_loss + 0.08 * step_loss

        if step == 1 or step % 100 == 0:
            elapsed = time.time() - t_train
            print(
                f"step {step:5d}/{args.steps} | w={IMG_W:4d} bs={args.batch_size*args.grad_accum:3d} | "
                f"loss={step_loss:7.4f} (ema={ema_loss:7.4f}) | lr={lr:.2e} | {step/max(elapsed,1e-3):.2f} steps/s | {elapsed:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            r_cer, r_ex, s_cer, s_ex, exs = evaluate(ema, real_val, synth_val, tok, device, n_eval=32)
            print(
                f"  [EVAL step={step}] REAL_CER={r_cer*100:.2f}% (exact={r_ex*100:.2f}%) | "
                f"SYNTH_CER={s_cer*100:.2f}% (exact={s_ex*100:.2f}%)",
                flush=True,
            )
            for gt_s, pr_s in exs:
                print(f"    {gt_s}", flush=True)
                print(f"    {pr_s}", flush=True)
            comb = 0.60 * r_cer + 0.40 * s_cer
            if comb < best_score:
                best_score = comb
                torch.save({"model": ema.state_dict(), "step": step, "r_cer": r_cer, "s_cer": s_cer}, args.out_dir / "best_ema.pt")
                enc_mb, dec_mb = export_onnx(ema, args.out_dir)
                print(
                    f"  [EXPORT] New best (comb={comb*100:.2f}%)! enc={enc_mb:.2f}MB dec={dec_mb:.2f}MB -> {args.out_dir}",
                    flush=True,
                )

    print(f"[v2.3-chart] DONE in {time.time()-t_train:.1f}s | best_comb={best_score*100:.2f}% | out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
