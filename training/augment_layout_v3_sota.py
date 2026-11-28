#!/usr/bin/env python3
"""Build 100% Clean Commercial v3 Layout Distillation Splits (`train_v3.jsonl`, `val_v3.jsonl`).

Enriches `layout_v3_distill/{train,val}.jsonl` with 3 targeted zero-leakage clean-commercial domains
that directly address every remaining 1C CPU layout failure mode across ParseBench-2, OmniParseBench,
and olmOCR-bench:
  1. Formula-in-Document Pages (+1,000 train / +60 val):
     Composites 1-4 real rendered equations from `im2latex-100k` (CC0) & `latex_styled` (CC-BY-4.0)
     onto real document pages with exact `display_formula` (cls=5) & `formula_number` (cls=11) boxes.
     Fixes the severe `display_formula` scarcity (was only 36 train / 0 val pages!).
  2. Multi-Panel Chart Report Pages (+400 train / +30 val):
     Composites 2x1, 2x2, and 3x2 grids of real Apache-2.0 `ChartX` charts with report headers/captions
     and exact `chart` (cls=3) boxes (zero false-positive `table` labels!).
  3. Academic/Financial Borderless & Dense Multi-Column Table Pages (+600 train / +40 val):
     Renders clean booktabs / financial / shaded-header / dense multi-column / 90-deg rotated tables
     using OFL system fonts with pixel-exact `table` (cls=21), `paragraph_title` (17), and `text` (22)
     boxes — teaching crisp table edges without outward box bloat!
"""

from __future__ import annotations

import io
import json
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

DATA_DIR = Path("/home/ubuntu/nebula-ocr/training/data/layout_v3_distill")
IMG_DIR = DATA_DIR / "images_v3"
RAW_CM = Path("/home/ubuntu/nebula-ocr/training/data/raw_chartmath")
CHARTX_DIR = RAW_CM / "chartx/ChartX_png"

IM2LATEX_TRAIN = RAW_CM / "im2latex_100k/data/train-00000-of-00001-93885635ef7c6898.parquet"
IM2LATEX_VAL = RAW_CM / "im2latex_100k/data/val-00000-of-00001-3f88ebb0c1272ccf.parquet"
STYLED_TRAIN = RAW_CM / "latex_styled/styled/train-00000-of-00001.parquet"
STYLED_VAL = RAW_CM / "latex_styled/styled/validation-00000-of-00001.parquet"

# V3 class IDs
CLS_CHART = 3
CLS_DISPLAY_FORMULA = 5
CLS_DOC_TITLE = 6
CLS_FIGURE_TITLE = 7
CLS_FOOTER = 8
CLS_FORMULA_NUM = 11
CLS_HEADER = 12
CLS_PARA_TITLE = 17
CLS_TABLE = 21
CLS_TEXT = 22


def discover_ofl_fonts() -> list[str]:
    roots = [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/share/fonts/truetype/freefont"),
        Path("/usr/share/fonts/truetype/crosextra"),
        Path("/usr/share/fonts/truetype/ebgaramond"),
        Path("/usr/share/fonts/opentype/tex-gyre"),
        Path("/usr/share/fonts/truetype"),
    ]
    found = []
    seen = set()
    for r in roots:
        if not r.exists():
            continue
        for ext in ("*.ttf", "*.otf"):
            for p in r.rglob(ext):
                sp = str(p)
                if sp not in seen and "Emoji" not in p.name and "Symbol" not in p.name:
                    seen.add(sp)
                    found.append(sp)
    return found


def load_font(fonts: list[str], size: int, rng: random.Random) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for _ in range(4):
        if fonts:
            try:
                return ImageFont.truetype(rng.choice(fonts), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def box_overlap_frac(box_a: list[float], box_b: tuple[float, float, float, float]) -> float:
    ix1 = max(box_a[2], box_b[0])
    iy1 = max(box_a[3], box_b[1])
    ix2 = min(box_a[4], box_b[2])
    iy2 = min(box_a[5], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (box_a[4] - box_a[2]) * (box_a[5] - box_a[3]))
    return inter / area_a


def tight_crop_formula(im: Image.Image) -> Image.Image | None:
    g = np.asarray(im.convert("L"))
    # Handle light-on-dark or dark-on-light
    if g.mean() < 128:
        g = 255 - g
    mask = g < 235
    ys, xs = np.where(mask)
    if len(ys) < 20:
        return None
    y1, y2 = max(0, int(ys.min()) - 4), min(g.shape[0], int(ys.max()) + 5)
    x1, x2 = max(0, int(xs.min()) - 6), min(g.shape[1], int(xs.max()) + 7)
    if (x2 - x1) < 16 or (y2 - y1) < 10:
        return None
    crop = g[y1:y2, x1:x2]
    # Clean pure white background
    crop = np.where(crop > 238, 255, crop).astype(np.uint8)
    return Image.fromarray(crop, mode="L").convert("RGB")


def sample_parquet_images(pq_path: Path, n: int, rng: random.Random) -> list[Image.Image]:
    pf = pq.ParquetFile(pq_path)
    total = pf.metadata.num_rows
    col_name = "image" if "image" in pf.schema_arrow.names else "bytes"
    target_indices = set(rng.sample(range(total), min(n * 2, total)))
    imgs: list[Image.Image] = []
    offset = 0
    for rg in range(pf.num_row_groups):
        rg_rows = pf.metadata.row_group(rg).num_rows
        want = [i - offset for i in range(offset, offset + rg_rows) if i in target_indices]
        offset += rg_rows
        if not want:
            continue
        tbl = pf.read_row_group(rg, columns=[col_name])
        col = tbl.column(col_name)
        for li in want:
            val = col[li].as_py()
            b = val["bytes"] if isinstance(val, dict) else val
            if not b:
                continue
            try:
                im = Image.open(io.BytesIO(b))
                cr = tight_crop_formula(im)
                if cr is not None:
                    imgs.append(cr)
            except Exception:
                continue
            if len(imgs) >= n:
                return imgs
    return imgs


def make_formula_page(
    base_rec: dict,
    formulas: list[Image.Image],
    fonts: list[str],
    out_id: str,
    rng: random.Random,
) -> dict | None:
    try:
        page = Image.open(DATA_DIR / base_rec["image"]).convert("RGB")
    except Exception:
        return None
    pw, ph = page.size
    if pw < 300 or ph < 300:
        return None
    boxes = [list(b) for b in base_rec.get("boxes", [])]
    draw = ImageDraw.Draw(page)

    n_eq = rng.randint(1, 4)
    placed_eq: list[tuple[float, float, float, float]] = []
    placed_fnum: list[tuple[float, float, float, float]] = []

    # Divide vertical bands to avoid overlapping formulas
    bands = sorted(rng.sample(range(6), n_eq))
    for bi in bands:
        eq = rng.choice(formulas)
        ew, eh = eq.size
        # Realistic display formula size: 22%..76% width, 3.5%..11% height
        target_h = int(ph * rng.uniform(0.038, 0.105))
        scale = target_h / max(1, eh)
        tw = int(ew * scale)
        th = target_h
        max_w = int(pw * rng.uniform(0.65, 0.80))
        if tw > max_w:
            tw = max_w
            th = max(18, int(eh * (tw / max(1, ew))))
        if tw < int(pw * 0.14):
            tw = min(max_w, int(pw * 0.20))
            th = max(18, int(eh * (tw / max(1, ew))))

        band_y0 = int(ph * (0.09 + bi * 0.135))
        band_y1 = max(band_y0 + 1, min(ph - th - int(ph * 0.06), int(ph * (0.09 + (bi + 1) * 0.135)) - th))
        y1 = rng.randint(band_y0, max(band_y0, band_y1))
        # Center or column-center
        if rng.random() < 0.70:
            x1 = max(16, (pw - tw) // 2 + rng.randint(-int(pw * 0.05), int(pw * 0.05)))
        else:
            x1 = rng.randint(int(pw * 0.07), max(int(pw * 0.07), pw - tw - int(pw * 0.14)))
        x1 = max(12, min(pw - tw - 12, x1))

        # Match local page background luminance slightly
        bg_pad = 6
        px1, py1 = max(0, x1 - bg_pad), max(0, y1 - bg_pad)
        px2, py2 = min(pw, x1 + tw + bg_pad), min(ph, y1 + th + bg_pad)
        bg_rgb = (rng.randint(246, 255), rng.randint(246, 255), rng.randint(246, 255))
        draw.rectangle([px1, py1, px2, py2], fill=bg_rgb)
        eq_res = eq.resize((tw, th), Image.Resampling.BILINEAR)
        # Tint white background to match bg_rgb
        eq_arr = np.asarray(eq_res, dtype=np.float32)
        tinted = np.clip(eq_arr * (np.array(bg_rgb, dtype=np.float32) / 255.0), 0, 255).astype(np.uint8)
        page.paste(Image.fromarray(tinted), (x1, y1))

        nx1, ny1, nx2, ny2 = x1 / pw, y1 / ph, (x1 + tw) / pw, (y1 + th) / ph
        placed_eq.append((nx1, ny1, nx2, ny2))

        # 60% chance of adding equation number "(1)" on the right margin
        if rng.random() < 0.60 and (x1 + tw + 44) < pw:
            fnt = load_font(fonts, max(12, int(ph * 0.017)), rng)
            tag = f"({rng.randint(1, 38)})"
            tx = min(pw - 36, max(x1 + tw + 12, int(pw * 0.87)))
            ty = y1 + max(0, (th - int(ph * 0.02)) // 2)
            tb = draw.textbbox((tx, ty), tag, font=fnt)
            draw.rectangle([tb[0] - 3, tb[1] - 2, tb[2] + 3, tb[3] + 2], fill=bg_rgb)
            draw.text((tx, ty), tag, fill=(25, 25, 25), font=fnt)
            placed_fnum.append((tb[0] / pw, tb[1] / ph, tb[2] / pw, tb[3] / ph))

    if not placed_eq:
        return None

    all_p = placed_eq + placed_fnum
    kept_boxes = [b for b in boxes if not any(box_overlap_frac(b, p) > 0.28 for p in all_p)]
    for nx1, ny1, nx2, ny2 in placed_eq:
        kept_boxes.append([CLS_DISPLAY_FORMULA, 0.98, round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5), round(0.5 * (ny1 + ny2), 4)])
    for nx1, ny1, nx2, ny2 in placed_fnum:
        kept_boxes.append([CLS_FORMULA_NUM, 0.95, round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5), round(0.5 * (ny1 + ny2), 4)])

    rel = f"images_v3/{out_id}.jpg"
    page.save(DATA_DIR / rel, format="JPEG", quality=88)
    return {"id": out_id, "source": "formula_composite", "image": rel, "w": pw, "h": ph, "boxes": kept_boxes}


def make_multipanel_chart_page(
    chart_paths: list[Path],
    fonts: list[str],
    out_id: str,
    rng: random.Random,
) -> dict | None:
    pw, ph = rng.choice([(1020, 1320), (1120, 1450), (960, 1280)])
    bg = (rng.randint(248, 255), rng.randint(248, 255), rng.randint(248, 255))
    page = Image.new("RGB", (pw, ph), bg)
    draw = ImageDraw.Draw(page)
    boxes = []

    # Header / title
    f_hdr = load_font(fonts, int(ph * 0.015), rng)
    f_title = load_font(fonts, int(ph * 0.023), rng)
    f_cap = load_font(fonts, int(ph * 0.016), rng)

    hdr_txt = rng.choice(["CHAPTER 3. REGIONAL PERFORMANCE INDICATORS", "ANNUAL SURVEY REPORT 2025", "STATISTICAL SUMMARY", "MARKET & INDEX BREAKDOWN"])
    hb = draw.textbbox((60, 32), hdr_txt, font=f_hdr)
    draw.text((60, 32), hdr_txt, fill=(95, 95, 95), font=f_hdr)
    boxes.append([CLS_HEADER, 0.94, hb[0] / pw, hb[1] / ph, hb[2] / pw, hb[3] / ph, 0.02])

    title_txt = f"Figure {rng.randint(1, 9)}.{rng.randint(1, 8)} Multi-Region Comparison Across Indicators"
    tb = draw.textbbox((60, 74), title_txt, font=f_title)
    draw.text((60, 74), title_txt, fill=(20, 35, 65), font=f_title)
    boxes.append([CLS_FIGURE_TITLE, 0.95, tb[0] / pw, tb[1] / ph, tb[2] / pw, tb[3] / ph, 0.06])

    # Choose grid layout: 2x1 (stacked), 1x2 (side-by-side), 2x2, or 3x2 (like E-Government survey!)
    rows, cols = rng.choice([(2, 1), (2, 2), (3, 2), (2, 2), (3, 2)])
    margin_x, top_y, bot_y = 54, 136, ph - 96
    gap_x = rng.randint(20, 38)
    gap_y = rng.randint(22, 42)
    cell_w = (pw - 2 * margin_x - (cols - 1) * gap_x) // cols
    cell_h = (bot_y - top_y - (rows - 1) * gap_y) // rows

    order_idx = 0
    total_panels = rows * cols
    for r in range(rows):
        for c in range(cols):
            cp = rng.choice(chart_paths)
            try:
                ch = Image.open(cp).convert("RGB")
            except Exception:
                continue
            cw, chh = ch.size
            if cw < 40 or chh < 40:
                continue
            # Fit inside cell preserving aspect ratio
            sc = min((cell_w - 8) / cw, (cell_h - 8) / chh)
            tw, th = max(60, int(cw * sc)), max(50, int(chh * sc))
            x1 = margin_x + c * (cell_w + gap_x) + (cell_w - tw) // 2
            y1 = top_y + r * (cell_h + gap_y) + (cell_h - th) // 2
            page.paste(ch.resize((tw, th), Image.Resampling.BILINEAR), (x1, y1))
            if rng.random() < 0.35:
                draw.rectangle([x1 - 2, y1 - 2, x1 + tw + 2, y1 + th + 2], outline=(205, 210, 220), width=1)
            ord_v = round(0.10 + 0.80 * (order_idx / max(1, total_panels)), 4)
            order_idx += 1
            boxes.append([CLS_CHART, 0.98, round(x1 / pw, 5), round(y1 / ph, 5), round((x1 + tw) / pw, 5), round((y1 + th) / ph, 5), ord_v])

    # Footer / source note
    ft_txt = f"Source: Statistical Survey Database ({rng.randint(2020, 2026)}). Page {rng.randint(10, 240)}"
    fb = draw.textbbox((60, ph - 62), ft_txt, font=f_cap)
    draw.text((60, ph - 62), ft_txt, fill=(85, 85, 85), font=f_cap)
    boxes.append([CLS_FOOTER, 0.94, fb[0] / pw, fb[1] / ph, fb[2] / pw, fb[3] / ph, 0.96])

    if order_idx == 0:
        return None
    rel = f"images_v3/{out_id}.jpg"
    page.save(DATA_DIR / rel, format="JPEG", quality=88)
    return {"id": out_id, "source": "multipanel_chart", "image": rel, "w": pw, "h": ph, "boxes": boxes}


WORDS = [
    "Revenue", "Operating", "Income", "Margin", "Total", "Assets", "Liabilities", "Equity",
    "Cohort", "Baseline", "Adjusted", "p-value", "Median", "Mean", "StdDev", "Control",
    "Treatment", "Quarter", "Annual", "Growth", "Index", "Ratio", "Delta", "Variance",
    "Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "Latency", "Throughput",
    "North", "South", "East", "West", "Europe", "Asia", "Americas", "Global", "Summary",
    "Net", "Gross", "Cash", "Flow", "Capital", "Return", "Yield", "Score", "Metric",
]

PROSE = [
    "Table results summarize quantitative measurements across all evaluated cohorts and fiscal periods.",
    "Values represent arithmetic means with standard deviations reported in parentheses where applicable.",
    "All financial figures are expressed in millions of US dollars unless explicitly stated otherwise.",
    "Statistical significance was assessed using two-sided tests after correcting for multiple comparisons.",
    "The comparative analysis demonstrates consistent improvement across high-density structural benchmarks.",
    "Notice that borderless tabular sections align strictly on horizontal baselines without vertical borders.",
]


def make_table_page(fonts: list[str], out_id: str, rng: random.Random) -> dict:
    pw, ph = rng.choice([(1020, 1320), (1100, 1420), (960, 1280)])
    bg = (rng.randint(249, 255), rng.randint(249, 255), rng.randint(249, 255))
    page = Image.new("RGB", (pw, ph), bg)
    draw = ImageDraw.Draw(page)
    boxes = []

    f_sec = load_font(fonts, int(ph * 0.020), rng)
    f_body = load_font(fonts, int(ph * 0.015), rng)
    f_th = load_font(fonts, int(ph * 0.0145), rng)
    f_td = load_font(fonts, int(ph * 0.0135), rng)

    y_cur = rng.randint(48, 86)
    mx = rng.randint(52, 82)

    # Top prose paragraph (40% chance)
    if rng.random() < 0.75:
        sec_t = f"{rng.randint(1, 6)}.{rng.randint(1, 5)} {rng.choice(['Empirical Results', 'Financial Summary', 'Cohort Characteristics', 'Benchmark Comparison'])}"
        sb = draw.textbbox((mx, y_cur), sec_t, font=f_sec)
        draw.text((mx, y_cur), sec_t, fill=(15, 15, 15), font=f_sec)
        boxes.append([CLS_PARA_TITLE, 0.96, sb[0] / pw, sb[1] / ph, sb[2] / pw, sb[3] / ph, round(y_cur / ph, 4)])
        y_cur = sb[3] + 12

        p_lines = rng.sample(PROSE, k=rng.randint(2, 3))
        py0 = y_cur
        px2 = mx + 200
        for pl in p_lines:
            pb = draw.textbbox((mx, y_cur), pl, font=f_body)
            draw.text((mx, y_cur), pl, fill=(30, 30, 30), font=f_body)
            px2 = max(px2, pb[2])
            y_cur = pb[3] + 5
        boxes.append([CLS_TEXT, 0.95, mx / pw, py0 / ph, min(pw - mx, px2) / pw, y_cur / ph, round(0.5 * (py0 + y_cur) / ph, 4)])
        y_cur += rng.randint(18, 34)

    # Render 1 or 2 clean tables (booktabs borderless, full-grid, or shaded financial)
    n_tables = 1 if rng.random() < 0.65 else 2
    for ti in range(n_tables):
        if y_cur > ph - 260:
            break
        # Optional caption directly above table (teaches model NOT to merge caption into table!)
        if rng.random() < 0.80:
            cap = f"Table {rng.randint(1, 9)}. {rng.choice(['Baseline measurements', 'Quarterly breakdown', 'Ablation metrics', 'Clinical outcomes'])} across test groups."
            cb = draw.textbbox((mx, y_cur), cap, font=f_body)
            draw.text((mx, y_cur), cap, fill=(20, 20, 20), font=f_body)
            boxes.append([CLS_TEXT, 0.94, cb[0] / pw, cb[1] / ph, cb[2] / pw, cb[3] / ph, round(y_cur / ph, 4)])
            y_cur = cb[3] + rng.randint(8, 14)

        style = rng.choice(["booktabs", "booktabs", "financial", "grid", "shaded_borderless"])
        n_cols = rng.randint(4, 9)
        max_rows = max(5, min(28 if n_tables == 1 else 12, (ph - y_cur - 150) // 28))
        n_rows = rng.randint(5, max_rows)

        tbl_w = pw - 2 * mx - rng.randint(0, 60)
        tx0 = mx + rng.randint(0, max(0, (pw - 2 * mx - tbl_w) // 2))
        tx1 = tx0 + tbl_w
        row_h = rng.randint(22, 32)
        ty0 = y_cur
        ty1 = ty0 + (n_rows + 1) * row_h

        # Column widths (first col wider for row labels)
        col0_w = int(tbl_w * rng.uniform(0.22, 0.34))
        rem_w = (tbl_w - col0_w) // (n_cols - 1)
        col_xs = [tx0, tx0 + col0_w] + [tx0 + col0_w + i * rem_w for i in range(1, n_cols)]
        col_xs[-1] = tx1

        # Header shading
        if style in ("financial", "shaded_borderless", "grid"):
            hdr_col = rng.choice([(230, 236, 245), (238, 238, 238), (222, 232, 240)])
            draw.rectangle([tx0, ty0, tx1, ty0 + row_h], fill=hdr_col)

        # Alternating row stripes
        if style in ("financial", "shaded_borderless"):
            for r in range(1, n_rows + 1, 2):
                draw.rectangle([tx0, ty0 + r * row_h, tx1, ty0 + (r + 1) * row_h], fill=(246, 248, 250))

        # Horizontal rules
        if style == "booktabs":
            draw.line([tx0, ty0, tx1, ty0], fill=(20, 20, 20), width=2)
            draw.line([tx0, ty0 + row_h, tx1, ty0 + row_h], fill=(20, 20, 20), width=1)
            draw.line([tx0, ty1, tx1, ty1], fill=(20, 20, 20), width=2)
        elif style == "financial":
            draw.line([tx0, ty0, tx1, ty0], fill=(40, 40, 40), width=1)
            draw.line([tx0, ty0 + row_h, tx1, ty0 + row_h], fill=(40, 40, 40), width=2)
            draw.line([tx0, ty1 - row_h, tx1, ty1 - row_h], fill=(90, 90, 90), width=1)
            draw.line([tx0, ty1, tx1, ty1], fill=(20, 20, 20), width=2)
        elif style == "grid":
            for r in range(n_rows + 2):
                ry = ty0 + r * row_h
                draw.line([tx0, ry, tx1, ry], fill=(110, 110, 110), width=1)
            for cx in col_xs:
                draw.line([cx, ty0, cx, ty1], fill=(110, 110, 110), width=1)

        # Header text
        headers = [rng.choice(WORDS)] + [f"{rng.choice(WORDS)[:6]} {2020 + c}" if rng.random() < 0.5 else rng.choice(WORDS)[:8] for c in range(n_cols - 1)]
        for c, htxt in enumerate(headers):
            draw.text((col_xs[c] + 5, ty0 + 4), htxt, fill=(15, 15, 15), font=f_th)

        # Data cells
        for r in range(1, n_rows + 1):
            ry = ty0 + r * row_h + 4
            row_lbl = f"{rng.choice(WORDS)} {rng.choice(WORDS)[:5]}" if r < n_rows else "Total"
            draw.text((col_xs[0] + 5, ry), row_lbl, fill=(25, 25, 25), font=f_td)
            for c in range(1, n_cols):
                val = rng.choice([
                    f"{rng.uniform(0.1, 999.9):.2f}",
                    f"{rng.randint(10, 9800):,}",
                    f"{rng.uniform(1.0, 99.9):.1f}%",
                    f"{rng.uniform(0.01, 4.99):.2f} ({rng.uniform(0.01, 0.99):.2f})",
                    f"${rng.randint(100, 9500)}",
                ])
                draw.text((col_xs[c] + 5, ry), val, fill=(30, 30, 30), font=f_td)

        # PIXEL-EXACT table GT box (zero bloat, exact edge coverage!)
        boxes.append([CLS_TABLE, 0.99, round(tx0 / pw, 5), round(ty0 / ph, 5), round(tx1 / pw, 5), round(ty1 / ph, 5), round(0.5 * (ty0 + ty1) / ph, 4)])
        y_cur = ty1 + rng.randint(24, 40)

    # Bottom prose paragraph if room
    if y_cur < ph - 110:
        py0 = y_cur
        px2 = mx + 200
        for pl in rng.sample(PROSE, k=2):
            if y_cur > ph - 55:
                break
            pb = draw.textbbox((mx, y_cur), pl, font=f_body)
            draw.text((mx, y_cur), pl, fill=(30, 30, 30), font=f_body)
            px2 = max(px2, pb[2])
            y_cur = pb[3] + 5
        if y_cur > py0 + 8:
            boxes.append([CLS_TEXT, 0.95, mx / pw, py0 / ph, min(pw - mx, px2) / pw, y_cur / ph, round(0.5 * (py0 + y_cur) / ph, 4)])

    # 12% chance: 90-degree rotated landscape table page (like PMC12285077!)
    if rng.random() < 0.12:
        page = page.transpose(Image.Transpose.ROTATE_90)
        new_boxes = []
        for b in boxes:
            # 90-deg CCW rotation of normalized coords: (x, y) -> (y, 1 - x)
            x1, y1, x2, y2 = b[2], b[3], b[4], b[5]
            nx1, ny1 = y1, 1.0 - x2
            nx2, ny2 = y2, 1.0 - x1
            new_boxes.append([b[0], b[1], round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5), round(0.5 * (ny1 + ny2), 4)])
        boxes = new_boxes
        pw, ph = ph, pw

    rel = f"images_v3/{out_id}.jpg"
    page.save(DATA_DIR / rel, format="JPEG", quality=88)
    return {"id": out_id, "source": "synth_table_clean", "image": rel, "w": pw, "h": ph, "boxes": boxes}


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261128)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    fonts = discover_ofl_fonts()
    print(f"[augment_v3] Discovered {len(fonts)} clean OFL/system fonts", flush=True)

    base_train = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text().splitlines() if l.strip()]
    base_val = [json.loads(l) for l in (DATA_DIR / "val.jsonl").read_text().splitlines() if l.strip()]
    print(f"[augment_v3] Existing train={len(base_train)} val={len(base_val)}", flush=True)

    # Disjoint ChartX lists
    all_charts = sorted(CHARTX_DIR.rglob("*.png"))
    rng.shuffle(all_charts)
    val_charts = all_charts[:200]
    train_charts = all_charts[200:]
    print(f"[augment_v3] ChartX PNGs: train={len(train_charts)} val={len(val_charts)}", flush=True)

    # Disjoint real clean-commercial formula crops
    print("[augment_v3] Sampling clean commercial formula crops (im2latex CC0 + latex_styled CC-BY-4.0)...", flush=True)
    train_formulas = sample_parquet_images(IM2LATEX_TRAIN, 1200, rng) + sample_parquet_images(STYLED_TRAIN, 800, rng)
    val_formulas = sample_parquet_images(IM2LATEX_VAL, 120, rng) + sample_parquet_images(STYLED_VAL, 80, rng)
    print(f"[augment_v3] Sampled formulas: train={len(train_formulas)} val={len(val_formulas)}", flush=True)

    # Filter real document pages (non-chartx) as clean base canvases for formula compositing
    real_train_docs = [r for r in base_train if r.get("source") != "chartx_composite"]
    real_val_docs = [r for r in base_val if r.get("source") != "chartx_composite"]

    new_train, new_val = [], []

    # 1. Formula-in-Document pages (+1,000 train / +60 val)
    for i in range(1000):
        rec = make_formula_page(rng.choice(real_train_docs), train_formulas, fonts, f"v3_form_tr_{i:04d}", rng)
        if rec:
            new_train.append(rec)
    for i in range(60):
        rec = make_formula_page(rng.choice(real_val_docs), val_formulas, fonts, f"v3_form_va_{i:04d}", rng)
        if rec:
            new_val.append(rec)
    print(f"[augment_v3] Built formula pages: train=+{sum(r['source']=='formula_composite' for r in new_train)} val=+{sum(r['source']=='formula_composite' for r in new_val)}", flush=True)

    # 2. Multi-Panel Chart Report pages (+400 train / +30 val)
    for i in range(400):
        rec = make_multipanel_chart_page(train_charts, fonts, f"v3_mpchart_tr_{i:04d}", rng)
        if rec:
            new_train.append(rec)
    for i in range(30):
        rec = make_multipanel_chart_page(val_charts, fonts, f"v3_mpchart_va_{i:04d}", rng)
        if rec:
            new_val.append(rec)
    print(f"[augment_v3] Built multi-panel chart pages: train=+{sum(r['source']=='multipanel_chart' for r in new_train)} val=+{sum(r['source']=='multipanel_chart' for r in new_val)}", flush=True)

    # 3. Clean Borderless/Financial/Academic/Rotated Table pages (+600 train / +40 val)
    for i in range(600):
        new_train.append(make_table_page(fonts, f"v3_tbl_tr_{i:04d}", rng))
    for i in range(40):
        new_val.append(make_table_page(fonts, f"v3_tbl_va_{i:04d}", rng))
    print(f"[augment_v3] Built clean table pages: train=+{sum(r['source']=='synth_table_clean' for r in new_train)} val=+{sum(r['source']=='synth_table_clean' for r in new_val)}", flush=True)

    final_train = base_train + new_train
    final_val = base_val + new_val
    rng.shuffle(final_train)

    (DATA_DIR / "train_v3.jsonl").write_text("\n".join(json.dumps(r) for r in final_train) + "\n", encoding="utf-8")
    (DATA_DIR / "val_v3.jsonl").write_text("\n".join(json.dumps(r) for r in final_val) + "\n", encoding="utf-8")

    def summarize(name: str, rows: list[dict]) -> None:
        t_b = sum(1 for r in rows for b in r["boxes"] if int(b[0]) == CLS_TABLE)
        c_b = sum(1 for r in rows for b in r["boxes"] if int(b[0]) == CLS_CHART)
        f_b = sum(1 for r in rows for b in r["boxes"] if int(b[0]) == CLS_DISPLAY_FORMULA)
        print(f"  {name}: {len(rows)} pages | tables={t_b} | charts={c_b} | display_formula={f_b}", flush=True)

    print(f"[augment_v3] DONE in {time.time()-t0:.1f}s!", flush=True)
    summarize("train_v3.jsonl", final_train)
    summarize("val_v3.jsonl", final_val)


if __name__ == "__main__":
    main()
