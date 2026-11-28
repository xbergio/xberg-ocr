#!/usr/bin/env python3
"""Augment layout_v3_distill/train.jsonl with 1,200 realistic ChartX-in-Document pages (Apache-2.0).

Takes real clean-commercial pages from train_base.jsonl and composites 1-2 real ChartX (Apache-2.0)
charts (across all 18 chart types: bar, line, pie, box, area, scatter, multi-axes, heatmap, etc.)
in clean non-overlapping positions (updating/filtering occluded teacher boxes cleanly).
Also saves 60 additional held-out ChartX-in-Document pages into val.jsonl for reliable ChartRec eval!
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from PIL import Image

DATA_DIR = Path("/home/ubuntu/nebula-ocr/training/data/layout_v3_distill")
IMG_DIR = DATA_DIR / "images"
CHARTX_DIR = Path("/home/ubuntu/nebula-ocr/training/data/raw_chartmath/chartx/ChartX_png")


def box_overlap_frac(box_a: list[float], box_b: tuple[float, float, float, float]) -> float:
    """Fraction of box_a covered by box_b (both normalized xyxy)."""
    ix1 = max(box_a[2], box_b[0])
    iy1 = max(box_a[3], box_b[1])
    ix2 = min(box_a[4], box_b[2])
    iy2 = min(box_a[5], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (box_a[4] - box_a[2]) * (box_a[5] - box_a[3]))
    return inter / area_a


def composite_charts_on_page(
    base_rec: dict,
    chart_paths: list[Path],
    out_id: str,
    rng: random.Random,
) -> dict | None:
    try:
        page = Image.open(DATA_DIR / base_rec["image"]).convert("RGB")
    except Exception:
        return None
    pw, ph = page.size
    boxes = [list(b) for b in base_rec.get("boxes", [])]

    n_charts = 1 if rng.random() < 0.65 else 2
    placed: list[tuple[float, float, float, float]] = []

    for ci in range(n_charts):
        cp = rng.choice(chart_paths)
        try:
            ch = Image.open(cp).convert("RGB")
        except Exception:
            continue
        cw, ch_h = ch.size
        if cw < 40 or ch_h < 40:
            continue

        # Target width: 38%..78% of page width (single-col or full-width)
        target_w_frac = rng.uniform(0.36, 0.78) if n_charts == 1 else rng.uniform(0.38, 0.46)
        tw = max(80, min(pw - 24, int(round(pw * target_w_frac))))
        th = max(64, int(round(tw * (ch_h / float(cw)))))
        if th > int(ph * 0.46):
            th = int(ph * rng.uniform(0.28, 0.44))
            tw = max(80, min(pw - 24, int(round(th * (cw / float(ch_h))))))

        # Place either side-by-side (when 2 charts) or top/mid/bottom region
        if n_charts == 2:
            if ci == 0:
                x1 = rng.randint(12, max(12, pw // 2 - tw - 4)) if tw < pw // 2 - 16 else 12
            else:
                x1 = rng.randint(max(12, pw // 2 + 4), max(12, pw - tw - 12))
            y1 = rng.randint(int(ph * 0.10), max(int(ph * 0.10), ph - th - int(ph * 0.08)))
        else:
            x1 = rng.randint(12, max(12, pw - tw - 12))
            y1 = rng.randint(int(ph * 0.08), max(int(ph * 0.08), ph - th - int(ph * 0.08)))

        nx1, ny1, nx2, ny2 = x1 / pw, y1 / ph, (x1 + tw) / pw, (y1 + th) / ph
        if any(box_overlap_frac([0, 1, p[0], p[1], p[2], p[3]], (nx1, ny1, nx2, ny2)) > 0.05 for p in placed):
            continue

        ch_res = ch.resize((tw, th), Image.Resampling.BILINEAR)
        # Clean thin white padding border like real embedded PDF figures
        page.paste(ch_res, (x1, y1))
        placed.append((nx1, ny1, nx2, ny2))

    if not placed:
        return None

    # Filter background boxes heavily occluded by the pasted chart(s)
    kept_boxes = []
    for b in boxes:
        if any(box_overlap_frac(b, p) > 0.35 for p in placed):
            continue
        kept_boxes.append(b)

    # Add exact chart ground-truth boxes (class 3 = "chart", teacher score = 0.98, approx y-center order)
    for nx1, ny1, nx2, ny2 in placed:
        ord_val = round(min(1.0, max(0.0, 0.5 * (ny1 + ny2))), 4)
        kept_boxes.append([3, 0.98, round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5), ord_val])

    rel_img = f"images/{out_id}.jpg"
    page.save(DATA_DIR / rel_img, format="JPEG", quality=88)
    return {
        "id": out_id,
        "source": "chartx_composite",
        "image": rel_img,
        "w": pw,
        "h": ph,
        "boxes": kept_boxes,
    }


def main() -> None:
    train_p = DATA_DIR / "train.jsonl"
    val_p = DATA_DIR / "val.jsonl"
    base_train_p = DATA_DIR / "train_base.jsonl"
    base_val_p = DATA_DIR / "val_base.jsonl"

    if not base_train_p.exists():
        shutil.copy2(train_p, base_train_p)
    if not base_val_p.exists():
        shutil.copy2(val_p, base_val_p)

    train_recs = [json.loads(ln) for ln in base_train_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_recs = [json.loads(ln) for ln in base_val_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    all_charts = sorted(CHARTX_DIR.rglob("*.png"))
    rng = random.Random(2026)
    rng.shuffle(all_charts)
    val_charts = all_charts[:200]
    train_charts = all_charts[200:]
    print(f"[chartx-aug] Found {len(all_charts)} Apache-2.0 ChartX PNGs (train={len(train_charts)}, val={len(val_charts)})", flush=True)

    # Generate 1,200 train chart-in-document composites
    aug_train = []
    for i in range(1200):
        base = train_recs[rng.randrange(len(train_recs))]
        rec = composite_charts_on_page(base, train_charts, f"chartx_tr_{i:05d}", rng)
        if rec is not None:
            aug_train.append(rec)

    # Generate 60 held-out val chart-in-document composites (using ONLY val charts + val pages!)
    aug_val = []
    for i in range(60):
        base = val_recs[rng.randrange(len(val_recs))]
        rec = composite_charts_on_page(base, val_charts, f"chartx_va_{i:05d}", rng)
        if rec is not None:
            aug_val.append(rec)

    final_train = train_recs + aug_train
    final_val = val_recs + aug_val
    rng.shuffle(final_train)

    with open(train_p, "w", encoding="utf-8") as f:
        for r in final_train:
            f.write(json.dumps(r) + "\n")
    with open(val_p, "w", encoding="utf-8") as f:
        for r in final_val:
            f.write(json.dumps(r) + "\n")

    tr_charts = sum(sum(1 for b in r["boxes"] if int(b[0]) == 3) for r in final_train)
    va_charts = sum(sum(1 for b in r["boxes"] if int(b[0]) == 3) for r in final_val)
    print(
        f"[chartx-aug] DONE! train={len(final_train)} pages ({tr_charts} charts) | "
        f"val={len(final_val)} pages ({va_charts} charts)",
        flush=True,
    )


if __name__ == "__main__":
    main()
