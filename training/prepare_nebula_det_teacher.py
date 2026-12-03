#!/usr/bin/env python3
"""Precompute high-resolution (960px) clean teacher probability maps from `pp-ocrv6_small_det.onnx`
for all 14,081 real document pages in `training/data/layout_v3_distill/`.

Runs on CUDA (L4 GPU) in ~90s and saves lossless 1-channel uint8 PNG masks (`0..255`) +
stratified train/val manifest JSONs for `training/train_nebula_det_1c.py` (`exp23`).
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN_BGR = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD_BGR = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def resize_db_max(im: Image.Image, limit_side_len: int = 960) -> Image.Image:
    w, h = im.size
    ratio = 1.0
    if max(h, w) > limit_side_len:
        ratio = limit_side_len / float(max(h, w))
    nw = max(32, int(round(w * ratio / 32.0)) * 32)
    nh = max(32, int(round(h * ratio / 32.0)) * 32)
    if (nw, nh) != (w, h):
        im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    return im


def preprocess_bgr_db(im: Image.Image) -> np.ndarray:
    """Exact `oar-ocr-core` DBModel preprocessing: RGB -> BGR, /255, ImageNet mean/std, CHW."""
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    bgr = rgb[..., ::-1].transpose(2, 0, 1)  # [3, H, W]
    return ((bgr - MEAN_BGR) / STD_BGR)[None, ...].astype(np.float32)


def source_bucket(name: str) -> str:
    parts = name.split("_")
    if parts[0] in ("olmocr", "v3", "chartx"):
        return "_".join(parts[:2])
    return parts[0]


def main() -> None:
    src_root = Path("/home/ubuntu/nebula-ocr/training/data/layout_v3_distill")
    out_root = Path("/home/ubuntu/nebula-ocr/training/data/det_v1_distill")
    mask_dir = out_root / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    teacher_path = Path("/home/ubuntu/nebula-ocr/models/nebula-ocr-v0/pp-ocrv6_small_det.onnx")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(teacher_path), providers=providers)
    print(f"[det-teacher] Loaded {teacher_path.name} on {sess.get_providers()}", flush=True)

    pages: list[Path] = []
    for sub in ("images", "images_v3"):
        d = src_root / sub
        if d.exists():
            pages.extend(sorted(d.glob("*.jpg")))
    print(f"[det-teacher] Found {len(pages)} real document pages", flush=True)

    t0 = time.perf_counter()
    records: list[dict] = []
    done = skipped = 0
    for i, p in enumerate(pages, start=1):
        stem = f"{p.parent.name}__{p.stem}"
        mp = mask_dir / f"{stem}.png"
        src = source_bucket(p.name)
        if mp.exists() and mp.stat().st_size > 100:
            records.append({"img": str(p), "mask": str(mp), "src": src})
            skipped += 1
            continue
        try:
            im = Image.open(p).convert("RGB")
            im_r = resize_db_max(im, 960)
            x = preprocess_bgr_db(im_r)
            prob = sess.run(None, {"x": x})[0][0, 0]  # [H, W] in [0, 1]
            u8 = np.clip(np.round(prob * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8, mode="L").save(mp, format="PNG", compress_level=1)
            records.append({"img": str(p), "mask": str(mp), "src": src})
            done += 1
        except Exception as e:
            print(f"  [warn] skip {p.name}: {e}", flush=True)
        if i % 1000 == 0 or i == len(pages):
            dt = time.perf_counter() - t0
            print(
                f"[det-teacher] {i:5d}/{len(pages)} (new={done}, cached={skipped}) | {i/max(1e-6,dt):.1f} p/s | {dt:.1f}s",
                flush=True,
            )

    # Stratified 500-page validation split across every source bucket
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_src[r["src"]].append(r)

    rng = random.Random(2026)
    train_recs: list[dict] = []
    val_recs: list[dict] = []
    for src, items in sorted(by_src.items()):
        rng.shuffle(items)
        n_val = max(10, min(60, int(round(len(items) * 0.036))))
        val_recs.extend(items[:n_val])
        train_recs.extend(items[n_val:])

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    (out_root / "train.json").write_text(json.dumps(train_recs), encoding="utf-8")
    (out_root / "val.json").write_text(json.dumps(val_recs), encoding="utf-8")
    print(
        f"[det-teacher] DONE in {time.perf_counter()-t0:.1f}s | train={len(train_recs)}, val={len(val_recs)} | out={out_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
