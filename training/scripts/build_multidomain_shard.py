#!/usr/bin/env python3
"""Build a diverse, commercial-safe multi-domain real crop shard (`multidomain_train.{idx,bin}`)
with ZERO overlap with ParseBench 2, OmniParseBench, or olmOCR-bench:

1. `naver-clova-ix/cord-v2` (CC-BY-4.0): real receipts/invoices with ground-truth line bboxes
   and dense aligned numeric/price/tabular text.
2. `HuggingFaceM4/Docmatix` (MIT): diverse modern digital PDFs (scientific, financial, forms,
   dense 6-10pt prose & tables) labeled by our Apache-2.0 `PP-OCRv6_small` teacher on L4 CUDA
   (`confidence >= 0.90`).
"""

from __future__ import annotations

import io
import json
import random
import struct
import subprocess
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

RAW_DIR = Path("/home/ubuntu/nebula-ocr/training/data/raw_parquet")
OUT_PREFIX = Path("/home/ubuntu/nebula-ocr/training/data/real_shards/multidomain_train")
DICT_PATH = Path("/home/ubuntu/nebula-ocr/models/nebula-ocr-v0/nebula_nano_dict.txt")
MODEL_DIR = Path("/home/ubuntu/nebula-ocr/models/nebula-ocr-v0")


def download_parquet_shards(dataset: str, prefix: str, split: str, max_shards: int) -> list[Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset}"
    with urllib.request.urlopen(url, timeout=20) as r:
        files = [f for f in json.loads(r.read())["parquet_files"] if f["split"] == split][:max_shards]
    paths = []
    for i, f in enumerate(files):
        dst = RAW_DIR / f"{prefix}_{split}_{i}.parquet"
        expected = int(f["size"])
        if dst.exists() and abs(dst.stat().st_size - expected) < 2048:
            paths.append(dst)
            continue
        tmp = dst.with_suffix(".parquet.tmp")
        print(f"[download] {dataset} {split}[{i}] ({expected/1e6:.1f} MB) -> {dst}", flush=True)
        subprocess.run(
            ["curl", "-fSL", "--retry", "4", "--retry-delay", "2", "-C", "-", "-o", str(tmp), f["url"]],
            check=True,
        )
        tmp.replace(dst)
        paths.append(dst)
    return paths


def load_allowed_chars() -> set[str]:
    chars = set(DICT_PATH.read_text(encoding="utf-8").splitlines())
    chars.add(" ")
    return chars


def clean_text(s: str, allowed: set[str]) -> str | None:
    s = " ".join(s.strip().split()).replace("\u00a0", " ")
    if not (1 <= len(s) <= 110):
        return None
    if not all(c in allowed for c in s):
        return None
    return s


def crop_to_h48_rgb(img: Image.Image, box: tuple[int, int, int, int], max_w: int = 1240) -> tuple[int, bytes] | None:
    iw, ih = img.size
    x1, y1, x2, y2 = box
    x1 = max(0, min(iw - 1, x1))
    y1 = max(0, min(ih - 1, y1))
    x2 = max(x1 + 1, min(iw, x2))
    y2 = max(y1 + 1, min(ih, y2))
    cw, ch = x2 - x1, y2 - y1
    if cw < 6 or ch < 7 or cw > 3500 or ch > 450:
        return None
    aspect = cw / ch
    if aspect < 0.30 or aspect > 34.0:
        return None
    resized_w = int(round(48.0 * aspect))
    if resized_w < 12 or resized_w > max_w:
        return None
    crop = img.crop((x1, y1, x2, y2)).convert("RGB").resize((resized_w, 48), Image.Resampling.BILINEAR)
    return resized_w, crop.tobytes()


def extract_cord_v2(allowed: set[str]) -> list[tuple[int, bytes, str]]:
    paths = download_parquet_shards("naver-clova-ix/cord-v2", "cordv2", "train", max_shards=4)
    paths += download_parquet_shards("naver-clova-ix/cord-v2", "cordv2", "validation", max_shards=2)
    records: list[tuple[int, bytes, str]] = []
    pages = 0
    for pq_path in paths:
        pf = pq.ParquetFile(pq_path)
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=["image", "ground_truth"])
            imgs = tbl["image"]
            gts = tbl["ground_truth"]
            for i in range(tbl.num_rows):
                img_s = imgs[i].as_py()
                gt_s = gts[i].as_py()
                if not img_s or not img_s.get("bytes") or not gt_s:
                    continue
                try:
                    img = Image.open(io.BytesIO(img_s["bytes"]))
                    gt = json.loads(gt_s)
                except Exception:
                    continue
                pages += 1
                for line in gt.get("valid_line") or []:
                    words = line.get("words") or []
                    if not words:
                        continue
                    xs, ys, toks = [], [], []
                    for w in words:
                        txt = (w.get("text") or "").strip()
                        q = w.get("quad") or {}
                        if not txt or "x1" not in q:
                            continue
                        toks.append(txt)
                        xs.extend([q["x1"], q["x2"], q["x3"], q["x4"]])
                        ys.extend([q["y1"], q["y2"], q["y3"], q["y4"]])
                    if not toks or not xs:
                        continue
                    text = clean_text(" ".join(toks), allowed)
                    if not text:
                        continue
                    pad_x, pad_y = 2, 2
                    box = (int(min(xs)) - pad_x, int(min(ys)) - pad_y, int(max(xs)) + pad_x, int(max(ys)) + pad_y)
                    res = crop_to_h48_rgb(img, box)
                    if res:
                        records.append((res[0], res[1], text))
    print(f"[cord-v2] Extracted {len(records)} ground-truth receipt/tabular lines from {pages} pages", flush=True)
    return records


def extract_docmatix_teacher(allowed: set[str], max_pages: int = 1600, max_crops: int = 65000) -> list[tuple[int, bytes, str]]:
    import nebula_ocr

    paths = download_parquet_shards("HuggingFaceM4/Docmatix", "docmatix", "train", max_shards=3)
    teacher = nebula_ocr.NebulaOcr(model_dir=str(MODEL_DIR), variant="small", device="cuda")
    records: list[tuple[int, bytes, str]] = []
    pages_done = 0
    t0 = time.perf_counter()

    for pq_path in paths:
        if pages_done >= max_pages or len(records) >= max_crops:
            break
        pf = pq.ParquetFile(pq_path)
        for rg_idx in range(pf.num_row_groups):
            if pages_done >= max_pages or len(records) >= max_crops:
                break
            tbl = pf.read_row_group(rg_idx, columns=["images"])
            col = tbl["images"]
            for i in range(tbl.num_rows):
                if pages_done >= max_pages or len(records) >= max_crops:
                    break
                img_list = col[i].as_py() or []
                # Take up to 2 pages per document for maximum document variety
                for img_s in img_list[:2]:
                    if pages_done >= max_pages or len(records) >= max_crops:
                        break
                    raw_bytes = img_s.get("bytes") if isinstance(img_s, dict) else None
                    if not raw_bytes:
                        continue
                    try:
                        img = Image.open(io.BytesIO(raw_bytes))
                        # Skip tiny thumbnails or huge corrupted scans
                        if min(img.size) < 400 or max(img.size) > 4500:
                            continue
                        regions = teacher.recognize_page(raw_bytes, lang="en")
                    except Exception:
                        continue
                    pages_done += 1
                    for reg in regions:
                        if reg.confidence < 0.90:
                            continue
                        text = clean_text(reg.text, allowed)
                        if not text:
                            continue
                        x1, y1, x2, y2 = reg.bbox
                        box = (int(round(x1)) - 1, int(round(y1)) - 1, int(round(x2)) + 1, int(round(y2)) + 1)
                        res = crop_to_h48_rgb(img, box)
                        if res:
                            records.append((res[0], res[1], text))
                    if pages_done % 100 == 0:
                        dt = time.perf_counter() - t0
                        print(
                            f"[docmatix] pages={pages_done}/{max_pages} | crops={len(records)} | {pages_done/dt:.1f} pages/s",
                            flush=True,
                        )
    dt = time.perf_counter() - t0
    print(f"[docmatix] Extracted {len(records)} high-conf (>=0.90) modern PDF lines from {pages_done} pages in {dt:.1f}s", flush=True)
    return records


def write_shard(records: list[tuple[int, bytes, str]], prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    idx_path = prefix.with_suffix(".idx")
    bin_path = prefix.with_suffix(".bin")
    with open(bin_path, "wb") as fb, open(idx_path, "wb") as fi:
        fi.write(struct.pack("<II", 0x4E454231, len(records)))
        offset = 0
        for w, rgb, text in records:
            tb = text.encode("utf-8")
            img_off = offset
            fb.write(rgb)
            offset += len(rgb)
            text_off = offset
            fb.write(tb)
            offset += len(tb)
            fi.write(struct.pack("<QIIQ", img_off, w, len(tb), text_off))
    mb = bin_path.stat().st_size / (1024 * 1024)
    print(f"[shard] Wrote {len(records):6d} multi-domain crops -> {bin_path} ({mb:.1f} MB) + {idx_path.name}", flush=True)


def main() -> None:
    allowed = load_allowed_chars()
    cord = extract_cord_v2(allowed)
    docmatix = extract_docmatix_teacher(allowed, max_pages=1600, max_crops=65000)
    all_recs = cord + docmatix
    random.Random(2026).shuffle(all_recs)
    write_shard(all_recs, OUT_PREFIX)


if __name__ == "__main__":
    main()
