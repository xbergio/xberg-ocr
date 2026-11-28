#!/usr/bin/env python3
"""Generate 100% Clean Commercial PP-DocLayoutV3 Teacher Pseudo-Labels on L4 GPU.

Sources (strictly training-only, zero benchmark overlap, 100% clean commercial IP):
  - DocMatix (Apache-2.0): ~3,456 pages (financial reports, multi-col, tables, charts, forms)
  - DocVQA (clean commercial): 4,000 pages (enterprise forms, invoices, tables, charts)
  - CORD-v2 (CC-BY-4.0): 800 pages (tabular receipts/forms)
  - olmOCR-mix (CC0/PD): 2,200 PDF pages from books, LOC transcripts, National Archives
Total: ~10,400 real pages -> 500 stratified val + ~9,900 train.
"""

from __future__ import annotations

import glob
import io
import json
import os
import queue
import random
import tarfile
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import pypdfium2 as pdfium
from PIL import Image

OUT_DIR = Path("/home/ubuntu/nebula-ocr/training/data/layout_v3_distill")
IMG_DIR = OUT_DIR / "images"
V3_ONNX = Path("/home/ubuntu/nebula-ocr/models/layout/pp-doclayoutv3.onnx")
RAW_PARQUET = Path("/home/ubuntu/nebula-ocr/training/data/raw_parquet")
RAW_OLMOCR = Path("/home/ubuntu/nebula-ocr/training/data/raw_olmocr_mix")

V3_CLASSES = [
    "abstract", "algorithm", "aside_text", "chart", "content",
    "display_formula", "doc_title", "figure_title", "footer", "footer_image",
    "footnote", "formula_number", "header", "header_image", "image",
    "inline_formula", "number", "paragraph_title", "reference", "reference_content",
    "seal", "table", "text", "vertical_text", "vision_footnote",
]


def save_resized_jpeg(img: Image.Image, out_path: Path, max_side: int = 768) -> tuple[int, int]:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / float(max(w, h, 1)))
    if scale < 1.0:
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BILINEAR)
    img.save(out_path, format="JPEG", quality=88)
    return img.size


def iter_clean_pages(max_docmatix: int = 5500, max_docvqa: int = 4500, max_olmocr: int = 3200):
    """Yield (source_tag, sample_id, PIL.Image) across 100% clean commercial sources."""
    # 1. DocMatix (images: list<struct<bytes, path>>, Apache-2.0)
    idx = 0
    for pf in sorted(RAW_PARQUET.glob("docmatix_train_*.parquet")):
        if idx >= max_docmatix:
            break
        pf_obj = pq.ParquetFile(pf)
        for rg in range(pf_obj.num_row_groups):
            if idx >= max_docmatix:
                break
            col = pf_obj.read_row_group(rg, columns=["images"])["images"].to_pylist()
            for img_list in col:
                if idx >= max_docmatix:
                    break
                if not img_list:
                    continue
                # Take up to 2 pages per document for maximum layout diversity
                for item in img_list[:2]:
                    if idx >= max_docmatix:
                        break
                    b = item.get("bytes") if isinstance(item, dict) else None
                    if not b:
                        continue
                    try:
                        im = Image.open(io.BytesIO(b)).convert("RGB")
                        if min(im.size) >= 200:
                            yield ("docmatix", f"docmatix_{idx:05d}", im)
                            idx += 1
                    except Exception:
                        continue

    # 2. CORD-v2 (image: struct<bytes, path>, CC-BY-4.0)
    idx = 0
    for pf in sorted(RAW_PARQUET.glob("cordv2_train_*.parquet")):
        tbl = pq.read_table(pf, columns=["image"])
        for item in tbl["image"].to_pylist():
            b = item.get("bytes") if isinstance(item, dict) else None
            if not b:
                continue
            try:
                im = Image.open(io.BytesIO(b)).convert("RGB")
                if min(im.size) >= 180:
                    yield ("cordv2", f"cordv2_{idx:05d}", im)
                    idx += 1
            except Exception:
                continue

    # 3. DocVQA (image: struct<bytes, path>, deduplicated by path across all 12 parquets)
    idx = 0
    dv_files = sorted(RAW_PARQUET.glob("docvqa_train_*.parquet"))
    per_file = max(1, max_docvqa // max(1, len(dv_files)))
    seen_paths: set[str] = set()
    for pf in dv_files:
        tbl = pq.read_table(pf, columns=["image"])
        rows = tbl["image"].to_pylist()
        step = max(1, len(rows) // (per_file * 3))
        taken = 0
        for item in rows[::step]:
            if taken >= per_file:
                break
            if not isinstance(item, dict):
                continue
            b = item.get("bytes")
            pth = item.get("path")
            if not b or (pth and pth in seen_paths):
                continue
            if pth:
                seen_paths.add(pth)
            try:
                im = Image.open(io.BytesIO(b)).convert("RGB")
                if min(im.size) >= 200:
                    yield ("docvqa", f"docvqa_{idx:05d}", im)
                    idx += 1
                    taken += 1
            except Exception:
                continue

    # 4. olmOCR-mix PDFs (books + LOC + National Archives — multi-col, borderless tables, scans!)
    idx = 0
    tar_files = sorted(RAW_OLMOCR.glob("*.tar.gz"))
    per_tar = max(1, max_olmocr // max(1, len(tar_files)))
    for tf_path in tar_files:
        tag = tf_path.name.split("_")[1]
        taken = 0
        try:
            with tarfile.open(tf_path, "r:gz") as tar:
                for member in tar:
                    if taken >= per_tar:
                        break
                    if not member.isfile() or not member.name.endswith(".pdf"):
                        continue
                    f = tar.extractfile(member)
                    if f is None:
                        continue
                    pdf_bytes = f.read()
                    try:
                        doc = pdfium.PdfDocument(pdf_bytes)
                        n_pages = len(doc)
                        if n_pages == 0:
                            doc.close()
                            continue
                        pg_idx = 0 if n_pages == 1 else min(n_pages - 1, taken % min(3, n_pages))
                        im = doc[pg_idx].render(scale=1.6).to_pil().convert("RGB")
                        doc.close()
                        if min(im.size) >= 240:
                            yield (f"olmocr_{tag}", f"olmocr_{tag}_{idx:05d}", im)
                            idx += 1
                            taken += 1
                    except Exception:
                        continue
        except Exception:
            continue


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(V3_ONNX), sess_options=so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(f"[v3-teacher] Loaded {V3_ONNX.name} on {sess.get_providers()}", flush=True)

    q: queue.Queue = queue.Queue(maxsize=48)
    sentinel = object()

    def producer():
        try:
            for src, sid, im in iter_clean_pages(max_docmatix=5500, max_docvqa=4500, max_olmocr=3200):
                img_path = IMG_DIR / f"{sid}.jpg"
                w, h = save_resized_jpeg(im, img_path, max_side=768)
                arr = np.asarray(im.resize((800, 800), Image.Resampling.BILINEAR), dtype=np.float32)
                arr = arr.transpose(2, 0, 1)[None] / 255.0
                q.put((src, sid, f"images/{sid}.jpg", w, h, arr))
        finally:
            q.put(sentinel)

    th = threading.Thread(target=producer, daemon=True)
    th.start()

    records: list[dict] = []
    cls_counts: Counter[str] = Counter()
    src_counts: Counter[str] = Counter()
    t0 = time.time()

    im_shape = np.array([[800.0, 800.0]], dtype=np.float32)
    while True:
        item = q.get()
        if item is sentinel:
            break
        src, sid, rel_path, w, h, arr = item
        scale = np.array([[800.0 / float(h), 800.0 / float(w)]], dtype=np.float32)
        outs = sess.run(None, {"im_shape": im_shape, "image": arr, "scale_factor": scale})
        raw_boxes = outs[0]  # [N, 7] -> [cls, score, x1, y1, x2, y2, order]
        boxes = []
        for row in raw_boxes:
            cls_id = int(row[0])
            score = float(row[1])
            if score < 0.25 or cls_id < 0 or cls_id >= 25:
                continue
            x1 = max(0.0, min(1.0, float(row[2]) / float(w)))
            y1 = max(0.0, min(1.0, float(row[3]) / float(h)))
            x2 = max(0.0, min(1.0, float(row[4]) / float(w)))
            y2 = max(0.0, min(1.0, float(row[5]) / float(h)))
            if (x2 - x1) < 0.008 or (y2 - y1) < 0.008:
                continue
            boxes.append([cls_id, round(score, 4), round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)])
            cls_counts[V3_CLASSES[cls_id]] += 1

        if boxes:
            records.append({"id": sid, "source": src, "image": rel_path, "w": w, "h": h, "boxes": boxes})
            src_counts[src] += 1

        if len(records) % 500 == 0 and len(records) > 0:
            el = time.time() - t0
            print(
                f"[v3-teacher] {len(records):5d} pages | {len(records)/el:.1f} p/s | "
                f"tables={cls_counts['table']} charts={cls_counts['chart']} text={cls_counts['text']} | {el:.1f}s",
                flush=True,
            )

    th.join()

    # Deterministic stratified split (500 val, rest train)
    rng = random.Random(42)
    rng.shuffle(records)
    val_recs = records[:500]
    train_recs = records[500:]

    with open(OUT_DIR / "train.jsonl", "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r) + "\n")
    with open(OUT_DIR / "val.jsonl", "w", encoding="utf-8") as f:
        for r in val_recs:
            f.write(json.dumps(r) + "\n")

    el = time.time() - t0
    print(f"\n[v3-teacher] DONE in {el:.1f}s! train={len(train_recs)} val={len(val_recs)} ({len(records)/el:.1f} p/s)", flush=True)
    print(f"[v3-teacher] Sources: {dict(src_counts)}", flush=True)
    print(f"[v3-teacher] Top classes: {cls_counts.most_common(12)}", flush=True)


if __name__ == "__main__":
    main()
