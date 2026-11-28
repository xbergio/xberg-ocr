#!/usr/bin/env python3
"""Fast multi-process CPU extractor for HuggingFaceM4/Docmatix (MIT, already downloaded)
using 8 parallel workers (`intra_threads=2`) so it runs at 0 MiB VRAM alongside GPU training!
Produces `/home/ubuntu/nebula-ocr/training/data/real_shards/docmatix_train.{idx,bin}`.
"""

from __future__ import annotations

import io
import multiprocessing as mp
import random
import struct
import time
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

RAW_DIR = Path("/home/ubuntu/nebula-ocr/training/data/raw_parquet")
OUT_PREFIX = Path("/home/ubuntu/nebula-ocr/training/data/real_shards/docmatix_train")
DICT_PATH = Path("/home/ubuntu/nebula-ocr/models/nebula-ocr-v0/nebula_nano_dict.txt")
MODEL_DIR = Path("/home/ubuntu/nebula-ocr/models/nebula-ocr-v0")

_TEACHER = None
_ALLOWED = None


def _init_worker() -> None:
    global _TEACHER, _ALLOWED
    import nebula_ocr
    _ALLOWED = set(DICT_PATH.read_text(encoding="utf-8").splitlines()) | {" "}
    # Use Apache-2.0 PP-OCRv6_small teacher (2 threads per worker x 8 workers = 16 threads, 0 VRAM)
    _TEACHER = nebula_ocr.NebulaOcr(
        model_dir=str(MODEL_DIR), variant="small", device="cpu", intra_threads=2
    )


def _clean(s: str) -> str | None:
    s = " ".join(s.strip().split()).replace("\u00a0", " ")
    if not (1 <= len(s) <= 110):
        return None
    if not all(c in _ALLOWED for c in s):
        return None
    return s


def _process_page(raw_bytes: bytes) -> list[tuple[int, bytes, str]]:
    out = []
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        iw, ih = img.size
        if min(iw, ih) < 400 or max(iw, ih) > 4500:
            return out
        regions = _TEACHER.recognize_page(raw_bytes, lang="en")
    except Exception:
        return out

    for reg in regions:
        if reg.confidence < 0.90:
            continue
        text = _clean(reg.text)
        if not text:
            continue
        x1, y1, x2, y2 = reg.bbox
        ix1 = max(0, min(iw - 1, int(round(x1)) - 1))
        iy1 = max(0, min(ih - 1, int(round(y1)) - 1))
        ix2 = max(ix1 + 1, min(iw, int(round(x2)) + 1))
        iy2 = max(iy1 + 1, min(ih, int(round(y2)) + 1))
        cw, ch = ix2 - ix1, iy2 - iy1
        if cw < 6 or ch < 7 or cw > 3500 or ch > 450:
            continue
        aspect = cw / ch
        if aspect < 0.30 or aspect > 34.0:
            continue
        rw = int(round(48.0 * aspect))
        if rw < 12 or rw > 1240:
            continue
        crop = img.crop((ix1, iy1, ix2, iy2)).convert("RGB").resize((rw, 48), Image.Resampling.BILINEAR)
        out.append((rw, crop.tobytes(), text))
    return out


def iter_docmatix_pages(max_pages: int = 1200):
    count = 0
    for idx in range(3):
        p = RAW_DIR / f"docmatix_train_{idx}.parquet"
        if not p.exists():
            continue
        pf = pq.ParquetFile(p)
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=["images"])
            col = tbl["images"]
            for i in range(tbl.num_rows):
                img_list = col[i].as_py() or []
                for img_s in img_list[:2]:
                    raw = img_s.get("bytes") if isinstance(img_s, dict) else None
                    if not raw:
                        continue
                    yield raw
                    count += 1
                    if count >= max_pages:
                        return


def main() -> None:
    t0 = time.perf_counter()
    records: list[tuple[int, bytes, str]] = []
    pages_done = 0
    max_pages = 1200

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=8, initializer=_init_worker) as pool:
        for res in pool.imap_unordered(_process_page, iter_docmatix_pages(max_pages), chunksize=4):
            pages_done += 1
            if res:
                records.extend(res)
            if pages_done % 100 == 0 or pages_done == max_pages:
                dt = time.perf_counter() - t0
                print(
                    f"[docmatix-mp8] pages={pages_done}/{max_pages} | crops={len(records)} | {pages_done/dt:.2f} pages/s",
                    flush=True,
                )

    random.Random(2027).shuffle(records)
    OUT_PREFIX.parent.mkdir(parents=True, exist_ok=True)
    idx_path = OUT_PREFIX.with_suffix(".idx")
    bin_path = OUT_PREFIX.with_suffix(".bin")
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
    print(f"[shard] Wrote {len(records):6d} Docmatix modern PDF crops -> {bin_path} ({mb:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
