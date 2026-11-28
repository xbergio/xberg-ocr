#!/usr/bin/env python3
"""Build a commercial-safe (ODC-BY) 1800s-1950s archival scan & historical book crop shard
(`olmocr_archival_train.{idx,bin}`) from `allenai/olmOCR-mix-1025` (train split only —
100% disjoint from olmOCR-bench, ParseBench 2, and OmniParseBench).

Covers:
  - `01_books_train_00000.tar.gz`: scanned historical books & dense serif typography
  - `02_loc_transcripts_train_00000.tar.gz`: Library of Congress historical letters & documents
  - `03_national_archives_train_00000.tar.gz`: U.S. National Archives degraded memos, stamps, bleed-through
"""

from __future__ import annotations

import io
import multiprocessing as mp
import random
import struct
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from PIL import Image

RAW_DIR = Path("/home/ubuntu/nebula-ocr/training/data/raw_olmocr_mix")
OUT_PREFIX = Path("/home/ubuntu/nebula-ocr/training/data/real_shards/olmocr_archival_train")
DICT_PATH = Path("/home/ubuntu/nebula-ocr/models/nebula-ocr-v0/nebula_nano_dict.txt")
MODEL_DIR = Path("/home/ubuntu/nebula-ocr/models/nebula-ocr-v0")

TARBALLS = [
    ("01_books_train_00000.tar.gz", 350),
    ("02_loc_transcripts_train_00000.tar.gz", 250),
    ("03_national_archives_train_00000.tar.gz", 300),
]

_TEACHER = None
_ALLOWED = None


def _init_worker() -> None:
    global _TEACHER, _ALLOWED
    import nebula_ocr
    _ALLOWED = set(DICT_PATH.read_text(encoding="utf-8").splitlines()) | {" "}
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


def _process_pdf_bytes(pdf_bytes: bytes) -> list[tuple[int, bytes, str]]:
    out = []
    try:
        with tempfile.TemporaryDirectory() as td:
            pdf_p = Path(td) / "p.pdf"
            pdf_p.write_bytes(pdf_bytes)
            subprocess.run(
                ["pdftoppm", "-png", "-r", "150", "-f", "1", "-l", "1", str(pdf_p), str(Path(td) / "pg")],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            pngs = sorted(Path(td).glob("pg*.png"))
            if not pngs:
                return out
            raw_bytes = pngs[0].read_bytes()
    except Exception:
        return out

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        iw, ih = img.size
        if min(iw, ih) < 350 or max(iw, ih) > 4500:
            return out
        regions = _TEACHER.recognize_page(raw_bytes, lang="en")
    except Exception:
        return out

    for reg in regions:
        if reg.confidence < 0.88:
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


def ensure_tarball(name: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dst = RAW_DIR / name
    if dst.exists() and dst.stat().st_size > 100_000_000:
        return dst
    tmp = dst.with_suffix(".tmp")
    url = f"https://huggingface.co/datasets/allenai/olmOCR-mix-1025/resolve/main/pdf_tarballs/{name}"
    print(f"[download] {name} ...", flush=True)
    subprocess.run(
        ["curl", "-fSL", "--retry", "4", "--retry-delay", "2", "-C", "-", "-o", str(tmp), url],
        check=True,
    )
    tmp.replace(dst)
    return dst


def iter_archival_pdfs():
    for name, limit in TARBALLS:
        tb = ensure_tarball(name)
        yielded = 0
        with tarfile.open(tb, "r:gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.lower().endswith(".pdf"):
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                yield f.read()
                yielded += 1
                if yielded >= limit:
                    break
        print(f"[olmocr-mix] Queued {yielded} archival PDFs from {name}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    total_target = sum(lim for _, lim in TARBALLS)
    records: list[tuple[int, bytes, str]] = []
    pages_done = 0

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=8, initializer=_init_worker) as pool:
        for res in pool.imap_unordered(_process_pdf_bytes, iter_archival_pdfs(), chunksize=4):
            pages_done += 1
            if res:
                records.extend(res)
            if pages_done % 100 == 0 or pages_done == total_target:
                dt = time.perf_counter() - t0
                print(
                    f"[olmocr-mix-mp8] pages={pages_done}/{total_target} | crops={len(records)} | {pages_done/dt:.2f} pages/s",
                    flush=True,
                )

    random.Random(2028).shuffle(records)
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
    print(
        f"[shard] Wrote {len(records):6d} olmOCR archival crops -> {bin_path} ({mb:.1f} MB) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
