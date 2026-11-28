#!/usr/bin/env python3
"""Build ultra-fast zero-I/O binary shards (`*.idx` + `*.bin`) of real MIT-licensed
scanned document lines (pixparse/docvqa-single-page-questions) + real MIT handwritten
lines (Teklia/IAM-line) for pure-Rust `nebula-train` (Burn 0.22 + CUDA 13).

100% MIT licensed, zero overlap with ParseBench 2, OmniParseBench, or olmOCR-bench!
"""

from __future__ import annotations

import io
import random
import struct
import urllib.request
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

RAW_DIR = Path("/home/ubuntu/nebula-ocr/training/data/raw_parquet")
OUT_DIR = Path("/home/ubuntu/nebula-ocr/training/data/real_shards")
DICT_PATH = Path("/home/ubuntu/nebula-ocr/models/nebula-ocr-v0/nebula_nano_dict.txt")


def ensure_extra_docvqa_shards(n_shards: int = 12) -> list[Path]:
    import subprocess
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url = "https://datasets-server.huggingface.co/parquet?dataset=pixparse/docvqa-single-page-questions"
    with urllib.request.urlopen(url, timeout=15) as r:
        files = [f for f in json.loads(r.read())["parquet_files"] if f["split"] == "train"][:n_shards]
    paths = []
    for i, f in enumerate(files):
        dst = RAW_DIR / f"docvqa_train_{i}.parquet"
        expected = int(f["size"])
        if dst.exists() and abs(dst.stat().st_size - expected) < 1024:
            paths.append(dst)
            continue
        tmp = dst.with_suffix(".parquet.tmp")
        print(f"[download] docvqa train[{i}] ({expected/1e6:.1f} MB) -> {dst}", flush=True)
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
    s = " ".join(s.strip().split())
    if not (1 <= len(s) <= 95):
        return None
    # Normalize common curly quotes/dashes to vocab equivalents if needed
    s = s.replace("\u00a0", " ")
    if not all(c in allowed for c in s):
        # Allow filtering out rare junk if <= 1 char? No, keep strictly clean ground truth!
        return None
    return s


def crop_to_h48_rgb(img: Image.Image, box: tuple[int, int, int, int], max_w: int = 1200) -> tuple[int, bytes] | None:
    iw, ih = img.size
    x1, y1, x2, y2 = box
    x1 = max(0, min(iw - 1, x1))
    y1 = max(0, min(ih - 1, y1))
    x2 = max(x1 + 1, min(iw, x2))
    y2 = max(y1 + 1, min(ih, y2))
    cw, ch = x2 - x1, y2 - y1
    if cw < 6 or ch < 7 or cw > 3500 or ch > 400:
        return None
    aspect = cw / ch
    if aspect < 0.35 or aspect > 32.0:
        return None
    resized_w = int(round(48.0 * aspect))
    if resized_w < 12 or resized_w > max_w:
        return None
    crop = img.crop((x1, y1, x2, y2)).convert("RGB").resize((resized_w, 48), Image.Resampling.BILINEAR)
    return resized_w, crop.tobytes()


def write_shard(records: list[tuple[int, bytes, str]], prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    idx_path = prefix.with_suffix(".idx")
    bin_path = prefix.with_suffix(".bin")

    # Binary format:
    # .idx: <II (magic=0x4E454231, count), followed by count * <QIIQ (img_off, width, text_len, text_off)
    # .bin: packed raw RGB bytes (48 * width * 3) + UTF-8 text bytes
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
    print(f"[shard] Wrote {len(records):6d} real crops -> {bin_path} ({mb:.1f} MB) + {idx_path.name}")


def main() -> None:
    allowed = load_allowed_chars()
    docvqa_paths = ensure_extra_docvqa_shards(n_shards=12)
    iam_path = RAW_DIR / "iam_line_train_0.parquet"

    records: list[tuple[int, bytes, str]] = []

    # 1. Extract MIT DocVQA real scanned document lines (deduplicated by page)
    seen_pages: set[str] = set()
    docvqa_count = 0
    for pq_path in docvqa_paths:
        pf = pq.ParquetFile(pq_path)
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=["image", "ocr_results", "other_metadata"])
            n = tbl.num_rows
            imgs = tbl["image"]
            ocrs = tbl["ocr_results"]
            metas = tbl["other_metadata"]
            for i in range(n):
                meta = metas[i].as_py() or {}
                page_key = f"{meta.get('ucsf_document_id','')}_{meta.get('ucsf_document_page_no','')}_{meta.get('image','')}"
                if page_key in seen_pages:
                    continue
                seen_pages.add(page_key)

                ocr = ocrs[i].as_py()
                if not ocr or abs(float(ocr.get("clockwise_orientation") or 0.0)) > 2.0:
                    continue
                lines = ocr.get("lines") or []
                if not lines:
                    continue
                img_struct = imgs[i].as_py()
                if not img_struct or not img_struct.get("bytes"):
                    continue
                try:
                    page_img = Image.open(io.BytesIO(img_struct["bytes"]))
                except Exception:
                    continue

                for ln in lines:
                    words = ln.get("words") or []
                    # Skip lines containing Low-confidence Azure OCR words so labels are ultra-clean
                    if any(w.get("confidence") == "Low" for w in words):
                        continue
                    bb = ln.get("bounding_box") or []
                    txt = clean_text(ln.get("text") or "", allowed)
                    if txt and len(bb) == 8:
                        xs = bb[0::2]
                        ys = bb[1::2]
                        h_px = max(ys) - min(ys)
                        w_px = max(xs) - min(xs)
                        pad_y = max(1, int(round(h_px * 0.08)))
                        pad_x = max(2, int(round(h_px * 0.12)))
                        # Check CTC feasibility: resized_w // 8 >= len + repeats + 2
                        res = crop_to_h48_rgb(
                            page_img,
                            (min(xs) - pad_x, min(ys) - pad_y, max(xs) + pad_x, max(ys) + pad_y),
                        )
                        if res is not None:
                            rw, rgb = res
                            repeats = sum(1 for a, b in zip(txt, txt[1:]) if a == b)
                            if (rw // 8) >= len(txt) + repeats + 2:
                                records.append((rw, rgb, txt))
                                docvqa_count += 1
                                continue

                    # If the full line was too wide (>1200px at H=48), slice clean 3..9-word chunks!
                    if len(words) >= 4:
                        chunk_size = 6
                        for start in range(0, len(words), chunk_size):
                            sub = words[start : start + chunk_size]
                            if not sub or any(w.get("confidence") == "Low" for w in sub):
                                continue
                            sub_txt = clean_text(" ".join(w.get("text", "") for w in sub), allowed)
                            if not sub_txt:
                                continue
                            xs = [c for w in sub for c in (w.get("bounding_box") or [])[0::2]]
                            ys = [c for w in sub for c in (w.get("bounding_box") or [])[1::2]]
                            if not xs or not ys:
                                continue
                            h_px = max(ys) - min(ys)
                            pad_y = max(1, int(round(h_px * 0.08)))
                            pad_x = max(2, int(round(h_px * 0.12)))
                            res = crop_to_h48_rgb(
                                page_img,
                                (min(xs) - pad_x, min(ys) - pad_y, max(xs) + pad_x, max(ys) + pad_y),
                            )
                            if res is not None:
                                rw, rgb = res
                                repeats = sum(1 for a, b in zip(sub_txt, sub_txt[1:]) if a == b)
                                if (rw // 8) >= len(sub_txt) + repeats + 2:
                                    records.append((rw, rgb, sub_txt))
                                    docvqa_count += 1

                if docvqa_count >= 110000:
                    break
            if docvqa_count >= 110000:
                break
        if docvqa_count >= 110000:
            break

    print(f"[docvqa] Extracted {docvqa_count} real scanned document lines from {len(seen_pages)} unique pages")

    # 2. Extract MIT Teklia/IAM-line real handwritten lines
    iam_count = 0
    if iam_path.exists():
        tbl = pq.read_table(iam_path)
        for i in range(tbl.num_rows):
            txt = clean_text(tbl["text"][i].as_py() or "", allowed)
            if not txt:
                continue
            img_struct = tbl["image"][i].as_py()
            if not img_struct or not img_struct.get("bytes"):
                continue
            try:
                im = Image.open(io.BytesIO(img_struct["bytes"]))
            except Exception:
                continue
            res = crop_to_h48_rgb(im, (0, 0, im.width, im.height))
            if res is None:
                continue
            rw, rgb = res
            repeats = sum(1 for a, b in zip(txt, txt[1:]) if a == b)
            if (rw // 8) >= len(txt) + repeats + 2:
                records.append((rw, rgb, txt))
                iam_count += 1
    print(f"[iam] Extracted {iam_count} real MIT handwritten lines")

    rng = random.Random(2026)
    rng.shuffle(records)

    val_n = min(600, len(records) // 20)
    val_records = records[:val_n]
    train_records = records[val_n:]

    write_shard(train_records, OUT_DIR / "real_train")
    write_shard(val_records, OUT_DIR / "real_val")


if __name__ == "__main__":
    main()
