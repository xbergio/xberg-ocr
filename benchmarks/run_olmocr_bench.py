#!/usr/bin/env python3
"""Run olmOCR-bench with LiteParse(ocr_backend="nebula-ocr") in-process.

Stages either a deterministic stratified subset (--sample 20) or the full
olmOCR-bench dataset, parses every PDF in-process via LiteParse + nebula-ocr,
logs pages/sec (GPU or 16-thread CPU) and peak VRAM, and invokes
``python -m olmocr.bench.benchmark``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from liteparse import LiteParse

DEFAULT_MODEL_DIR = str(Path.home() / "nebula-ocr" / "models" / "nebula-ocr-v0")
DEFAULT_BENCH_DATA = (
    Path(__file__).resolve().parent / "olmocr" / "olmocr" / "bench" / "bench_data" / "bench_data"
)


def _gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        my_pid = str(os.getpid())
        total = 0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0] == my_pid:
                total += int(parts[1])
        return total
    except Exception:
        return 0


def stage_subset(bench_data: Path, eval_dir: Path, sample_size: int) -> list[str]:
    """Deterministically pick sample_size unique PDFs stratified across jsonl categories."""
    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    (eval_dir / "pdfs").mkdir(parents=True)

    jsonl_files = sorted(bench_data.glob("*.jsonl"))
    cat_pdfs: dict[Path, list[str]] = {}
    cat_rows: dict[Path, dict[str, list[str]]] = {}

    for jf in jsonl_files:
        rows_by_pdf: dict[str, list[str]] = defaultdict(list)
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                pdf_rel = obj["pdf"]
                if (bench_data / "pdfs" / pdf_rel).exists():
                    rows_by_pdf[pdf_rel].append(line)
        if rows_by_pdf:
            cat_pdfs[jf] = sorted(rows_by_pdf.keys())
            cat_rows[jf] = rows_by_pdf

    selected_pdfs: list[str] = []
    seen: set[str] = set()
    idx = 0
    while len(selected_pdfs) < sample_size:
        added = False
        for jf in jsonl_files:
            pdfs = cat_pdfs.get(jf, [])
            if idx < len(pdfs) and len(selected_pdfs) < sample_size:
                p = pdfs[idx]
                if p not in seen:
                    seen.add(p)
                    selected_pdfs.append(p)
                    added = True
        if not added:
            break
        idx += 1

    # Symlink selected PDFs
    for pdf_rel in selected_pdfs:
        src = (bench_data / "pdfs" / pdf_rel).resolve()
        dst = eval_dir / "pdfs" / pdf_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src, dst)

    # Write filtered jsonl files matching only selected PDFs
    for jf in jsonl_files:
        matched_lines: list[str] = []
        for pdf_rel in selected_pdfs:
            matched_lines.extend(cat_rows.get(jf, {}).get(pdf_rel, []))
        if matched_lines:
            (eval_dir / jf.name).write_text("\n".join(matched_lines) + "\n", encoding="utf-8")

    return selected_pdfs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run olmOCR-bench with in-process LiteParse + nebula-ocr")
    parser.add_argument("--variant", choices=["small", "tiny", "nano"], default="small")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--sample", type=int, default=20, help="Stratified sample PDFs (0 = full)")
    parser.add_argument("--bench-data", type=Path, default=DEFAULT_BENCH_DATA)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--unclip-ratio", type=float, default=1.3)
    args = parser.parse_args()

    os.environ["NEBULA_OCR_MODEL_DIR"] = args.model_dir
    os.environ["NEBULA_OCR_DEVICE"] = args.device
    os.environ["NEBULA_OCR_VARIANT"] = args.variant
    os.environ["NEBULA_OCR_INTRA_THREADS"] = str(args.threads)
    os.environ["NEBULA_OCR_UNCLIP_RATIO"] = str(args.unclip_ratio)

    candidate_name = f"nebula_ocr_{args.variant}_{args.device}"
    out_dir = args.out_dir or (
        Path(__file__).resolve().parent / "olmocr" / "runs" / f"olmocr_{args.variant}_{args.device}_n{args.sample}"
    )

    if args.sample > 0:
        eval_dir = out_dir / "bench_subset"
        pdf_rels = stage_subset(args.bench_data, eval_dir, args.sample)
        print(f"[olmOCR-bench] Staged {len(pdf_rels)} stratified PDFs into {eval_dir}")
    else:
        eval_dir = args.bench_data
        pdf_rels = sorted(
            str(p.relative_to(eval_dir / "pdfs")) for p in (eval_dir / "pdfs").rglob("*.pdf")
        )

    cand_dir = eval_dir / candidate_name
    if cand_dir.exists():
        shutil.rmtree(cand_dir)
    cand_dir.mkdir(parents=True)

    lp = LiteParse(
        ocr_enabled=True,
        ocr_backend=f"nebula-ocr-{args.variant}",
        dpi=250,
        output_format="markdown",
        keep_headers_footers=False,
        extract_links=False,
    )

    # Warmup on first PDF (excluded from timed throughput)
    first_pdf = eval_dir / "pdfs" / pdf_rels[0]
    _ = lp.parse(str(first_pdf))
    peak_vram = _gpu_vram_mib()

    total_pages = 0
    parse_seconds = 0.0
    t_wall0 = time.perf_counter()

    for pdf_rel in pdf_rels:
        pdf_path = eval_dir / "pdfs" / pdf_rel
        t0 = time.perf_counter()
        res = lp.parse(str(pdf_path))
        parse_seconds += time.perf_counter() - t0
        peak_vram = max(peak_vram, _gpu_vram_mib())

        rel_no_ext = os.path.splitext(pdf_rel)[0]
        for idx, page in enumerate(res.pages):
            page_num = page.page_num if page.page_num > 0 else (idx + 1)
            md_path = cand_dir / f"{rel_no_ext}_pg{page_num}_repeat1.md"
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(page.markdown or page.text or "", encoding="utf-8")
            total_pages += 1

    wall_s = time.perf_counter() - t_wall0
    pages_per_sec = total_pages / max(1e-6, parse_seconds)

    # Run official olmocr.bench.benchmark scorer
    cmd = [
        sys.executable,
        "-m",
        "olmocr.bench.benchmark",
        "--dir",
        str(eval_dir),
        "--candidate",
        candidate_name,
    ]
    print(f"[olmOCR-bench] Running scorer: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)

    summary = {
        "benchmark": "olmOCR-bench",
        "variant": f"nebula-ocr-v0-{args.variant}",
        "device": args.device,
        "threads": args.threads if args.device == "cpu" else None,
        "pages": total_pages,
        "parse_seconds": round(parse_seconds, 3),
        "wall_seconds": round(wall_s, 3),
        "pages_per_sec": round(pages_per_sec, 3),
        "peak_vram_mib": peak_vram,
        "scorer_returncode": proc.returncode,
        "scorer_stdout": proc.stdout,
    }
    (out_dir / "nebula_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== olmOCR-bench Run Summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "scorer_stdout"}, indent=2))


if __name__ == "__main__":
    main()
