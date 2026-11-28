#!/usr/bin/env python3
"""Run OmniParseBench with LiteParse(ocr_backend="nebula-ocr") in-process.

Logs pages/sec (GPU or 16-thread CPU), peak VRAM, and grades predictions with
the official ``omni_parse_bench`` ``UnitTests`` scorer.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, ClassVar

from liteparse import LiteParse
from omni_parse_bench import benchmark, markdown
from omni_parse_bench.harness import contract
from omni_parse_bench.harness.adapter import Parser
from PIL import Image

DEFAULT_MODEL_DIR = str(Path.home() / "nebula-ocr" / "models" / "nebula-ocr-v0")
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "omniparsebench" / "data"

SUPPORTS = frozenset({"html", "blocks"})

# Map LiteParse LayoutBlock.kind -> OmniParseBench canonical views.LABELS
LITEPARSE_TO_OPB_LABEL: dict[str, str] = {
    "heading": "heading",
    "paragraph": "text",
    "list_item": "list",
    "table": "table",
    "merged_table": "table",
    "grid_fallback": "table",
    "figure": "figure",
    "code": "code",
    "page_header": "page_furniture",
    "page_footer": "page_furniture",
}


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


class _RuntimeStats:
    def __init__(self) -> None:
        self.pages = 0
        self.parse_seconds = 0.0
        self.peak_vram_mib = 0


_GLOBAL_PARSER: LiteParse | None = None
_GLOBAL_STATS = _RuntimeStats()


def _get_parser(ocr_backend: str, dpi: int) -> LiteParse:
    global _GLOBAL_PARSER
    if _GLOBAL_PARSER is None:
        _GLOBAL_PARSER = LiteParse(
            ocr_enabled=True,
            ocr_backend=ocr_backend,
            dpi=dpi,
            output_format="markdown",
            keep_headers_footers=True,
            extract_blocks=True,
            extract_links=False,
        )
    return _GLOBAL_PARSER


def _block_text(block: Any) -> str:
    if getattr(block, "text", None):
        return str(block.text)
    if block.kind in {"table", "merged_table", "grid_fallback"}:
        rows = []
        if getattr(block, "header", None):
            rows.append(block.header)
        if getattr(block, "rows", None):
            rows.extend(block.rows)
        return "\n".join(" | ".join(c.text for c in row) for row in rows)
    if block.kind == "code" and getattr(block, "lines", None):
        return "\n".join(block.lines)
    return ""


@dataclasses.dataclass(frozen=True)
class LiteParseNebulaOcr(Parser):
    """In-process LiteParse + nebula-ocr adapter for OmniParseBench."""

    ocr_backend: str = "nebula-ocr"
    dpi: int = 250

    name: ClassVar[str] = "liteparse_nebula_ocr"
    SUPPORTS: ClassVar[frozenset[str]] = SUPPORTS
    workers: ClassVar[int] = 1

    def requests(self, wants: frozenset[str]) -> list[contract.Request]:
        return [contract.Request(wants & SUPPORTS, {"ocr_backend": self.ocr_backend, "dpi": self.dpi})]

    def send(self, page: Path, request: contract.Request, *, timeout: float) -> contract.Call:
        parser = _get_parser(self.ocr_backend, self.dpi)
        target = page
        tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        try:
            if page.suffix.lower() != ".pdf":
                tmp_dir = tempfile.TemporaryDirectory()
                tmp_pdf = Path(tmp_dir.name) / "page.pdf"
                with Image.open(page) as im:
                    im.convert("RGB").save(tmp_pdf, "PDF", resolution=float(self.dpi))
                target = tmp_pdf

            t0 = time.perf_counter()
            res = parser.parse(str(target))
            dt = time.perf_counter() - t0

            _GLOBAL_STATS.parse_seconds += dt
            _GLOBAL_STATS.pages += max(1, len(res.pages))
            _GLOBAL_STATS.peak_vram_mib = max(_GLOBAL_STATS.peak_vram_mib, _gpu_vram_mib())

            md_parts = []
            blocks_out = []
            for p in res.pages:
                md_parts.append(p.markdown or p.text or "")
                w = float(p.width or 0.0)
                h = float(p.height or 0.0)
                if w > 0 and h > 0 and p.blocks:
                    for b in p.blocks:
                        lbl = LITEPARSE_TO_OPB_LABEL.get(b.kind)
                        if lbl is None or b.bbox is None:
                            continue
                        x0 = max(0.0, min(1.0, b.bbox.x / w))
                        y0 = max(0.0, min(1.0, b.bbox.y / h))
                        x1 = max(0.0, min(1.0, (b.bbox.x + b.bbox.width) / w))
                        y1 = max(0.0, min(1.0, (b.bbox.y + b.bbox.height) / h))
                        if x1 > x0 and y1 > y0:
                            blocks_out.append(
                                {
                                    "label": lbl,
                                    "bbox": [x0, y0, x1, y1],
                                    "text": _block_text(b),
                                }
                            )
            return contract.Call(
                {"markdown": "\n\n".join(md_parts), "blocks": blocks_out},
                cost=contract.Cost(usd=0.0),
            )
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()

    def parse(self, raw: dict[str, Any], request: contract.Request) -> tuple[dict[str, Any], dict[str, Any]]:
        outputs: dict[str, Any] = {}
        if "html" in request.outputs:
            outputs["html"] = markdown.to_html(raw.get("markdown", "") or "")
        if "blocks" in request.outputs:
            outputs["blocks"] = raw.get("blocks", [])
        return outputs, {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OmniParseBench with in-process LiteParse + nebula-ocr")
    parser.add_argument("--variant", choices=["small", "tiny", "nano"], default="small")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--sample", type=int, default=20, help="Stratified sample pages (0 = full)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--unclip-ratio", type=float, default=1.3)
    args = parser.parse_args()

    os.environ["NEBULA_OCR_MODEL_DIR"] = args.model_dir
    os.environ["NEBULA_OCR_DEVICE"] = args.device
    os.environ["NEBULA_OCR_VARIANT"] = args.variant
    os.environ["NEBULA_OCR_INTRA_THREADS"] = str(args.threads)
    os.environ["NEBULA_OCR_UNCLIP_RATIO"] = str(args.unclip_ratio)

    ocr_backend = f"nebula-ocr-{args.variant}"
    out_root = args.out_dir or (
        Path(__file__).resolve().parent / "omniparsebench" / "runs" / f"opb_{args.variant}_{args.device}_n{args.sample}"
    )
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    # Warmup session on first PDF before timed run
    lp = _get_parser(ocr_backend, 250)
    first_pdf = next((args.dataset / "pages").glob("*.pdf"))
    _ = lp.parse(str(first_pdf))
    _GLOBAL_STATS.pages = 0
    _GLOBAL_STATS.parse_seconds = 0.0
    _GLOBAL_STATS.peak_vram_mib = _gpu_vram_mib()

    bench = benchmark.default(args.dataset)
    system = LiteParseNebulaOcr(ocr_backend=ocr_backend, dpi=250)

    t0 = time.perf_counter()
    grade_kwargs: dict[str, Any] = {"workers": 1}
    if args.sample > 0:
        grade_kwargs["sample"] = args.sample
    grading = bench.run(system, out=out_root, **grade_kwargs)
    wall_s = time.perf_counter() - t0

    pages = max(1, _GLOBAL_STATS.pages)
    pages_per_sec = pages / max(1e-6, _GLOBAL_STATS.parse_seconds)

    summary = {
        "benchmark": "OmniParseBench",
        "variant": f"nebula-ocr-v0-{args.variant}",
        "device": args.device,
        "threads": args.threads if args.device == "cpu" else None,
        "pages": pages,
        "parse_seconds": round(_GLOBAL_STATS.parse_seconds, 3),
        "wall_seconds": round(wall_s, 3),
        "pages_per_sec": round(pages_per_sec, 3),
        "peak_vram_mib": _GLOBAL_STATS.peak_vram_mib,
        "grading": grading,
    }
    (out_root / "nebula_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("=== OmniParseBench Run Summary ===")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
