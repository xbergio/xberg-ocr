#!/usr/bin/env python3
"""Custom ParseBench-2 in-process runner & pipeline registration for nebula-ocr.

Registers:
  - Provider: ``liteparse_nebula`` (in-process Python ``LiteParse``, zero HTTP server)
  - Pipelines:
      * ``liteparse_nebula_ocr`` (default / small)
      * ``liteparse_nebula_ocr_small``
      * ``liteparse_nebula_ocr_tiny``

Can be imported as a parse-bench extension module OR executed directly to run
inference + official ParseBench-2 evaluation (subset or full dataset).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from liteparse import LiteParse
from parse_bench.evaluation.runner import EvaluationRunner
from parse_bench.extensions import register_pipeline, register_provider
from parse_bench.inference.providers.base import Provider, ProviderPermanentError
from parse_bench.inference.providers.parse.liteparse import (
    _BLOCK_KIND_TO_LABEL,
    LiteParseProvider,
)
from parse_bench.inference.runner import InferenceRunner
from parse_bench.schemas.parse_output import (
    LayoutItemIR,
    LayoutSegmentIR,
    PageIR,
    ParseLayoutPageIR,
    ParseOutput,
)
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import (
    InferenceRequest,
    InferenceResult,
    RawInferenceResult,
)
from parse_bench.schemas.product import ProductType
from parse_bench.test_cases.loader import load_test_cases

DEFAULT_MODEL_DIR = str(Path.home() / "nebula-ocr" / "models" / "nebula-ocr-v0")
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data_parsebench-2"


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


def _block_to_dict(block: Any) -> dict[str, Any]:
    bbox = None
    if getattr(block, "bbox", None) is not None:
        bbox = {
            "x": block.bbox.x,
            "y": block.bbox.y,
            "width": block.bbox.width,
            "height": block.bbox.height,
        }
    d: dict[str, Any] = {"kind": block.kind, "bbox": bbox}
    if getattr(block, "text", None) is not None:
        d["text"] = block.text
    if getattr(block, "lines", None) is not None:
        d["lines"] = list(block.lines)
    if getattr(block, "header", None) is not None:
        d["header"] = [{"text": c.text} for c in block.header]
    if getattr(block, "rows", None) is not None:
        d["rows"] = [[{"text": c.text} for c in row] for row in block.rows]
    return d


def _block_text(block: dict[str, Any]) -> str:
    text = block.get("text")
    if isinstance(text, str) and text:
        return text
    if block.get("kind") in {"table", "merged_table", "grid_fallback"}:
        rows = []
        header = block.get("header")
        if isinstance(header, list):
            rows.append(header)
        rows.extend(r for r in (block.get("rows") or []) if isinstance(r, list))
        return "\n".join(
            " | ".join(str(c.get("text", "") if isinstance(c, dict) else c) for c in row)
            for row in rows
        )
    if block.get("kind") == "code":
        lines = block.get("lines")
        if isinstance(lines, list):
            return "\n".join(str(line) for line in lines)
    return ""


def _build_layout_pages(pages_raw: list[dict[str, Any]]) -> list[ParseLayoutPageIR]:
    layout_pages: list[ParseLayoutPageIR] = []
    for page_data in pages_raw:
        blocks = page_data.get("blocks") or []
        width = page_data.get("width")
        height = page_data.get("height")
        if not blocks or not width or not height or width <= 0 or height <= 0:
            continue
        items: list[LayoutItemIR] = []
        for block in blocks:
            label = _BLOCK_KIND_TO_LABEL.get(str(block.get("kind", "")))
            bbox = block.get("bbox")
            if label is None or not isinstance(bbox, dict):
                continue
            x = float(bbox["x"]) / width
            y = float(bbox["y"]) / height
            w = float(bbox["width"]) / width
            h = float(bbox["height"]) / height
            if w <= 0 or h <= 0:
                continue
            seg = LayoutSegmentIR(x=x, y=y, w=w, h=h, confidence=1.0, label=label)
            text = _block_text(block)
            items.append(
                LayoutItemIR(type=label, value=text, md=text, bbox=seg, layout_segments=[seg])
            )
        if items:
            layout_pages.append(
                ParseLayoutPageIR(
                    page_number=int(page_data.get("page_index", 0)) + 1,
                    width=float(width),
                    height=float(height),
                    md=page_data.get("text", "") or "",
                    items=items,
                )
            )
    return layout_pages


@register_provider("liteparse_nebula")
class LiteParseNebulaProvider(Provider):
    """In-process LiteParse provider stitched directly to nebula-ocr-core via PyO3 FFI."""

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        os.environ.setdefault("NEBULA_OCR_MODEL_DIR", DEFAULT_MODEL_DIR)
        self._ocr_backend = self.base_config.get("ocr_backend", "nebula-ocr")
        self._output_format = self.base_config.get("output_format", "markdown")
        self._dpi = int(self.base_config.get("dpi", 250))
        self._keep_headers_footers = bool(self.base_config.get("keep_headers_footers", True))
        self._extract_blocks = bool(self.base_config.get("extract_blocks", True))
        self._parser = LiteParse(
            ocr_enabled=True,
            ocr_backend=self._ocr_backend,
            dpi=self._dpi,
            output_format=self._output_format,
            keep_headers_footers=self._keep_headers_footers,
            extract_blocks=self._extract_blocks,
            extract_links=False,
        )
        self.pages_processed = 0
        self.parse_seconds = 0.0
        self.peak_vram_mib = 0

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.PARSE:
            raise ProviderPermanentError(f"Unsupported product type: {request.product_type}")
        pdf_path = Path(request.source_file_path)
        if not pdf_path.exists():
            raise ProviderPermanentError(f"File not found: {pdf_path}")

        started_at = datetime.now()
        t0 = time.perf_counter()
        try:
            res = self._parser.parse(str(pdf_path))
            elapsed = time.perf_counter() - t0
            self.parse_seconds += elapsed
            self.pages_processed += max(1, len(res.pages))
            self.peak_vram_mib = max(self.peak_vram_mib, _gpu_vram_mib())

            pages = []
            md_parts = []
            for idx, page in enumerate(res.pages):
                md = page.markdown or page.text or ""
                md_parts.append(md)
                pages.append(
                    {
                        "page_index": (page.page_num - 1) if page.page_num > 0 else idx,
                        "text": md,
                        "width": page.width,
                        "height": page.height,
                        "blocks": [_block_to_dict(b) for b in (page.blocks or [])],
                    }
                )
            full_text = "\n\n".join(md_parts)
            completed_at = datetime.now()
            return RawInferenceResult(
                request=request,
                pipeline=pipeline,
                pipeline_name=pipeline.pipeline_name,
                product_type=request.product_type,
                raw_output={
                    "pages": pages,
                    "num_pages": len(pages),
                    "text": full_text,
                    "output_format": self._output_format,
                },
                started_at=started_at,
                completed_at=completed_at,
                latency_in_ms=int(elapsed * 1000),
            )
        except Exception as e:
            raise ProviderPermanentError(f"LiteParse(nebula-ocr) failed on {pdf_path}: {e}") from e

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        convert_tables = self._output_format == "markdown"
        pages: list[PageIR] = []
        page_texts: list[str] = []
        for page_data in raw_result.raw_output.get("pages", []):
            text = page_data.get("text", "") or ""
            if convert_tables:
                text = LiteParseProvider._convert_md_tables_to_html(text)
            pages.append(PageIR(page_index=page_data.get("page_index", 0), markdown=text))
            page_texts.append(text)

        full_text = raw_result.raw_output.get("text") or "\n\n".join(page_texts)
        if convert_tables and full_text:
            full_text = LiteParseProvider._convert_md_tables_to_html(full_text)

        output = ParseOutput(
            task_type="parse",
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            pages=pages,
            layout_pages=_build_layout_pages(raw_result.raw_output.get("pages", [])),
            markdown=full_text,
        )
        return InferenceResult(
            request=raw_result.request,
            pipeline_name=raw_result.pipeline_name,
            product_type=raw_result.product_type,
            raw_output=raw_result.raw_output,
            output=output,
            started_at=raw_result.started_at,
            completed_at=raw_result.completed_at,
            latency_in_ms=raw_result.latency_in_ms,
        )


def register_nebula_pipelines() -> None:
    for name, backend in [
        ("liteparse_nebula_ocr", "nebula-ocr"),
        ("liteparse_nebula_ocr_small", "nebula-ocr-small"),
        ("liteparse_nebula_ocr_tiny", "nebula-ocr-tiny"),
    ]:
        register_pipeline(
            PipelineSpec(
                pipeline_name=name,
                provider_name="liteparse_nebula",
                product_type=ProductType.PARSE,
                config={
                    "output_format": "markdown",
                    "ocr_enabled": True,
                    "ocr_backend": backend,
                    "keep_headers_footers": True,
                    "extract_blocks": True,
                    "dpi": 250,
                },
            )
        )


register_nebula_pipelines()


def stage_stratified_subset(data_dir: Path, subset_dir: Path, sample_size: int) -> list[Path]:
    """Create a deterministic stratified subset across ParseBench-2 categories."""
    if subset_dir.exists():
        shutil.rmtree(subset_dir)
    subset_dir.mkdir(parents=True)

    categories = sorted(
        d.name for d in data_dir.iterdir()
        if d.is_dir() and not d.name.startswith((".", "_"))
        and any(d.glob("*.test.json"))
    )
    by_cat: dict[str, list[Path]] = {}
    for cat in categories:
        pdfs = sorted(
            p for p in (data_dir / cat).glob("*.pdf")
            if p.with_suffix(".test.json").exists()
        )
        if pdfs:
            by_cat[cat] = pdfs

    selected: list[tuple[str, Path]] = []
    idx = 0
    while len(selected) < sample_size:
        added_any = False
        for cat in sorted(by_cat):
            if idx < len(by_cat[cat]) and len(selected) < sample_size:
                selected.append((cat, by_cat[cat][idx]))
                added_any = True
        if not added_any:
            break
        idx += 1

    staged_pdfs: list[Path] = []
    for cat, pdf_path in selected:
        cat_out = subset_dir / cat
        cat_out.mkdir(parents=True, exist_ok=True)
        for suffix in (".pdf", ".test.json", ".md"):
            src = pdf_path.with_suffix(suffix)
            if src.exists():
                dst = cat_out / src.name
                os.symlink(src.resolve(), dst)
        staged_pdfs.append(cat_out / pdf_path.name)
    return staged_pdfs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ParseBench-2 with in-process LiteParse + nebula-ocr")
    parser.add_argument("--variant", choices=["small", "tiny", "nano"], default="small")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--threads", type=int, default=16, help="CPU intra-op threads when --device cpu")
    parser.add_argument("--sample", type=int, default=20, help="Number of pages (0 = full dataset)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--unclip-ratio", type=float, default=1.3)
    args = parser.parse_args()

    os.environ["NEBULA_OCR_MODEL_DIR"] = args.model_dir
    os.environ["NEBULA_OCR_DEVICE"] = args.device
    os.environ["NEBULA_OCR_VARIANT"] = args.variant
    os.environ["NEBULA_OCR_INTRA_THREADS"] = str(args.threads)
    os.environ["NEBULA_OCR_UNCLIP_RATIO"] = str(args.unclip_ratio)

    pipeline_name = f"liteparse_nebula_ocr_{args.variant}"
    out_dir = args.out_dir or (
        Path(__file__).resolve().parent / "runs" / f"pb2_{args.variant}_{args.device}_n{args.sample}"
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    eval_data_dir = args.data_dir
    if args.sample > 0:
        eval_data_dir = out_dir / "_subset_data"
        staged = stage_stratified_subset(args.data_dir, eval_data_dir, args.sample)
        print(f"[ParseBench-2] Staged {len(staged)} stratified pages across {len(set(p.parent.name for p in staged))} categories")

    pipeline = PipelineSpec(
        pipeline_name=pipeline_name,
        provider_name="liteparse_nebula",
        product_type=ProductType.PARSE,
        config={
            "output_format": "markdown",
            "ocr_enabled": True,
            "ocr_backend": f"nebula-ocr-{args.variant}",
            "keep_headers_footers": True,
            "extract_blocks": True,
            "dpi": 250,
        },
    )
    provider = LiteParseNebulaProvider("liteparse_nebula", pipeline.config)

    # Warmup ONNX Runtime session on first PDF (excluded from timed throughput)
    first_pdf = next(eval_data_dir.rglob("*.pdf"))
    _ = provider._parser.parse(str(first_pdf))
    provider.pages_processed = 0
    provider.parse_seconds = 0.0
    provider.peak_vram_mib = _gpu_vram_mib()

    runner = InferenceRunner(
        provider=provider,
        pipeline=pipeline,
        output_dir=out_dir / "inference",
        max_concurrent=1,
        force=True,
        use_rich=False,
    )
    test_cases = load_test_cases(root_dir=eval_data_dir, require_test_json=True)
    t_wall0 = time.perf_counter()
    inf_summary = asyncio.run(
        runner.run_test_cases(test_cases, ProductType.PARSE, test_cases_dir=eval_data_dir)
    )
    wall_s = time.perf_counter() - t_wall0

    pages = max(1, provider.pages_processed)
    pages_per_sec = pages / max(1e-6, provider.parse_seconds)

    # Run official ParseBench-2 evaluation (--next_only for ParseBench-2 sidecar scorers)
    evaluator = EvaluationRunner(
        output_dir=out_dir / "inference",
        test_cases_dir=eval_data_dir,
        next_only=True,
    )
    eval_summary = evaluator.run_evaluation(
        pipeline_name=pipeline_name,
        use_rich=False,
    )

    eval_dict: dict[str, Any] = {}
    if hasattr(eval_summary, "model_dump"):
        eval_dict = eval_summary.model_dump(mode="json")
    elif hasattr(eval_summary, "__dict__"):
        eval_dict = {k: str(v) for k, v in eval_summary.__dict__.items()}

    summary = {
        "benchmark": "ParseBench-2",
        "variant": f"nebula-ocr-v0-{args.variant}",
        "device": args.device,
        "threads": args.threads if args.device == "cpu" else None,
        "pages": pages,
        "parse_seconds": round(provider.parse_seconds, 3),
        "wall_seconds": round(wall_s, 3),
        "pages_per_sec": round(pages_per_sec, 3),
        "peak_vram_mib": provider.peak_vram_mib,
        "inference_succeeded": getattr(inf_summary, "succeeded", None),
        "inference_failed": getattr(inf_summary, "failed", None),
        "eval_summary": eval_dict,
    }

    summary_path = out_dir / "nebula_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print("=== ParseBench-2 Run Summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "eval_summary"}, indent=2, default=str))
    if hasattr(eval_summary, "aggregated_metrics"):
        print("=== ParseBench-2 Aggregated Metrics ===")
        print(json.dumps(eval_summary.aggregated_metrics, indent=2, default=str))
    else:
        print("=== EvaluationSummary ===")
        print(str(eval_summary)[:2000])


if __name__ == "__main__":
    main()
