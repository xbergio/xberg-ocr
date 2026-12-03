# Nebula-OCR

In-process Document-to-Markdown OCR & Layout engine integrated into [LiteParse](https://github.com/run-llama/liteparse) via Rust FFI + ONNX Runtime (no HTTP server or daemon).  
All deployed production weights are **100% clean commercial IP** (Apache-2.0 / MIT / CC-BY-4.0 / CC0).

---

## Benchmark Comparisons (`n=20` Stratified Subsets)

All CPU runs below are measured under **Strict 1-Core · 1-Thread CPU** enforcement (`taskset -c 0`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`, `0 MiB VRAM`) on the exact same `n=20` document subsets.

### Overall Leaderboard

| System | Hardware | ParseBench-2 (5-dim / 7-dim) | OmniParseBench (`unit_tests`) | olmOCR-bench (`145` tests) | Throughput (PB2 / Omni / olm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nebula-OCR Build #11c (`v3-FlashSOTA` + `v1.5-SeqKD`)** | **1C/1T CPU** | **67.01% / 63.32%** | **81.37%** | **60.8% ± 5.6%** | **3.59 / 2.25 / 1.78 p/s** |
| **Nebula-OCR Build #10b (`DocLayoutV3` + `v1.5-SeqKD` + `v2.1-Math`)** | **L4 GPU** | 66.51% / 60.30% | **81.37%** | **65.4% ± 5.6%** | 3.85 / 2.51 / 1.81 p/s |
| Nebula-OCR Build #8b (`v1` + `v1.3`) | 1C/1T CPU | 62.21% / — | 77.45% | 61.2% ± 5.8% | 3.12 / 1.80 / 1.51 p/s |
| `atomresearchxyz-admin/nebula-ocr` (Phase-4.5 Final, `a30113f`) | 1C/1T CPU | 43.17% / 40.34% | 51.32% | 41.0% ± 7.1% | 2.29 / 1.67 / 1.74 p/s |
| `nebula-ocr-v0-small` (initial baseline) | L4 GPU | 46.03% / — | 47.65% | 58.1% ± 7.8% | 4.04 / 2.25 / 1.10 p/s |

### Head-to-Head Breakdown (Strict 1C/1T CPU vs L4 GPU)

| Dimension | Build #11c (1C/1T CPU) | Phase-4.5 Final (1C/1T CPU) | Build #10b (L4 GPU) |
| :--- | :---: | :---: | :---: |
| **OmniParseBench — Tables** | **94.1%** (`derived 96.9%`) | 26.5% (`derived 31.3%`) | **94.1%** (`derived 96.9%`) |
| **OmniParseBench — Layout** | **87.5%** | **87.5%** | **87.5%** |
| **ParseBench-2 — Forms (`forms_v2`)** | 87.7% | **88.4%** | 85.0% |
| **ParseBench-2 — Charts (`chart_next`)** | 84.7% | 20.9% | **91.4%** |
| **ParseBench-2 — Tables (`table_next`)** | **48.5%** | 28.4% | 46.2% |
| **olmOCR-bench — `arxiv_math`** | 69.2% | 15.4% | **76.9%** |
| **olmOCR-bench — `multi_column`** | **78.6%** | 71.4% | **78.6%** |
| **Peak VRAM** | **0 MiB** | **0 MiB** | 1.8–2.4 GB |

### Larger-Scale Verification (`n=100` Stratified Pages per Benchmark, Strict 1C/1T CPU)

| Benchmark (`n=100`) | Score | Key Breakdown | Speed (1C/1T CPU) |
| :--- | :---: | :--- | :---: |
| **ParseBench-2** (`100/100` scored) | **54.17%** (5-dim) / **48.61%** (7-dim) | `forms 86.7%`, `formatting 71.7%`, `text 46.1%`, `table 40.2%`, `chart 26.2%` | **3.31 p/s** (`30.2s`) |
| **OmniParseBench** (`100/100` scored) | **66.76%** (`100%` coverage) | `layout 86.3%`, `tables 61.4%`, `text 52.7%` | **2.01 p/s** (`49.8s`) |
| **olmOCR-bench** (`736` tests) | **56.6% ± 3.1%** | `baseline 100%`, `hdr/ftr 86.8%`, `long_tiny 79.8%`, `multi_col 63.5%`, `arxiv_math 49.3%`, `tables 41.7%` | **1.90 p/s** (`52.8s`) |

---

## Active Production Models

| Role | File | Size | Params | 1C/1T Latency | License |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Text Recognizer (`v1.5-SeqKD`)** | `models/nebula-ocr-v0/nebula_nano_rec.onnx` | 2.72 MB | 0.68M | 93.5 ms / 40 lines | Apache-2.0 |
| **Multilingual Recognizer (`NebulaWorld-1C v3`)** | `models/nebula-world-1c-v3/nebula_world_1c_v3_int8.onnx` | **2.30 MB** (INT8) | 1.75M | **3.3–3.9 ms / line** | Apache-2.0 / CC-BY-4.0 |
| **Text Detector** | `models/nebula-ocr-v0/pp-ocrv6_tiny_det.onnx` | 1.78 MB | 0.45M | 49.4 ms / page | Apache-2.0 |
| **Layout Detector (1C CPU default)** | `models/layout/nebula-layout-1c.onnx` (`v3-FlashSOTA`) | 7.06 MB | 1.68M | 24.9 ms / page | Apache-2.0 |
| **Layout Detector (GPU default)** | `models/layout/pp-doclayoutv3.onnx` | 124 MB | ~33M | ~80 ms (L4 GPU) | Apache-2.0 |
| **Table Structure** | `models/layout/slanet_plus.onnx` | 7.50 MB | ~2.0M | 54.4 ms / table | Apache-2.0 |
| **Document Orientation** | `models/layout/pp-lcnet_x1_0_doc_ori.onnx` | 6.50 MB | ~1.6M | 3.95 ms / page | Apache-2.0 |
| **Formula-to-LaTeX (`v2.1-Math`)** | `models/nebula-math-v2.1/` | 22.9 MB | 5.7M | 27.3 ms / 40 tok | Apache-2.0 / CC0 |
| **Compact Looped Math (`v2.2-LoopedKV`)** | `models/nebula-math-v2.2/` | **15.7 MB** FP32 | 3.7M | 37.8 ms / 40 tok | Apache-2.0 / CC0 |
| **Chart-to-Table (`v2.2-Chart`)** | `models/nebula-chart-v2.2/` | 24.2 MB | 6.0M | 175.9 ms / 107 tok | Apache-2.0 |

> **`NebulaWorld-1C v3` Multilingual Support**: Lazy-loaded on demand in Rust (`nebula-ocr-core/src/world_rec.rs`, `0 B` RAM / `0 ms` overhead on English/Latin pages; also selectable via `NEBULA_OCR_VARIANT=world`). Covers the Top-5 Spoken + Top-5 Business languages (`12.70%` overall val CER across 5 scripts: Hindi `Deva` `7.0%`, Latin `EN/ES/FR/DE/PT` `7.8%`, Japanese `Jpan` `9.5%`, Mandarin `Hans` `16.3%`, Arabic `Arab` `22.4%` with automatic RTL CTC un-reversal).

---

## Quick Start

### 1. Setup & Build
Requires Linux x86_64, `rustc >= 1.95.0`, and [`uv`](https://docs.astral.sh/uv/) (`Python 3.12+`).

```bash
# Clone & patch upstream liteparse + oar-ocr
./scripts/setup_repos.sh

# Build Python wheel (use --features nebula-ocr for CPU-only)
cd repos/liteparse/crates/liteparse-python
uv run --with maturin maturin build --release --features nebula-ocr-cuda --out /tmp/liteparse_wheels
uv pip install --force-reinstall /tmp/liteparse_wheels/liteparse_python-*.whl
```

### 2. Python API
```python
import os
from liteparse import LiteParse

os.environ["NEBULA_OCR_MODEL_DIR"] = "/path/to/nebula-ocr/models/nebula-ocr-v0"
os.environ["NEBULA_OCR_LAYOUT_DIR"] = "/path/to/nebula-ocr/models/layout"
os.environ["NEBULA_OCR_DEVICE"] = "cpu"  # or "cuda"

parser = LiteParse(ocr_enabled=True, ocr_backend="nebula-ocr-nano", dpi=250)
print(parser.parse("document.pdf").markdown)
```

### 3. CLI
```bash
cd repos/liteparse
cargo build --release -p liteparse-cli --no-default-features --features "tesseract,nebula-ocr-cuda"

NEBULA_OCR_MODEL_DIR=$PWD/../../models/nebula-ocr-v0 \
NEBULA_OCR_LAYOUT_DIR=$PWD/../../models/layout \
NEBULA_OCR_DEVICE=cpu \
./target/release/lit parse sample.pdf --ocr-backend nebula-ocr-nano --format markdown
```

---

## Reproducing Benchmarks (Strict 1C/1T CPU)

```bash
STRICT_1C="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  NEBULA_OCR_DEVICE=cpu NEBULA_OCR_INTRA_THREADS=1 taskset -c 0"

# ParseBench-2 (n=20)
cd benchmarks/parsebench && $STRICT_1C uv run python nebula_parsebench_runner.py --variant nano --device cpu --sample 20 --run-name repro_pb2_1c

# OmniParseBench (n=20)
cd ../omniparsebench && $STRICT_1C uv run python ../run_omniparse.py --variant nano --device cpu --sample 20 --run-name repro_omni_1c

# olmOCR-bench (n=20, requires Playwright chromium: uv run --directory benchmarks/olmocr playwright install chromium)
cd ../olmocr && $STRICT_1C uv run python ../run_olmocr_bench.py --variant nano --device cpu --sample 20 --run-name repro_olm_1c
```

---

## Dashboard & Documentation

- **Live Telemetry & Leaderboard**: `uv run python dashboard/server.py --host 0.0.0.0 --port 8080`
- **Full Experiment Log (`Exp 0`–`Exp 15`)**: [`experiments/experiment_log.md`](experiments/experiment_log.md)
- **Engineering & Training Handover**: [`HANDOVER.md`](HANDOVER.md)
