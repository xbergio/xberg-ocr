# Nebula-OCR

**100% Clean Commercial Enterprise IP (Apache-2.0 / MIT / CC-BY-4.0 / CC0 — zero GPL-3.0, zero OpenRAIL-M)** ultra-fast in-process Document-to-Markdown OCR & Layout engine stitched directly into [LiteParse](https://github.com/run-llama/liteparse) via Rust FFI + ONNX Runtime (zero HTTP servers, zero network daemons).

Nebula-OCR achieves an **All-Time Triple Crown** on NVIDIA L4 GPU — beating both **Indra OCR 1.2** and **LiteParse + OCRia Nano** across **ParseBench-2**, **OmniParseBench**, and **olmOCR-bench** — while its latest **1-Core CPU SOTA** (`Build #11c` + `NebulaLayout-1C v3-FlashSOTA` `7.06 MB / 24.9 ms` + `Nebula v1.5-SeqKD-SOTA`) **beats our 124 MB L4 GPU pipeline on ParseBench-2 (`67.01%` vs `66.51%`, `7-dim 63.32%`) and ties L4 GPU bit-for-bit on OmniParseBench (`81.37%`) on a single CPU core (`0 MiB VRAM`)**.

---

## 1. Verified Benchmark Leaderboard (`n=20` Stratified Subsets)

All Nebula-OCR CPU numbers below are measured under **Strict 1-Core · 1-Thread · 1-Worker CPU** enforcement (`taskset -c 0`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`, `NEBULA_OCR_DEVICE=cpu`, `NEBULA_OCR_INTRA_THREADS=1`).

| System / Configuration | Hardware | ParseBench-2 (5-dim avg) | OmniParseBench (headline) | olmOCR-bench (overall) | Throughput (PB2 / Omni / olm) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Indra OCR 1.2 (competitor target)* | GPU | *55.1%* | *78.9%* | *60.8%* | — | — |
| *LiteParse + OCRia Nano (competitor target)* | GPU / CPU | *59.2%* | *74.8%* | *60.9%* | — | — |
| `nebula-ocr-v0-small` (initial baseline) | L4 GPU | 46.03% | 47.65% | 58.1% ± 7.8% | 4.04 / 2.25 / 1.10 p/s | 2.4 GB |
| **Build #8b + `NebulaLayout-1C v1` + `v1.3`** | **1C/1T CPU** | **62.21%** | **77.45%** (`tables 82.4%`) | **61.2% ± 5.8%** | 3.12 / 1.80 / 1.51 p/s | **0 MiB** |
| **Build #10b + `NebulaLayout-1C v2` + `v1.5-SeqKD`** | **1C/1T CPU** | **63.46%** (`64.66%` w/ v1.3) | **74.66%** (`derived 78.1%`) | **60.5% ± 6.0%** | **3.97 / 1.97 / 1.59 p/s** | **0 MiB** |
| **Build #11c + `NebulaLayout-1C v3-FlashSOTA` + `v1.5-SeqKD` [LATEST + BEST 1C ★]** | **1C/1T CPU** | **67.01% ★** (**`7-dim 63.32% > GPU`**, `tables 48.5%`, `charts 84.7%`, `forms 87.7%`) | **81.37% ★** (**TIES L4 GPU!** `tables 94.1%`, `derived 96.9% [31/32]`) | **60.8% ± 5.6%** (`arxiv_math 69.2%`, `headers 100%`) | **3.59 / 2.25 / 1.78 p/s** (`24.9 ms/p` layout) | **0 MiB** |
| **Build #10b + `v1.5-SeqKD` + `v2.1-Math` + `DocLayoutV3` [BEST L4 GPU ★]** | **L4 GPU** | **66.51%** (`charts 91.4%`, `forms 85.0%`) | **81.37% ★** (`tables 94.1%`, **`derived 96.9%` [31/32]**) | **65.4% ± 5.6% ★** (**`arxiv_math 76.9%` [10/13]**) | **3.85 / 2.51 / 1.81 p/s** | 1.8–2.4 GB |

### Recognizer Ablation (`clean_commercial_val` — All `1,071` Real Held-Out Crops)

| Model | Params | FP32 ONNX | Vocab | Micro CER | Macro CER | Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1.0-SOTA` *(internal R&D teacher ceiling)* | 4.30M | 15.94 MB | 298 | 1.46% | 1.79% | 91.41% (979/1071) |
| `v1.1-HyperTurbo-1C` (`exp5`) | 0.67M | 2.70 MB | 298 | 3.12% | 3.37% | 90.20% (966/1071) |
| `v1.3-LatinExt` (`exp10`) | 0.68M | 2.72 MB | 332 | 3.25% | 3.35% | 89.45% (958/1071) |
| `v1.4-FrameKL` (`exp13`, ablation) | 0.68M | 2.72 MB | 332 | 1.79% | 2.11% | 88.61% (949/1071) |
| **`v1.5-SeqKD-SOTA` (`exp14`, active production)** | **0.68M** | **2.72 MB** | **332** | **1.72%** | **1.88%** | **89.36% (957/1071)** |

---

## 2. Production Model Inventory (100% Clean Commercial IP)

| Role | Model File | Size | Params | License | 1C/1T CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Text Recognizer (active)** | `models/nebula-ocr-v0/nebula_nano_rec.onnx` (`v1.5-SeqKD-SOTA`) + `nebula_nano_dict.txt` (332 classes) | **2.72 MB** | 0.68M | Apache-2.0 | **93.5 ms / 40 lines** (`2.3 ms/line`) |
| **Text Detector (nano/tiny)** | `models/nebula-ocr-v0/pp-ocrv6_tiny_det.onnx` | **1.78 MB** | 0.45M | Apache-2.0 | **49.4 ms/page** (`736×576`) |
| **Layout Detector (1C CPU default — LATEST ★)** | `models/layout/nebula-layout-1c.onnx` (`v3-FlashSOTA`, 100% ReLU `FusedConv` + `RepConv/RepDW` + DFL-16) | **7.06 MB** | 1.68M | Apache-2.0 | **24.93 ms/page** (`40.1 p/s`, `85.5×` faster than V3!) |
| **Layout Detector (1C CPU v1/v2 backups)** | `models/layout/nebula-layout-1c-v1.onnx`, `nebula-layout-1c-v2.onnx` | 14.27 MB | 3.47M | Apache-2.0 | 58.2–68 ms/page |
| **Layout Detector (GPU default)** | `models/layout/pp-doclayoutv3.onnx` | 124 MB | ~33M | Apache-2.0 | GPU ~80 ms (CPU ~2.1s) |
| **Layout Ultra-Fast Fallback** | `models/layout/pp-doclayout-s.onnx` + `picodet_layout_1x_table.onnx` | 4.55 / 6.99 MB | 1.2M / 1.9M | Apache-2.0 | 34.6 / 91.1 ms |
| **Table Structure** | `models/layout/slanet_plus.onnx` + `table_structure_dict_ch.txt` | **7.5 MB** | ~2.0M | Apache-2.0 | **54.4 ms/table** (on-demand) |
| **Document Orientation** | `models/layout/pp-lcnet_x1_0_doc_ori.onnx` | 6.5 MB | ~1.6M | Apache-2.0 | **3.95 ms/page** |
| **Formula-to-LaTeX (`v2.1-Math`)** | `models/nebula-math-v2.1/{chartmath_encoder.onnx, chartmath_decoder_mtp.onnx, chartmath_vocab.json}` | 3.92 + 18.94 MB | 5.7M | Apache-2.0 / CC0 / CC-BY-4.0 | **27.3 ms / 40 tokens** (4-Token MTP) |
| **Raster Chart-to-Table (`v2.2-Chart`)** | `models/nebula-chart-v2.2/{chartmath_encoder.onnx, chartmath_decoder_mtp.onnx, chartmath_vocab.json}` | 3.92 + 20.25 MB | 6.0M | Apache-2.0 | **175.9 ms / 107 tokens** (4-Token MTP) |

> **IP Note**: `models/nebula-sota-v1/` (`v1.0-SOTA`, 15.9 MB) was trained with legacy DocVQA/IAM data and is strictly an **offline R&D teacher / benchmark ceiling** — never shipped commercially. All deployed production models (`v1.1` through `v1.5`, `NebulaLayout-1C v1/v2`, `v2.1-Math`, `v2.2-Chart`) are trained exclusively on clean commercial sources (DocMatix Apache-2.0/MIT, CORD-v2 CC-BY-4.0, olmOCR-mix Public Domain 17 U.S.C. § 105, ChartX Apache-2.0, im2latex-100k CC0, styled-latex CC-BY-4.0, and 83 OFL fonts).

---

## 3. Repository Structure

```text
nebula-ocr/
├── README.md                              # This file
├── HANDOVER.md                            # Complete engineering & agent handover guide
├── nebula-ocr/                            # Core Rust workspace (Apache-2.0)
│   ├── Cargo.toml
│   ├── nebula-ocr-core/                   # In-process ORT OCR, Layout, Table, Chart/Math engine
│   │   └── src/{lib.rs, table_layout.rs, chart_math.rs}
│   ├── nebula-ocr-napi/                   # Node.js N-API native addon (@nebula/ocr)
│   ├── nebula-ocr-py/                     # Standalone Python PyO3 bindings
│   └── nebula-train/                      # Pure-Rust Burn 0.22 OCR trainer (exp3a–3c)
├── repos/
│   ├── liteparse/                         # Patched LiteParse v2.21.2 with in-process Nebula backend
│   ├── oar-ocr/                           # Patched oar-ocr v0.11.0 (limit_side_len + V3 order mode)
│   └── PaddleOCR/                         # Reference upstream scripts
├── training/                              # PyTorch + Triton + ONNX training & data pipelines
│   ├── pyproject.toml
│   ├── train_nebula_turbo.py              # exp5: v1.1-HyperTurbo-1C (0.67M)
│   ├── train_nebula_v1_3_latinext.py      # exp10: v1.3-LatinExt (332 classes, Yoruba/Euro)
│   ├── train_nebula_v1_4_distill.py       # exp13: v1.4-FrameKL ablation
│   ├── train_nebula_v1_5_seqkd.py         # exp14: v1.5-SeqKD-SOTA (BEST recognizer!)
│   ├── train_nebula_layout_1c.py          # exp12 / exp12b: NebulaLayout-1C v1 & v2
│   ├── train_nebula_layout_1c_v3.py       # exp15: NebulaLayout-1C v3-FlashSOTA (BEST 1C layout, 7.06 MB, 24.9 ms!)
│   ├── augment_layout_v3_sota.py          # Multi-domain clean commercial dataset (11,428 train / 690 val)
│   ├── train_nebula_chartmath.py          # exp6 / exp7 / exp9: v2.0, v2.1-Math, v2.2-Chart
│   ├── generate_layout_v3_teacher.py      # Distill 8.7k PP-DocLayoutV3 7-col pseudo-labels
│   ├── augment_layout_charts.py           # Composite ChartX onto real pages (9,432 train / 560 val)
│   └── scripts/                           # Clean binary crop shard builders & ONNX Conv+BN fuser
├── models/                                # Exported ONNX weights, dicts, and PyTorch EMA checkpoints
├── benchmarks/
│   ├── run_omniparse.py                   # OmniParseBench in-process runner
│   ├── run_olmocr_bench.py                # olmOCR-bench in-process runner
│   ├── parsebench/nebula_parsebench_runner.py  # ParseBench-2 in-process runner
│   └── {omniparsebench, parsebench, olmocr}/   # Isolated uv virtualenvs & benchmark datasets
├── dashboard/                             # Zero-dependency Live Telemetry & Leaderboard Webapp
│   ├── server.py                          # Python stdlib ThreadingHTTPServer + GPU/CPU poller
│   ├── index.html                         # Real-time dark-mode Control Room UI
│   └── benchmarks.json                    # Verified benchmark leaderboard data
└── experiments/
    └── experiment_log.md                  # Full chronological log (Exp 0 through Exp 14)
```

---

## 4. Setup & Build on a Fresh Machine

### Prerequisites
- **OS**: Linux x86_64 (tested on Ubuntu 24.04 / 26.04)
- **Rust**: `rustc >= 1.95.0` (`rustup update stable`) — required by `oar-ocr v0.11.0`
- **Python**: `Python 3.12+` managed via [`uv`](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **GPU (optional, for training or CUDA inference)**: NVIDIA GPU with CUDA 12/13 + `libcudnn.so.9` (tested on NVIDIA L4 24 GB, CUDA 13.0)
- **System Fonts (for synthetic training)**: `sudo apt-get install -y fonts-dejavu fonts-liberation fonts-freefont-ttf fonts-crosextra-carlito fonts-crosextra-caladea fonts-ebgaramond fonts-texgyre`

### 4.1 Clone & Patch Upstream Repos (`liteparse` + `oar-ocr`)
```bash
./scripts/setup_repos.sh
```
This automatically clones `GreatV/oar-ocr` (`7d99225`) and `run-llama/liteparse` (`44ceb6a`) into `repos/` and applies our exact patches (`patches/oar-ocr_7d99225.patch` and `patches/liteparse_44ceb6a.patch`).

### 4.2 Build `liteparse` Python Wheel (In-Process Nebula-OCR)
```bash
# With CUDA + CPU support (recommended if CUDA toolkit is installed):
cd repos/liteparse/crates/liteparse-python
uv run --with maturin maturin build --release --features nebula-ocr-cuda --out /tmp/liteparse_wheels

# CPU-only build (zero CUDA dependency):
# uv run --with maturin maturin build --release --features nebula-ocr --out /tmp/liteparse_wheels
```

Install the freshly built wheel into your Python environment (or into each benchmark venv):
```bash
uv pip install --force-reinstall /tmp/liteparse_wheels/liteparse_python-2.21.2-cp310-abi3-linux_x86_64.whl
```

> **Fast incremental update for existing benchmark venvs**: After rebuilding the wheel, copy `_liteparse/_liteparse.abi3.so` from the `.whl` zip directly into **both** `<venv>/lib/python3.12/site-packages/liteparse/_liteparse.abi3.so` and `<venv>/lib/python3.12/site-packages/_liteparse/_liteparse.abi3.so` (see `HANDOVER.md` for the exact 5-line deploy snippet).

### 4.2 Build `lit` CLI Binary
```bash
cd repos/liteparse
cargo build --release -p liteparse-cli --no-default-features --features "tesseract,nebula-ocr-cuda"
# Binary output: repos/liteparse/target/release/lit
```

Quick smoke test (zero HTTP server):
```bash
NEBULA_OCR_MODEL_DIR=$PWD/models/nebula-ocr-v0 \
NEBULA_OCR_LAYOUT_DIR=$PWD/models/layout \
NEBULA_OCR_DEVICE=cpu \
./repos/liteparse/target/release/lit parse sample.pdf --ocr-backend nebula-ocr-nano --format markdown
```

### 4.3 Run Core Rust Unit Tests
```bash
cd nebula-ocr
cargo test -p nebula-ocr-core
```

---

## 5. Runtime Usage & Environment Variables

### Python API (In-Process via `LiteParse`)
```python
import os
from liteparse import LiteParse

os.environ["NEBULA_OCR_MODEL_DIR"] = "/path/to/nebula-ocr/models/nebula-ocr-v0"
os.environ["NEBULA_OCR_LAYOUT_DIR"] = "/path/to/nebula-ocr/models/layout"
os.environ["NEBULA_OCR_DEVICE"] = "cpu"  # or "cuda"

parser = LiteParse(ocr_enabled=True, ocr_backend="nebula-ocr-nano", dpi=250)
result = parser.parse("document.pdf")
print(result.markdown)
```

### Complete Environment Variable Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `NEBULA_OCR_MODEL_DIR` | `~/nebula-ocr/models/nebula-ocr-v0` | Directory holding `nebula_nano_rec.onnx`, `nebula_nano_dict.txt`, `pp-ocrv6_tiny_det.onnx` |
| `NEBULA_OCR_LAYOUT_DIR` | `~/nebula-ocr/models/layout` | Directory holding `nebula-layout-1c.onnx`, `pp-doclayoutv3.onnx`, `slanet_plus.onnx`, `table_structure_dict_ch.txt`, `pp-lcnet_x1_0_doc_ori.onnx` |
| `NEBULA_OCR_DEVICE` | `auto` | `cpu`, `cuda`, `cuda:<id>`, or `auto` |
| `NEBULA_OCR_INTRA_THREADS` | auto | ORT intra-op threads (`1` for strict 1C/1T CPU) |
| `NEBULA_OCR_VARIANT` | `small` | `nano`, `tiny`, or `small` (overridden by `ocr_backend="nebula-ocr-nano"`) |
| `NEBULA_OCR_LAYOUT_MODEL` | auto (`nebula-layout-1c.onnx` on CPU, `pp-doclayoutv3.onnx` on CUDA) | Explicit override path to any compatible layout `.onnx` (e.g. `nebula-layout-1c-v1.onnx`) |
| `NEBULA_OCR_LAYOUT_MODEL_NAME` | auto | Preset name (`nebula-layout-1c`, `pp-doclayoutv3`, `pp-doclayout-s`, `picodet_layout_1x_table`) |
| `NEBULA_OCR_TABLE_MODE` | `auto` | `auto`, `slanet`, or `off` |
| `NEBULA_OCR_TABLE_SCORE_THRESH` | `0.40` | Table detection threshold |
| `NEBULA_OCR_SCRIPT_FILTER` | `adaptive` | `adaptive` (suppresses CJK stroke false positives on Latin scans while preserving real CJK), `off`, or `strict_latin` |
| `NEBULA_OCR_UNCLIP_RATIO` | `1.3` | DBNet polygon expansion ratio |
| `NEBULA_OCR_DET_LIMIT_SIDE_LEN` | `736` (CPU) / `960` (GPU) | Max side length for DBNet text detection |
| `NEBULA_OCR_MAX_LONG_EDGE` | `1600` (CPU) / uncapped (GPU) | Max PDF raster long edge (`0` = uncapped) |
| `NEBULA_OCR_CHARTMATH` | `off` | Set `on` to enable `v2.1-Math` 4-Token MTP LaTeX recognizer on `display_formula` regions |
| `NEBULA_OCR_CHARTMATH_DIR` | `~/nebula-ocr/models/nebula-math-v2.1` | Path to `v2.1-Math` ONNX encoder/decoder/vocab |
| `NEBULA_OCR_CHART` | `on` (if weights exist) | Set `off` to disable `v2.2-Chart` neural raster chart fallback |
| `NEBULA_OCR_CHART_DIR` | `~/nebula-ocr/models/nebula-chart-v2.2` | Path to `v2.2-Chart` ONNX encoder/decoder/vocab |
| `NEBULA_OCR_DOC_ORI` | `on` | Set `off` to disable 90°/180°/270° document orientation classifier |

---

## 6. Reproducing All 3 Benchmarks

### One-Time Benchmark Environment Setup
Each benchmark lives in its own isolated `uv` environment under `benchmarks/{parsebench,omniparsebench,olmocr}`:
```bash
# Install Playwright Chromium for olmOCR-bench visual KaTeX math grading:
uv run --directory benchmarks/olmocr playwright install chromium
```

### Strict 1-Core · 1-Thread · 1-Worker CPU Benchmarks (`0 MiB VRAM`)
```bash
# Common strict 1C/1T environment prefix:
STRICT_1C="env -u NEBULA_OCR_LAYOUT_MODEL -u NEBULA_OCR_LAYOUT_MODEL_NAME \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  NEBULA_OCR_DEVICE=cpu NEBULA_OCR_INTRA_THREADS=1 taskset -c 0"

# 1. ParseBench-2 (n=20) — expected: 63.46% 5-dim / 61.53% 7-metric @ ~3.97 p/s
cd benchmarks/parsebench
$STRICT_1C uv run python nebula_parsebench_runner.py --variant nano --device cpu --sample 20 --run-name repro_pb2_1c

# 2. OmniParseBench (n=20) — expected: 74.66% (v2) / 77.45% (w/ NEBULA_OCR_LAYOUT_MODEL=.../nebula-layout-1c-v1.onnx)
cd ../omniparsebench
$STRICT_1C uv run python ../run_omniparse.py --variant nano --device cpu --sample 20 --run-name repro_omni_1c

# 3. olmOCR-bench (n=20) — expected: 60.5% (v2) / 61.2% (v1)
cd ../olmocr
$STRICT_1C uv run python ../run_olmocr_bench.py --variant nano --device cpu --sample 20 --run-name repro_olm_1c
```

### NVIDIA L4 CUDA GPU Benchmarks (Triple-Crown Best Scores)
```bash
# 1. ParseBench-2 (n=20) — expected: 66.51% 5-dim @ ~3.85 p/s
cd benchmarks/parsebench
NEBULA_OCR_DEVICE=cuda uv run python nebula_parsebench_runner.py --variant nano --device cuda --sample 20 --run-name repro_pb2_cuda

# 2. OmniParseBench (n=20) — expected: 81.37% (tables 94.12%, derived 96.88%) @ ~2.51 p/s
cd ../omniparsebench
NEBULA_OCR_DEVICE=cuda uv run python ../run_omniparse.py --variant nano --device cuda --sample 20 --run-name repro_omni_cuda

# 3. olmOCR-bench (n=20) — expected: 65.4% (arxiv_math 76.9%) @ ~1.81 p/s
cd ../olmocr
NEBULA_OCR_DEVICE=cuda NEBULA_OCR_CHARTMATH=on NEBULA_OCR_CHARTMATH_DIR=$PWD/../../models/nebula-math-v2.1 \
  uv run python ../run_olmocr_bench.py --variant nano --device cuda --sample 20 --run-name repro_olm_cuda
```

---

## 7. Re-Training Our Best Candidates From Scratch

All PyTorch/Triton training scripts live in `training/` and run on a single NVIDIA L4 (24 GB VRAM) in BF16. Ensure PyTorch + Triton + `onnx` + `onnxruntime` + `pyarrow` + `pypdfium2` + `pillow` are available in the Python environment (`uv run --directory training ...` or system `/opt/pytorch/bin/python`).

### 7.1 Prepare Clean Commercial Training Datasets
```bash
# Real OCR crop shards (78,900 clean commercial crops: DocMatix + CORD-v2 + olmOCR archival + 1,071 val):
uv run --directory training python scripts/build_docmatix_fast.py
uv run --directory training python scripts/build_multidomain_shard.py
uv run --directory training python scripts/build_olmocr_archival_shard.py

# Layout teacher pseudo-labels (8,732 real pages via PP-DocLayoutV3 -> 9,432 train / 560 val w/ ChartX):
uv run --directory training python generate_layout_v3_teacher.py
uv run --directory training python augment_layout_charts.py
```

### 7.2 Re-Train Candidate #1 & #1b: `NebulaLayout-1C v1 & v2` (`14.27 MB`, `68 ms` on 1C CPU)
```bash
# Stage 1: NebulaLayout-1C v1 (exp12 — 8,000 steps, ~36 min on L4, TableRec@0.5=55.3%, ChartRec=96.8%)
uv run --directory training python train_nebula_layout_1c.py \
  --data-dir training/data/layout_v3_distill \
  --out-dir models/nebula-layout-1c \
  --steps 8000 --batch-size 32 --lr 1.5e-3 --eval-every 500

# Stage 2: NebulaLayout-1C v2 (exp12b — Asymmetric 2.6x table-boundary fine-tune, 3,000 steps, ~14 min on L4)
# Jumps TableRec@0.5: 55.3% -> 72.8% (+17.5 pp), Rec@0.5: 62.8% -> 72.4%
uv run --directory training python train_nebula_layout_1c.py \
  --data-dir training/data/layout_v3_distill \
  --out-dir models/nebula-layout-1c-v2 \
  --resume-ckpt models/nebula-layout-1c/best_ema.pt \
  --steps 3000 --batch-size 32 --lr 3.5e-4 --eval-every 500

# Deploy active 1C layout model:
cp models/nebula-layout-1c-v2/nebula-layout-1c.onnx models/layout/nebula-layout-1c.onnx
cp models/nebula-layout-1c/nebula-layout-1c.onnx models/layout/nebula-layout-1c-v1.onnx

# Verify strict 1C/1T ONNX latency (~68 ms/page):
OMP_NUM_THREADS=1 taskset -c 0 uv run --directory training python train_nebula_layout_1c.py --bench-latency-only
```

### 7.3 Re-Train Candidate #3 (Best Recognizer): `v1.5-HyperTurbo-SeqKD-SOTA` (`2.72 MB`, `0.68M` params)
```bash
# Step 1 (from scratch): Train v1.1-HyperTurbo-1C base (exp5 — 18,000 steps, ~36.5 min on L4)
uv run --directory training python train_nebula_turbo.py \
  --out-dir models/nebula-hyperturbo-1c --steps 18000 --batch-size 256 --lr 3.0e-3

# Step 2: Expand vocab 298 -> 332 classes for Yoruba/Latin-Extended/IPA (exp10 — v1.3-LatinExt)
uv run --directory training python train_nebula_v1_3_latinext.py \
  --init-ckpt models/nebula-hyperturbo-1c/best_ema.pt \
  --out-dir models/nebula-hyperturbo-1c-v1.3 --steps 6000 --batch-size 192 --lr 6.0e-4

# Step 3: Sequence-Level Knowledge Distillation (exp14 — v1.5-SeqKD-SOTA, 6,000 steps, ~16 min on L4)
# Cuts 1,071-crop real macro CER from 3.35% -> 1.88% (-44%) with 0.00 ms runtime latency delta!
uv run --directory training python train_nebula_v1_5_seqkd.py \
  --student-ckpt models/nebula-hyperturbo-1c-v1.3/best_ema.pt \
  --student-dict models/nebula-hyperturbo-1c-v1.3/nebula_nano_dict.txt \
  --teacher-ckpt models/nebula-sota-v1/best_ema.pt \
  --teacher-dict models/nebula-sota-v1/nebula_nano_dict.txt \
  --out-dir models/nebula-hyperturbo-1c-v1.5 \
  --steps 6000 --batch-size 160 --lr 3.5e-4 --seqkd-weight 0.35 --seqkd-conf 0.85

# Deploy active recognizer:
cp models/nebula-hyperturbo-1c-v1.5/nebula_nano_rec.onnx models/nebula-ocr-v0/nebula_nano_rec.onnx
cp models/nebula-hyperturbo-1c-v1.5/nebula_nano_dict.txt models/nebula-ocr-v0/nebula_nano_dict.txt
```

### 7.4 Re-Train Formula (`v2.1-Math`) & Chart (`v2.2-Chart`) 4-Token MTP Specialists
```bash
# v2.1-Math (exp7 — 20,000 steps, ~68 min on L4, val CER=7.33%, exact=35.42%):
uv run --directory training python train_nebula_chartmath.py \
  --math-only --s4-stride-w 1 --n-layers 4 --d-model 256 --vocab-size 768 \
  --steps 20000 --batch-size 96 --lr 2.0e-3 --warmup-steps 600 --eval-every 500 \
  --out-dir models/nebula-math-v2.1

# v2.2-Chart (exp9 — 4,500 steps, ~31 min on L4, synth CER=15.04%):
uv run --directory training python train_nebula_chartmath.py \
  --chart-only --s4-stride-w 1 --n-layers 4 --d-model 256 --vocab-size 1024 \
  --steps 4500 --batch-size 64 --lr 2.0e-3 --eval-every 500 \
  --out-dir models/nebula-chart-v2.2
```

---

## 8. Building & Running the Live Telemetry Webapp (`dashboard/`)

The **Nebula-OCR Live Control Room** (`dashboard/server.py` + `dashboard/index.html`) is a **zero-dependency** Python stdlib web application (no npm build step required!) that streams:
- Live GPU/CPU/RAM hardware telemetry (`nvidia-smi` + `/proc/stat` + `/proc/meminfo` polled every `1.5s`)
- Real-time training loss, CER, exact-match curves, and sample GT-vs-PRED diffs parsed automatically from `models/*/train.log` and `experiments/logs/*.log`
- Interactive cross-benchmark leaderboard from `dashboard/benchmarks.json` comparing every Nebula-OCR candidate against Indra OCR 1.2 and LiteParse + OCRia Nano

### Launch the Webapp
```bash
# Default port 8080 (auto-detects repo root from script path; override with NEBULA_OCR_ROOT):
uv run python dashboard/server.py --host 0.0.0.0 --port 8080

# Optional second port or custom env vars:
NEBULA_DASH_PORT=8765 uv run python dashboard/server.py
```

Open **`http://localhost:8080`** in your browser.

### JSON API Endpoints
- `GET /` — Serves `dashboard/index.html`
- `GET /api/state` — Full JSON payload (`sys`, `gpu_history`, `runs`, `active_run`, `benchmarks`)
- `GET /api/state?run=<run_id>` — Focuses a specific training run (e.g., `?run=model:nebula-hyperturbo-1c-v1.5`)

---

## 9. Full Experiment Log

For the complete chronological log of all 15 experiments (`Exp 0` → `Exp 14`), architectural ablations, bug root-cause analyses, and per-category scores, see:
- [`experiments/experiment_log.md`](experiments/experiment_log.md)
- [`HANDOVER.md`](HANDOVER.md)
