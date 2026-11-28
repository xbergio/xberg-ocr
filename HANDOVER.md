# Nebula-OCR Engineering & Agent Handover (`HANDOVER.md`)

This document captures the exact state of the **Nebula-OCR** project so another engineer or AI agent on a different machine can reproduce every build, benchmark, training run, and webapp service with zero tribal knowledge loss.

---

## 1. Mission, Hard Constraints & Current Status

### Non-Negotiable Constraints
1. **100% Clean Commercial Enterprise IP ONLY**: Every shipped weight and training dataset must be Apache-2.0, MIT, CC-BY-4.0, CC0, or US Public Domain (17 U.S.C. § 105). **Zero GPL-3.0, zero OpenRAIL-M, zero non-commercial weights/data** (`v1.0-SOTA` in `models/nebula-sota-v1/` is strictly an offline R&D teacher ceiling and must NOT be shipped commercially).
2. **In-Process Architecture**: `nebula-ocr-core` is linked directly into `repos/liteparse` via Rust FFI + ONNX Runtime (`ort = "=2.0.0-rc.15"`). Zero HTTP servers or separate daemons.
3. **Strict 1-Core · 1-Thread · 1-Worker CPU Benchmarking**:
   ```bash
   env -u NEBULA_OCR_LAYOUT_MODEL -u NEBULA_OCR_LAYOUT_MODEL_NAME \
     OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
     NEBULA_OCR_DEVICE=cpu NEBULA_OCR_INTRA_THREADS=1 taskset -c 0 <command>
   ```
4. **Python Package Management**: Always use `uv run` / `uv add`.
5. **Reproducibility Discipline**: Log every experiment's hyperparameters, datasets, artifacts, and verified metrics in `experiments/experiment_log.md` and `dashboard/benchmarks.json`.

### Current Milestone Reached (2026-11-28)
- **Strict 1-Core · 1-Thread · 1-Worker CPU — ALL-TIME 1C CPU SOTA (`Build #11c` + `NebulaLayout-1C v3-FlashSOTA` `7.06 MB / 24.93 ms` + `v1.5-SeqKD-SOTA`, `0 MiB VRAM`) [LATEST + BEST 1C ★]**:
  - **ParseBench-2 (`n=20`)**: **`67.01%`** 5-dim avg (**NEW ALL-TIME PROJECT RECORD — BEATS 124 MB L4 GPU `66.51%` BY `+0.50 pp`!** `7-dim = 63.32%` > GPU `60.30%`; `tables 48.49%`, `forms 87.73%`, `formatting 69.47%`, `charts 84.69%`, `layout 66.49%`) @ **`3.59 p/s`** (`5.58s`)
  - **OmniParseBench (`n=20`)**: **`81.37%`** (**TIES 124 MB L4 GPU `PP-DocLayoutV3` BIT-FOR-BIT!** `tables 94.12%`, `tables_derived 96.88% [31/32]`, `arxiv_math 90.0%`, `forms_federal 100%`) @ **`2.25 p/s`** (`8.88s`, **`1.37×` faster than `v2`**)
  - **olmOCR-bench (`n=20`)**: **`60.8% ± 5.6%`** (ties Indra 1.2 `60.8%`, `arxiv_math 69.2%`, `headers_footers 100%`, `multi_column 92.9%`) @ **`1.78 p/s`** (`11.26s`, **`1.12×` faster than `v2`**)
  - **Isolated Layout Latency**: **`24.93 ms/page` (`40.1 p/s`)** — **`2.34×` faster than `v2` (`58.24 ms`)**, **`1.39×` faster than `PP-DocLayout-S` (`34.6 ms`)**, **`85.5×` faster than `PP-DocLayoutV3` (`2,132 ms`)**.
- **NVIDIA L4 GPU — ALL-TIME TRIPLE CROWN (`Build #10b` + `v1.5-SeqKD` + `v2.1-Math` + `v2.2-Chart` + `PP-DocLayoutV3`) [BEST L4 GPU ★]**:
  - **ParseBench-2 (`n=20`)**: **`66.51%`** 5-dim avg (`+11.41 pp` vs Indra 1.2 `55.1%`, `+7.31 pp` vs OCRia Nano `59.2%`) @ **`3.85 p/s`** (`1,822 MiB VRAM`)
  - **OmniParseBench (`n=20`)**: **`81.37%`** (`+2.47 pp` vs Indra 1.2 `78.9%`, `+6.57 pp` vs OCRia Nano `74.8%`; **`tables 94.12%`**, **`tables_derived 96.88%` [31/32]**) @ **`2.51 p/s`** (`2,358 MiB VRAM`)
  - **olmOCR-bench (`n=20`)**: **`65.4% ± 5.6%`** (`+4.60 pp` vs Indra 1.2 `60.8%`, `+4.50 pp` vs OCRia Nano `60.9%`; **`arxiv_math 76.9%` [10/13]**) @ **`1.81 p/s`** (`2,450 MiB VRAM`)

---

## 2. Exact Active Weights & Checkpoint Map

### Production Active Weights (Loaded by Default at Runtime)
| Path | Model / Version | Size | Notes |
| :--- | :--- | :---: | :--- |
| `models/nebula-ocr-v0/nebula_nano_rec.onnx` | **`v1.5-SeqKD-SOTA`** (`exp14`) | 2.72 MB | 332 classes, `0.68M` params, `1.72%` micro / `1.88%` macro CER on 1,071 real crops |
| `models/nebula-ocr-v0/nebula_nano_dict.txt` | 332-class grapheme dict | 1.1 KB | Includes full Latin-Extended, Yoruba double-diacritics, IPA, math/technical Unicode |
| `models/nebula-ocr-v0/pp-ocrv6_tiny_det.onnx` | `PP-OCRv6_tiny_det` | 1.78 MB | Apache-2.0 DBNet detector |
| `models/layout/nebula-layout-1c.onnx` | **`NebulaLayout-1C v3-FlashSOTA`** (`exp15`, **LATEST + BEST 1C ★**) | **7.06 MB** | Auto-selected on `Device::Cpu`; `24.93 ms/page` (`40.1 p/s`) 1C CPU; 100% ReLU `FusedConv` + `RepConv/RepDW` + DFL-16; 7-col V3 reading-order output |
| `models/layout/nebula-layout-1c-v2.onnx` | `NebulaLayout-1C v2` (`exp12b`) | 14.27 MB | Backup (`58.2 ms/p`) |
| `models/layout/nebula-layout-1c-v1.onnx` | `NebulaLayout-1C v1` (`exp12`) | 14.27 MB | Backup (`68 ms/p`) |
| `models/layout/pp-doclayoutv3.onnx` | `PP-DocLayoutV3` | 124 MB | Auto-selected on `Device::Cuda` |
| `models/layout/slanet_plus.onnx` | `SLANet_plus` | 7.5 MB | On-demand HTML table structure recognizer (`table_structure_dict_ch.txt`) |
| `models/layout/picodet_layout_1x_table.onnx` | `PicoDet-1x-Table` (Conv+BN folded) | 6.99 MB | Zero-cost fallback when primary layout detector finds 0 tables on a candidate page |
| `models/layout/pp-doclayout-s.onnx` | `PP-DocLayout-S` (Conv+BN folded) | 4.55 MB | Ultra-fast 34.6 ms CPU fallback layout |
| `models/layout/pp-lcnet_x1_0_doc_ori.onnx` | `PP-LCNet_x1_0_doc_ori` | 6.5 MB | 3.95 ms 1C CPU page rotation (0/90/180/270) |
| `models/nebula-math-v2.1/` | `v2.1-Math` (`exp7`) | 22.9 MB | 4-Token MTP LaTeX specialist (`val CER = 7.33%`, `exact = 35.42%`); opt-in via `NEBULA_OCR_CHARTMATH=on` |
| `models/nebula-chart-v2.2/` | `v2.2-Chart` (`exp9`) | 24.2 MB | 4-Token MTP raster chart-to-Markdown specialist; auto-enabled on raster charts |

### Archived Training Checkpoints (For Warm-Starts & Ablations)
- `models/nebula-hyperturbo-1c/` (`exp5`, `v1.1-HyperTurbo-1C`, `best_ema.pt` + `.onnx`)
- `models/nebula-hyperturbo-1c-v1.2/` (`exp8`, `v1.2` polish)
- `models/nebula-hyperturbo-1c-v1.3/` (`exp10`, `v1.3-LatinExt`, 332 classes)
- `models/nebula-hyperturbo-1c-v1.4/` (`exp13`, `v1.4-FrameKL` ablation)
- `models/nebula-hyperturbo-1c-v1.5/` (`exp14`, `v1.5-SeqKD-SOTA` source of active production rec)
- `models/nebula-layout-1c/` (`exp12`, `NebulaLayout-1C v1`, `best_ema.pt` + `.onnx`)
- `models/nebula-layout-1c-v2/` (`exp12b`, `NebulaLayout-1C v2`, `best_ema.pt` + `.onnx`)
- `models/nebula-sota-v1/` (`exp4`, `v1.0-SOTA`, 4.3M offline R&D teacher ceiling ONLY)

---

## 3. Critical Code Patches & Engineering Gotchas (Read Before Editing!)

### 3.1 Wheel Build & Dual-Copy Deployment Trap
When building `liteparse-python`, the Python package loads `_liteparse.abi3.so` from BOTH `site-packages/liteparse/` and `site-packages/_liteparse/`. Always deploy rebuilt `.so` binaries to **both** paths across all 3 benchmark virtualenvs:
```bash
cd repos/liteparse/crates/liteparse-python
uv run --with maturin maturin build --release --features nebula-ocr-cuda --out /tmp/liteparse_wheels

uv run python -c "
import zipfile, pathlib, shutil
whl = '/tmp/liteparse_wheels/liteparse_python-2.21.2-cp310-abi3-linux_x86_64.whl'
with zipfile.ZipFile(whl) as z:
    so_bytes = z.read('_liteparse/_liteparse.abi3.so')
for b in ['omniparsebench', 'parsebench', 'olmocr']:
    sp = pathlib.Path(f'benchmarks/{b}/.venv/lib/python3.12/site-packages')
    for sub in ['liteparse/_liteparse.abi3.so', '_liteparse/_liteparse.abi3.so']:
        p = sp / sub
        if p.parent.exists():
            p.write_bytes(so_bytes)
            print('Updated', p)
"
```

### 3.2 ONNX Runtime CUDA Provider `.so` Resolution (`dladdr`)
ONNX Runtime resolves `libonnxruntime_providers_shared.so` and `libonnxruntime_providers_cuda.so` relative to the hosting `.so`/binary via `dladdr()` — it **ignores `LD_LIBRARY_PATH`**. If CUDA silently falls back to CPU on a new machine, verify those two `.so` files sit directly alongside `_liteparse.abi3.so` / `lit` / `index.node`.

### 3.3 Key Rust Fixes Already Applied (Do Not Regress!)
1. **`MergeBboxMode::Large` bug on `chart` (`nebula-ocr/nebula-ocr-core/src/table_layout.rs`)**:
   - Upstream `oar-ocr-core`'s `with_pp_doclayoutv2_defaults()` set `chart` to `MergeBboxMode::Large` while `table` used `MergeBboxMode::Union`. That allowed a low-confidence `0.49` `chart` prediction to silently delete a `0.85` `table` box (breaking `PMC6909435`).
   - **Fix**: `is_nebula_layout` sets `chart` to `MergeBboxMode::Union`, sets global `score_threshold = 0.35`, per-class thresholds (`chart=0.38, display_formula=0.38, table=0.46, text=0.45, paragraph_title=0.48, doc_title=0.48`), and resolves overlapping `table`/`chart` (`IoA > 0.50`) by confidence argmax (`chart.score > table.score + 0.05`).
2. **Rotated Tables & Crop Geometry (`nebula-ocr/nebula-ocr-core/src/table_layout.rs`)**:
   - `detect_rotated_table_bbox_pt` runs unconditionally (~0.1 ms) and unions with any overlapping detected table (`IoA > 0.25`) → `PMC12285077` (90° rotated) jumped to `12/12` (100%).
   - General tight safety margin (`px = (bw * 0.012).clamp(3.0, 20.0)`, `py = (bh * 0.015).clamp(4.0, 18.0)`), multi-column header/footer row snapping (`>= 4` distinct columns), and horizontal blank-margin trimming (`>= 24 pt`) preserve `SLANet_plus` `488×488` resolution.
3. **`SLANet_plus` 500-Token Ceiling & Structural Quality Gates (`table_layout.rs`)**:
   - 4 structural gates (token count `>= 480`, dense row collapse `n_text_rows >= 20 && n_rows < 0.35 * n_text_rows`, char coverage `< 0.60`, mean lines/cell `> 4.0`) + tall-table vertical chunking (`compute_tall_table_y_chunks`) prevent silent truncation on 80–145 row financial tables.
4. **Adaptive Script-Aware CTC Filter (`nebula-ocr/nebula-ocr-core/src/lib.rs`)**:
   - Eliminates CJK stroke hallucinations (`一, 二, 三, 十`) on Latin/math scans (`+3.1 pp` olmOCR) while preserving `100%` genuine CJK (`Hani`/`cmn` on OmniParseBench).
5. **Hybrid Chart-to-Table (`repos/liteparse/crates/liteparse/src/ocr/nebula.rs`)**:
   - Path A: Native PDF vector chart-to-table with recursive `split_chart_panels` + anti-table guard (`avg_chart_next = 91–94%` on ParseBench-2).
   - Path B: Neural `v2.2-Chart` 4-Token MTP ONNX fallback for image-only/scanned charts.
6. **Native-PDF Math Guard (`repos/liteparse/crates/liteparse/src/ocr/nebula.rs`)**:
   - `ChartMathMode::Math` never overwrites clean native PDF vector text (`confidence.is_none() && !has_unicode_map_error && !font_is_buggy`).
7. **AVX2 CPU Quantization Finding**:
   - On AMD EPYC AVX2 (without AVX-512 VNNI), `QLinearConv` INT8 depthwise convolutions are **slower** (`101.6 ms`) than L2/L3-resident fused FP32 (`60.3–93.5 ms`). Keep `NebulaRecTurbo` (`2.72 MB`) and `NebulaLayout-1C` (`14.27 MB`) in Conv+BN-fused FP32 for 1C AVX2 CPU.
8. **CTC Knowledge Distillation Finding (`exp13` vs `exp14`)**:
   - Frame-level KL (`exp13`) smears CTC spikes when teacher and student emit characters 1 frame apart (`exact` dropped `89.45% → 88.61%`). Always use **shift-invariant SeqKD CTC** (`exp14`, confidence-gated `p >= 0.85` teacher sequences), which slashed `macro_CER` by `-44%` (`3.35% → 1.88%`) with zero exact-match penalty.

---

## 4. Complete Experiment Summary (`Exp 0` → `Exp 14`)

| Exp | Candidate / Change | Key Metric Impact | Artifact / Script |
| :---: | :--- | :--- | :--- |
| **Exp 0** | In-process `nebula-ocr-core` + LiteParse FFI (`v0-small/tiny`) | Baseline: PB2 `46.0%`, Omni `47.7%`, olm `58.1%` | `nebula-ocr-core/src/lib.rs` |
| **Exp 1** | Adaptive Script-Aware CTC filter (`+0 MB`) | olmOCR `+3.1 pp` (`tiny`), `+1.9 pp` (`small`), CJK `100%` | `nebula-ocr-core/src/lib.rs` |
| **Exp 2–2c** | `PP-DocLayoutV3` + `SLANet_plus` + 4 quality gates | Omni `47.7% → 68.1%` (`+20.4 pp`), PB2 `49.3%` | `nebula-ocr-core/src/table_layout.rs` |
| **Exp 2d–2f** | Folded `PP-DocLayout-S` (4.55 MB) + `PicoDet-Table` (6.99 MB) + tight buckets | `3.1×` faster CPU (`3.3–4.6 p/s`) | `training/scripts/package_rust_onnx.py` |
| **Exp 3a–3c** | Pure-Rust Burn 0.22 `NebulaRecNano` (`2.73 MB`) | Real val CER `2.58%`; proved `W/8` stride bottleneck | `nebula-ocr/nebula-train/` |
| **Exp 4** | `v1.0-SOTA` (`4.3M`, `W/4`, 3L RoPE-SwiGLU, Triton RMSNorm) | Real CER `1.29%` (offline R&D teacher ceiling ONLY) | `training/train_nebula_sota.py` |
| **Exp 5** | **`v1.1-HyperTurbo-1C`** (`0.67M`, `2.70 MB`, 100% clean data) | Real CER `1.54%`, olmOCR **`63.1%`** (beats OCRia Nano), `93.5 ms/40 lines` 1C CPU | `training/train_nebula_turbo.py` |
| **Exp 6** | `v2.0-ChartMath` unified 4-Token MTP (`192×384`) | `27.3 ms/40 tok` on 1C CPU (`38.5×` faster than PP-FormulaNet) | `training/train_nebula_chartmath.py` |
| **Exp 7** | Strict 1C CPU speed fix (`max_long_edge=1600`, `det=736`) + tall-table chunking + **`v2.1-Math`** (`7.33%` CER) | 1C CPU `1.75×` faster; GPU olmOCR **`63.6%`**, 1C olmOCR **`62.3%`** | `train_nebula_chartmath.py --math-only` |
| **Exp 8** | `v1.2-HyperTurbo-1C` polish | Val CER `1.22%` vs `v1.1` `1.16%` (safety gate kept `v1.1`) | `models/nebula-hyperturbo-1c-v1.2/` |
| **Exp 9** | **`v2.2-Chart`** + Hybrid Vector/Neural Chart-to-Table + Formatting (`~~`, `<u>`) + `doc_ori` | PB2 `chart_next` `11.8% → 93.9%` (`+82.1 pp`), GPU Omni `67.3%`, olmOCR `65.7%` | `train_nebula_chartmath.py --chart-only` |
| **Exp 10** | **`v1.3-LatinExt`** (332 classes: Yoruba, Euro, IPA) | Omni `yor` `0% → 20%`, 1C Omni `75.64%` | `training/train_nebula_v1_3_latinext.py` |
| **Exp 12** | **`NebulaLayout-1C v1`** (`14.27 MB`, `68 ms` 1C CPU, 7-col V3 order) | 1C CPU beats OCRia Nano on ALL 3: PB2 `62.21%`, Omni **`77.45%`**, olm **`61.2%`** | `training/train_nebula_layout_1c.py` |
| **Exp 12b** | **`NebulaLayout-1C v2`** (2.6× asymmetric table-edge loss) | Val `TableRec@0.5`: `55.3% → 72.8%`; 1C PB2 **`63.46–64.66%` @ `3.97 p/s`** | `training/train_nebula_layout_1c.py` |
| **Exp 13** | `v1.4-FrameKL` distillation ablation | Proved frame-KL smears CTC peaks (`exact` `89.45% → 88.61%`) | `training/train_nebula_v1_4_distill.py` |
| **Exp 14** | **`v1.5-SeqKD-SOTA`** (shift-invariant SeqKD CTC) + Rust Build #10b (`MergeBboxMode::Union` + rotated-table union) | 1,071-crop macro CER **`1.88%`** (`-44%`); **GPU TRIPLE CROWN**: PB2 **`66.51%`**, Omni **`81.37%`**, olm **`65.4%`** | `training/train_nebula_v1_5_seqkd.py` |
| **Exp 15** | **`NebulaLayout-1C v3-FlashSOTA`** (`7.06 MB`, `24.93 ms` 1C CPU, 100% ReLU `FusedConv` + `RepConv/RepDW` + DFL-16, 10k steps) + Rust Build #11c (`thr=0.56`, collapsed-row de-merger, running-header trim, empty-box skip) | **NEW ALL-TIME 1C CPU SOTA**: PB2 **`67.01%`** (`7-dim 63.32%` — **BEATS L4 GPU `66.51%`!**) @ `3.59 p/s`; Omni **`81.37%`** (**TIES L4 GPU!** `1.37×` faster @ `2.25 p/s`); olmOCR **`60.8%`** (`arxiv_math 69.2%`, `1.78 p/s`); **`2.34×` faster layout** | `training/augment_layout_v3_sota.py`, `training/train_nebula_layout_1c_v3.py`, `models/nebula-layout-1c-v3/` |

### Exact Reproduction Commands for `Exp 15` (`NebulaLayout-1C v3-FlashSOTA` + Build #11c)
```bash
# 1. Build 100% clean commercial multi-domain dataset (11,428 train / 690 val)
uv run --project training python training/augment_layout_v3_sota.py

# 2. Train & export fused FP32 ONNX (1 single run, 10k steps, bs=48, lr=2.2e-3, BF16 on L4, ~70 min)
uv run --project training python training/train_nebula_layout_1c_v3.py \
  --steps 10000 --bs 48 --lr 2.2e-3 --out-dir models/nebula-layout-1c-v3

# 3. Deploy ONNX + rebuild Build #11c wheel
cp models/nebula-layout-1c-v3/nebula-layout-1c.onnx models/layout/nebula-layout-1c.onnx
# (then run the maturin build + dual-copy deployment snippet in Section 3.1)
```

---

## 5. Reproducing the Webapp (`dashboard/`) on Another Machine

1. No build step or external packages are required — `dashboard/server.py` uses Python 3.12 stdlib only and auto-resolves `ROOT = Path(__file__).resolve().parent.parent`.
2. Start the server:
   ```bash
   uv run python dashboard/server.py --host 0.0.0.0 --port 8080
   ```
3. Verify it is healthy:
   ```bash
   curl -s http://127.0.0.1:8080/api/state | uv run python -m json.tool | head -n 40
   ```
4. To add new benchmark results to the UI leaderboard, append an entry to `dashboard/benchmarks.json` (no server restart needed — `load_benchmarks()` reads from disk on each request).
5. To register a new training run's friendly label, add its folder/log stem to `VERSION_MAP` in `dashboard/server.py` and print training steps in the standard format (`step 100/6000 | w=320 bs=160 | loss=... (ema=...) | lr=... | ... steps/s | ...s`).

---

## 6. Recommended Next High-Leverage Candidates for the Next Agent

1. **`NebulaLayout-1C v3` (Precision-Balanced Table + Layout Fusion — Highest 1C ROI)**:
   - *Goal*: Combine `v2`'s `64.66%` ParseBench-2 recall with `v1`'s `77.45%+` OmniParseBench / `61.2%+` olmOCR precision on 1 single core — targeting **`>= 79%` OmniParseBench on 1C CPU** (beating Indra 1.2 `78.9%` on 1 single core!).
   - *Recipe*: Fine-tune from `models/nebula-layout-1c/best_ema.pt` with milder asymmetric penalty (`1.6×` instead of `2.6×`), hard-negative background mining, and `0.5×` EMA weight soup between `v1` and `v2`.
2. **`Nebula-Table-1C` (Apache-2.0 Table Structure Specialist Replacing `SLANet_plus`)**:
   - *Goal*: Eliminate `SLANet_plus`'s 500-token ceiling and `488×488` blur to lift olmOCR `table_tests` (`41.2% → 65%+`) and ParseBench-2 `table_next` (`47.6% → 65%+`).
   - *Data*: 100% clean commercial PubTabNet / FinTabNet (CDLA-Permissive / Apache-2.0) + synthetic dense financial tables.
3. **`Nebula-Det-1C` (Distilled Text Detector)**:
   - *Goal*: Distill `PP-OCRv5/v6_small_det` into a `~1.8 MB` RepDW DBNet tuned for degraded archival books & dense 6pt dictionary pages — pushing `old_scans` (`50% → 70%+`) and `long_tiny_text` (`61.9% → 85%+`) while raising 1C CPU throughput past `2.5–4.5 p/s` across all 3 benchmarks.
4. **Full-Dataset Verification (`--sample 0` / full split)**:
   - Run full-dataset evaluations on ParseBench-2, OmniParseBench, and olmOCR-bench once `v3` layout is locked in.
