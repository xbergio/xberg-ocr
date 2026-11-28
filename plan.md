# `nebula-ocr` Roadmap: Tiny, Fast, SOTA, Commercial-Safe OCR

> **North Star**: Build **`nebula-ocr`**, a **tiny, fast, SOTA Doc2MD OCR suite** running **100% in-process inside LiteParse** via ONNX Runtime (no separate HTTP server/daemon), built strictly on **Apache-2.0 / MIT** licensed code, weights, teachers, and data.

---

## 1. Non-Negotiable Constraints

1. **Strict License Policy (Apache-2.0 / MIT Only)**:
   - Allowed: **Apache-2.0**, **MIT**, **BSD-2/3-Clause**, **CC0 / Public Domain** (for raw synthetic/public documents).
   - Strictly forbidden: OpenRAIL-M, revenue-capped weights (e.g., `ocria-nano`, Indra), CC-BY-NC / non-commercial datasets, GPL/AGPL code or weights.
   - Verify exact license metadata before ingesting any new model checkpoint or training dataset.
2. **In-Process Execution**:
   - No HTTP server, no background daemon, no IPC round-trip.
   - Direct Rust crate (`nebula-ocr-core`) stitched into LiteParse (`OcrBackend::NebulaOcr*`) with native PyO3 and N-API bindings.
3. **Tiny Footprint & High Throughput**:
   - Core OCR (`det + rec`): target **≤ 4–6 MB FP32** (**≤ 3 MB INT8**), `< 1 GB` VRAM on NVIDIA L4, high throughput on both L4 GPU and 16-thread CPU.
   - Modular add-ons (table / layout / formula) triggered only when needed so simple text pages stay ultra-fast.
4. **Reproducibility & Ablation Discipline**:
   - Every phase/experiment is evaluated on the exact same benchmarks and logged with configs, datasets, hyperparameters, metrics, and reproduction commands in `experiments/experiment_log.md`.
   - Zero benchmark test-set leakage into any training or distillation dataset.

---

## 2. Verified Commercial-Safe Stack Inventory

| Layer | Component | License | Footprint | Workspace Path |
|---|---|---|---|---|
| Host Parser | `run-llama/liteparse` (v2.21.2, patched in-process) | **MIT** | — | `repos/liteparse` |
| Inference Core | `oar-ocr` / `oar-ocr-core` + `ort 2.0.0-rc.15` + ORT CUDA 13 | **Apache-2.0 / MIT** | — | `repos/oar-ocr`, `nebula-ocr/` |
| Base OCR (Tiny) | `PP-OCRv6_tiny` (`det` 1.7 MB + `rec` 4.3 MB + `.pdparams`) | **Apache-2.0** | **6.0 MB** | `models/nebula-ocr-v0/`, `models/base/pp-ocrv6-train/` |
| Base OCR (Small / Teacher) | `PP-OCRv6_small` (`det` 9.5 MB + `rec` 21.0 MB + `.pdparams`) | **Apache-2.0** | **30.5 MB** | `models/nebula-ocr-v0/`, `models/base/pp-ocrv6-train/` |
| Table Structure | `SLANet_plus` (`slanet_plus.onnx` + `table_structure_dict_ch.txt`) | **Apache-2.0** | **7.5 MB** | `models/layout/` |
| Layout Detector (Teacher / Full) | `PP-DocLayoutV3` (`pp-doclayoutv3.onnx`) | **Apache-2.0** | 124 MB | `models/layout/` |
| VLM Teacher (Offline Only) | `Qwen/Qwen2.5-VL-7B-Instruct` | **Apache-2.0** | 16 GB | `models/teacher/Qwen2.5-VL-7B-Instruct/` |
| Training Stack | `PaddleOCR` / `PaddlePaddle` | **Apache-2.0** | — | `repos/PaddleOCR` |

---

## 3. Baseline Reference (`nebula-ocr-v0`, 20-Page Stratified Subsets)

Full details in `experiments/experiment_log.md`.

| Benchmark (20-Page Subset) | `v0-tiny` (6.0 MB) | `v0-small` (30.5 MB) | Key Breakdown & Bottlenecks |
|---|---:|---:|---|
| **ParseBench 2** (5-dim mean) | **46.22%** | **46.03%** | text 43.6% · fmt 63.9–64.9% · **table 25.5%** · **chart 11.8%** · forms 85.3% |
| **OmniParseBench** (overall) | **46.81%** | **47.65%** | text 50.0–52.5% · **tables 2.94%** · layout 87.5% |
| **olmOCR-bench** (overall) | **53.5% ± 7.9%** | **58.1% ± 7.8%** | arxiv 69.2% · hdr/ftr 57.1% · tiny 81–85.7% · multicol 92.9% · **scans 22.2–38.9%** · **math 0.0%** · **tables 35.3–41.2%** |
| **L4 GPU Speed / Peak VRAM** | **5.88 p/s · 1.08 GB** | **4.04 p/s · 2.40 GB** | ParseBench 2 throughput |
| **CPU 16T Speed** | **6.15 p/s** | **2.90 p/s** | ParseBench 2 throughput |

### Root Causes of `v0` Gaps
1. **Tables (`2.94%` OmniParseBench / `25.5%` ParseBench 2 / `35–41%` olmOCR)**: `v0` runs detection+recognition only; LiteParse falls back to spacing heuristics instead of a learned table structure grid (`ParsedPage.model_tables`).
2. **Degraded Old Scans (`22.2%` tiny / `38.9%` small on olmOCR)**: Spurious CJK stroke hallucinations (`一`, `二`, `三`, `十`, `有`, `仓`) on noisy Latin scans/rules, plus tiny recognizer sensitivity to blur/skew/low-contrast ink.
3. **Math / Equations (`0.0%` on olmOCR)**: Line-level CRNN cannot output multi-line/2D LaTeX structure.
4. **Tiny vs. Small Gap (`53.5%` vs `58.1%` on olmOCR)**: `PP-OCRv6_tiny` loses accuracy on degraded scans and dense tiny text due to smaller capacity and a large 6,904-char multilingual softmax head.

---

## 4. Phased Implementation Plan

### Phase 1 — Experiment 1: Adaptive Script-Aware CTC Decoding (`+0 MB`)
- **Goal**: Eliminate spurious CJK hallucinations (`一`, `二`, `三`, `十`, `有`, `仓`) on Latin scans, math rules, and table lines with **zero regression** on genuine CJK documents (e.g., OmniParseBench `Hani`/`cmn` stays 100%).
- **Implementation (`nebula-ocr/nebula-ocr-core/src/lib.rs`)**:
  - Build a token script lookup table at engine startup matching `CTCLabelDecode::from_string_list(Some(&char_dict), true, false)` (`0 = blank`, `1..=N = dict`, `N+1 = ' '`).
  - Before `rec.postprocess(&preds, false)`, inspect each batch item's greedy CTC path over `preds: Array3<f32>` (`[B, T, V]`):
    - Skip filtering if `lang` explicitly requests CJK (`zh`, `ja`, `ko`, `ch`, `chi`, `jpn`, `kor`, `cjk`) or `NEBULA_OCR_SCRIPT_FILTER=off`.
    - In `Adaptive` mode (default): suppress CJK logits (`f32::NEG_INFINITY`) for a line crop when CJK tokens are purely stroke-confusable (`一`, `二`, `三`, `十`, `口`, `丨`, etc., `< 3` chars or `< 0.90` conf), or an isolated low-confidence CJK glyph (`n_cjk == 1 && conf < 0.92`), or `< 20%` stray glyphs inside a predominantly Latin line (`n_non_cjk_alnum >= 3 && conf < 0.95`).
    - Support `NEBULA_OCR_SCRIPT_FILTER=strict_latin` for pure Latin deployments.
  - Add unit tests verifying Latin noise suppression AND preservation of real Chinese/Japanese/Korean phrases (including mixed `"2024年"`).
- **Verification**: Rebuild bindings + `liteparse` wheel, re-run 20-page subsets across all 3 benchmarks (`small` + `tiny`), log deltas in `experiments/experiment_log.md`.

---

### Phase 2 — Experiment 2: In-Process Apache-2.0 Layout & Table Structure Engine
- **Goal**: Plug Apache-2.0 table & layout models directly into LiteParse's native `ParsedPage.model_tables` (`ModelTable { bbox, grid: Grid }`) and `ParsedPage.model_blocks` (`ModelBlock { bbox, class, text }`).
- **Why this works natively**:
  - `repos/liteparse/crates/liteparse/src/markdown_layout/classify.rs:285-370` already consumes `page.model_tables`, removes duplicate raw lines via character-multiset matching, absorbs header bands, and emits `Block::MergedTable` (clean Markdown pipe tables or HTML `<table>` with `colspan`/`rowspan`).
  - `oar-ocr-core` already ships `LayoutDetectionPredictor` (`pp-doclayoutv3.onnx`) and `TableStructureRecognitionPredictor` (`slanet_plus.onnx` + `TableStructureDecode`).
- **Implementation**:
  1. Add `NebulaTableLayoutEngine` in `nebula-ocr-core`:
     - Detect table & layout regions with `LayoutDetectionPredictor` (`pp-doclayoutv3.onnx`) or a lightweight fast table-region detector for tiny mode.
     - Crop each detected table region → run `TableStructureRecognitionPredictor` (`slanet_plus.onnx`, **7.5 MB**) → parse HTML structure tokens (`<tr>`, `<td>`, `rowspan`, `colspan`, `<thead>`) and cell boxes.
     - Assign page text items (both born-digital PDF spans AND OCR `OcrRegion`s) into predicted table cells via IoU / center containment, producing LiteParse-compatible `Grid { cells: Vec<GridCell>, head_rows, n_rows, n_cols }`.
     - Map layout labels into LiteParse's 13 `BLOCK_CLASSES` (`Text`, `Heading`, `Title`, `PageHeader`, `PageFooter`, `List`, `Table`, `Caption`, `Footnote`, `Formula`, `Code`, `FigureText`, `KeyValue`).
  2. Wire into `repos/liteparse/crates/liteparse/src/parser.rs` (around `model_tables` hook) behind clean configuration (`NEBULA_OCR_TABLE_MODE=auto|slanet|off`).
  3. Benchmark both:
     - **Full mode**: `nebula-ocr-small` + `PP-DocLayoutV3` + `SLANet_plus`.
     - **Tiny fast mode**: `nebula-ocr-tiny` + lightweight table trigger + `SLANet_plus` (**~13.5 MB total**).
- **Expected Impact**:
  - OmniParseBench `tables`: `2.94%` → **50%–75%+**
  - ParseBench 2 `table_next`: `25.5%` → **55%–70%+**
  - olmOCR-bench `tables`: `35.3%–41.2%` → **65%+**
- **Verification**: Run all 3 benchmarks (GPU & CPU 16T), record accuracy + latency + VRAM in `experiments/experiment_log.md`.

---

### Phase 3 — Experiment 3: `nebula-ocr-v1-tiny` Knowledge Distillation & Fine-Tuning (NVIDIA L4)
- **Goal**: Train a custom **Apache-2.0** `nebula-ocr-v1-tiny` (`det` ~1.7 MB + `rec` ~3–4.3 MB) that matches or surpasses `PP-OCRv6_small` (30.5 MB) on degraded scans, dense tables, tiny footnotes, and technical PDFs.
- **Step 3.1 — Clean Commercial-Safe Training & Distillation Corpus (Zero Benchmark Leakage)**:
  - **Synthetic Doc2MD Generator** (`scripts/gen_synth_doc2md.py`, 100% MIT/Apache-2.0):
    - Render multi-column pages, dense financial/scientific tables, forms, tiny 6–8pt footnotes, superscripts/subscripts, currency/math symbols using open fonts (Liberation, DejaVu, Noto, Computer Modern).
    - Apply realistic document scan augmentations: Gaussian/motion blur, JPEG compression, low-DPI downscale/upscale, rotation/skew (`±3°`), bleed-through, uneven lighting, salt-and-pepper speckle, and table ruling lines clipping text edges.
  - **Public Permissive PDF Pages**:
    - Only Apache-2.0 / MIT / CC0 / US-Gov Public Domain PDFs (e.g., SEC EDGAR filings, Federal Register, CC0/CC-BY arXiv papers, public-domain historical scans) — hash-deduplicated against all 3 benchmark datasets to guarantee **zero leakage**.
  - **Offline Multi-Teacher Distillation** (`scripts/distill_teacher.py`):
    - Run local **`Qwen/Qwen2.5-VL-7B-Instruct`** (Apache-2.0) + **`PP-OCRv6_small`** (Apache-2.0) on hard line/page crops.
    - Keep high-agreement pseudo-labels (and store `PP-OCRv6_small` soft CTC logits for logit distillation).
- **Step 3.2 — Student Recognizer Training (`nebula_tiny_rec`)**:
  - Isolated `uv` training venv with PaddlePaddle GPU + `repos/PaddleOCR`.
  - Initialize from `models/base/pp-ocrv6-train/PP-OCRv6_tiny_rec_pretrained.pdparams` (Apache-2.0).
  - Train two variants and ablate:
    1. **Multilingual Tiny (`v1-tiny-multi`)**: Keep 6,904-char dict, fine-tune with CTC + KL-divergence KD from `PP-OCRv6_small_rec` + hard-scan augmentations.
    2. **Pruned Doc2MD Latin+Symbol Tiny (`v1-tiny-en`)**: Prune vocabulary from 6,904 → ~1,500 chars (ASCII, Latin-Extended, Greek, math/currency/punctuation, box symbols) — cuts final FC head by **~65%**, shrinks ONNX below **3.5 MB**, speeds up decoding, and eliminates cross-script confusion.
- **Step 3.3 — Student Detector Training (`nebula_tiny_det`)**:
  - Initialize from `models/base/pp-ocrv6-train/PP-OCRv6_tiny_det_pretrained.pdparams` (Apache-2.0).
  - Fine-tune on tight table-cell boxes (preventing adjacent column merges) + small-font / degraded-scan crops.
- **Step 3.4 — Export & Verify**:
  - Export via Paddle → ONNX (`models/nebula-ocr-v1/`), run parity check against Paddle outputs, benchmark across all 3 suites, and log full training recipes/hyperparameters/metrics in `experiments/experiment_log.md`.

---

### Phase 4 — Experiment 4: Tiny Formula Recognition & Tiny Layout Distillation
- **Goal**: Close the remaining `math: 0.0%` gap on olmOCR-bench AND eliminate the 124 MB `PP-DocLayoutV3` dependency in tiny mode.
- **Step 4.1 — On-Demand Apache-2.0 Tiny Formula Head**:
  - Audit and test compact **Apache-2.0 / MIT** formula recognizers (e.g., PaddleOCR's Apache-2.0 `PP-FormulaNet-S` — verify exact license before use) OR distill a tiny encoder-decoder LaTeX recognizer from `Qwen2.5-VL-7B-Instruct` on synthetic LaTeX crops.
  - Trigger **only** on layout boxes classified as `Formula` → **0 ms overhead** on non-math pages.
- **Step 4.2 — Tiny Layout Detector (`≤ 10–15 MB`)**:
  - Either adopt an official Apache-2.0 tiny layout model (e.g., `PP-DocLayout-S` / PicoDet-based Apache-2.0 checkpoint) OR distill `PP-DocLayoutV3` (124 MB teacher) into a lightweight **Apache-2.0** detector (~6–10 MB ONNX) covering LiteParse's key classes (`Table`, `Formula`, `Heading`, `Header/Footer`, `Figure`, `Text`).

---

### Phase 5 — Experiment 5: Quantization, Throughput Optimization & Full Benchmark Suite
- **Goal**: Maximize speed and minimize memory/disk footprint while retaining ≥ 99% of FP32 accuracy.
- **Optimizations**:
  1. **INT8 QDQ Quantization** (`onnxruntime.quantization`, MIT) calibrated on representative Doc2MD pages:
     - Target: `nebula-v1-tiny-int8` core (`det + rec`) **≤ 3 MB**, CPU 16T **> 10 pages/sec**.
  2. **FP16 + Optimized Bucketing / Batching on L4 GPU**:
     - Target: **> 12–15 pages/sec** end-to-end with **< 1 GB VRAM**.
  3. **Table Model Compression**:
     - Test INT8/FP16 quantization of `slanet_plus.onnx` (7.5 MB → ~2.5 MB INT8).
- **Final Full-Scale Evaluation**:
  - Run **full** (non-subset) ParseBench 2, OmniParseBench, and olmOCR-bench evaluations.
  - Produce final Pareto report (Size vs. Accuracy vs. GPU p/s vs. CPU p/s vs. Peak VRAM) comparing `v0-tiny`, `v0-small`, `v1-tiny`, `v1-tiny-int8`, and `v1-small`.

---

## 5. Success Targets (`nebula-ocr-v1-tiny`)

| Metric | `v0-tiny` Baseline | `v1-tiny` Target |
|---|---:|---:|
| License | Apache-2.0 / MIT | **100% Apache-2.0 / MIT** |
| Core Size (`det + rec`) | 6.0 MB (FP32) | **≤ 4–6 MB FP32 / ≤ 3 MB INT8** |
| Full Tiny Suite (`det + rec + tiny layout + slanet`) | — | **≤ 15–20 MB FP32 / ≤ 10 MB INT8** |
| Peak L4 VRAM | 1.08 GB | **< 1.0 GB** |
| Throughput (L4 GPU / 16T CPU) | 5.88 / 6.15 p/s | **> 10 p/s GPU / > 8 p/s CPU** |
| ParseBench 2 (5-dim mean) | 46.22% | **65%+** |
| OmniParseBench (overall / tables) | 46.81% / 2.94% | **70%+ / 60%+** |
| olmOCR-bench (overall) | 53.5% | **75%+** |

---

## 6. Quick Operational Cheat Sheet (When Resuming)

- **Separate Cargo target dirs** (avoid lock contention):
  - `nebula-ocr`: `CARGO_TARGET_DIR=$HOME/nebula-ocr/nebula-ocr/target`
  - `liteparse`: `CARGO_TARGET_DIR=$HOME/nebula-ocr/repos/liteparse/target`
- **Refresh `liteparse` wheel in all 3 benchmark venvs after rebuilding `dist/wheels/liteparse-2.21.2-cp310-abi3-linux_x86_64.whl`**:
  ```bash
  cd ~/nebula-ocr/benchmarks/parsebench && uv lock --upgrade-package liteparse && uv sync --reinstall-package liteparse
  cd ~/nebula-ocr/benchmarks/omniparsebench && uv lock --upgrade-package liteparse && uv sync --reinstall-package liteparse
  cd ~/nebula-ocr/benchmarks/olmocr && uv pip install --force-reinstall --no-deps ~/nebula-ocr/dist/wheels/liteparse-2.21.2-cp310-abi3-linux_x86_64.whl
  ```
- **Next Immediate Action on Resume**:
  1. Implement **Phase 1** (Adaptive Script-Aware CTC Decoding in `nebula-ocr/nebula-ocr-core/src/lib.rs`) + unit tests + benchmark & log.
  2. Implement **Phase 2** (`NebulaTableLayoutEngine` using `pp-doclayoutv3.onnx` + `slanet_plus.onnx` wired into `repos/liteparse/crates/liteparse/src/parser.rs` → `ParsedPage.model_tables` / `model_blocks`) + benchmark & log.
