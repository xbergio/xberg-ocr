# NebulaOCR `prod_v1` — Unified 1-Core CPU INT8 Document OCR Engine

**100% Apache-2.0 · `21.79 MB` Total INT8 (`20.04 MB` Core) · `0 MiB` VRAM · Strict 1-Core / 1-Thread CPU**

`NebulaOCR prod_v1` packages all **7 OCR pillars** (Layout + Reading Order, Text Detection, Printed/Scanned EN + Handwriting + Ultra-Tiny Text, 5-Script Multilingual, Tables + Cell Quads, Charts → Markdown, and Printed/Archival LaTeX Math) into **one self-contained model bundle** with lazy ONNX routing, zero GPU requirement, and zero VLM autoregressive overhead on plain prose.

---

## Quick Start (One Command)

### 1. Minimal Dependencies (No PyTorch / No GPU Required)
```bash
pip install onnxruntime numpy pillow
# Optional (only if loading via Hugging Face AutoModel):
# pip install transformers huggingface_hub
```

### 2. One-Command CLI
```bash
# Full page -> Markdown (auto-routes Layout, Text Lines, Tables, Charts, and Math)
python prod_v1/nebula_ocr.py page.png

# Full page -> structured JSON + ultra-fast 1.75 MB English-only CTC slice (3.6 ms/line)
python prod_v1/nebula_ocr.py page.png --fast-en --json

# Direct crop modes
python prod_v1/nebula_ocr.py line.png  --mode line
python prod_v1/nebula_ocr.py table.png --mode table
python prod_v1/nebula_ocr.py chart.png --mode chart
python prod_v1/nebula_ocr.py eq.png    --mode math
```

### 3. One-Line Python API (Pure ONNX Runtime)
```python
from prod_v1.nebula_ocr import NebulaOCR

ocr = NebulaOCR("./prod_v1", threads=1, fast_en=False)

markdown = ocr.ocr("page.png")         # Full page -> Markdown string
result   = ocr.parse("page.png")       # Structured JSON (blocks, bboxes, order, timings)

# Direct single-task calls:
line  = ocr.recognize_line("line.png") # {"text": ..., "ms": ...}
table = ocr.parse_table("table.png")   # {"html": ..., "cell_boxes": [...], "ms": ...}
chart = ocr.parse_chart("chart.png")   # {"markdown": ..., "ms": ...}
math  = ocr.parse_math("eq.png")       # {"latex": ..., "ms": ...}
```

### 4. Hugging Face `AutoModel` Interface (1-Model Load)
```python
from transformers import AutoModel

model = AutoModel.from_pretrained("./prod_v1", trust_remote_code=True)
markdown = model.ocr("page.png")
result   = model.parse("page.png")
```
*(Also works directly from a Hugging Face Hub repo ID once uploaded: `AutoModel.from_pretrained("your-org/nebula-ocr-1c", trust_remote_code=True)`.)*

---

## Architecture & Bundle Contents (`21.79 MB` Total INT8)

Instead of a slow full-page autoregressive VLM (`10–40 s/page` on 1-core CPU), `prod_v1` uses **4 domain-matched INT8 ONNX engines** behind a single lazy router. Models are loaded into RAM **only if a page actually contains that element** (a plain invoice never loads `Struct` or `Math`):

| Component | Weight File(s) | INT8 Size | Architecture | Tasks Covered |
| :--- | :--- | :---: | :--- | :--- |
| **1. `NebulaPage-1C v2`** | `weights/page_int8.onnx` | **`3.84 MB`** | `640×640` 100% ReLU `RepConv+RepDW+3L Global2D` shared trunk + Layout25/Order + DBNet++ TextDet | 25-class Layout, Reading Order, Text-Line Detection |
| **2. `NebulaRead-1C v2`** | `weights/read_int8.onnx`<br>`weights/read_en_int8.onnx` *(optional fast slice)* | **`3.00 MB`**<br>`1.75 MB` | `48×W` anisotropic `RepConv+RepDWSep+SE` + `L=3` Looped Transformer + `DWConv1d(k=5)` CTC | Printed/Scanned EN, Skew, IAM Handwriting, 6–9pt Ultra-Tiny, Latin-Ext, 5 Scripts (`Latn/Hans/Deva/Arab/Jpan`) |
| **3. `NebulaStruct-1C v2`** | `weights/struct_enc_int8.onnx`<br>`weights/struct_dec_int8.onnx` | **`5.63 MB`**<br>(`1.97 + 3.65`) | `488×488` `RepConv+SE+L=2 Global2D` Encoder + `2×2` Looped-KV 4-Token MTP + 8-Coord Quad Decoder | Tables HTML + Cell Quads (`<TASK_TABLE>`), Charts → Markdown (`<TASK_CHART>`) |
| **4. `NebulaMath-v2.3`** | `weights/math_enc_int8.onnx`<br>`weights/math_dec_int8.onnx` | **`7.57 MB`**<br>(`1.97 + 5.60`) | `384×192` `stride=16` Vision Encoder + `K=4` MTP LaTeX Decoder (`vocab=768`) | Printed Im2LaTeX & 1900s Archival Calculus LaTeX |
| **Total Bundle** | **7 ONNX graphs + vocabs** | **`21.79 MB`** (`20.04 MB` core) | **0 MiB VRAM · Pure CPU INT8** | **All 7 Document OCR Pillars** |

```text
prod_v1/
├── README.md
├── manifest.json                 # Complete model & routing metadata
├── config.json                   # Hugging Face AutoConfig/AutoModel registration
├── configuration_nebula_ocr.py   # NebulaOCRConfig
├── modeling_nebula_ocr.py        # NebulaOCRModel (AutoModel.from_pretrained wrapper)
├── nebula_ocr.py                 # Standalone zero-PyTorch ONNX engine + CLI
├── vocabs/
│   ├── layout_classes.json       # 25 DocLayout classes
│   ├── nebula_read_dict.txt      # 5,146 unified CTC tokens (space at exact idx 331)
│   ├── nebula_read_en_dict.txt   # 332 EN/Latin-Ext CTC tokens
│   ├── nebula_struct_vocab.json  # 823 unified Table+Chart MTP tokens
│   └── chartmath_vocab.json      # 768 LaTeX & Markdown BPE tokens
└── weights/
    ├── page_int8.onnx            # 3.84 MB
    ├── read_int8.onnx            # 3.00 MB
    ├── read_en_int8.onnx         # 1.75 MB
    ├── struct_enc_int8.onnx      # 1.97 MB
    ├── struct_dec_int8.onnx      # 3.65 MB
    ├── math_enc_int8.onnx        # 1.97 MB
    └── math_dec_int8.onnx        # 5.60 MB
```

---

## Verified Strict 1-Core / 1-Thread CPU Benchmarks

All latencies below were measured on **Strict 1C/1T CPU (`intra_op_num_threads=1, inter_op_num_threads=1`, `0 MiB` VRAM)** using ONNX Runtime `CPUExecutionProvider`.

### 1. Page Layout + Reading Order + Text Detection (`NebulaPage-1C v2`, `3.84 MB` INT8)
| Metric / Suite | `NebulaPage-1C v2` (INT8) | Legacy Baselines |
| :--- | :---: | :--- |
| **1C/1T CPU Latency (Layout + TextDet combined)** | **`55.62 ms/page`** | Legacy `Layout-v3 + Det-v2`: `62.34 ms` (`8.01 MB`) · `PP-DocLayout-S + pp-ocrv6_tiny_det`: `85.0 ms` |
| **Layout (`690` held-out pages)** | **`AllF1 = 63.2%`**, **`ChtF1 = 97.4%`**, `FrmF1 = 95.1%`, `TblF1 = 68.7%`, **`mIoU = 0.876`** | Ties `NebulaLayout-1C v3` `AllF1 = 63.2%`, beats `ChtF1` by `+1.2 pp` & `mIoU` by `+0.003` |
| **TextDet Clean (`120` pages)** | **`boxF1 = 80.27%`**, `pixF1 = 86.18%` | Beats standalone `NebulaDet-1C v2` (`79.04%`) by **`+1.23 pp`** |
| **TextDet Archival/Skew (`120` pages)** | **`boxF1 = 72.90%`**, `pixF1 = 83.07%` | Beats `pp-ocrv6_tiny_det` (`45.74%`) by **`+27.16 pp`** |

### 2. Text Recognition (`NebulaRead-1C v2`, `3.00 MB` Full / `1.75 MB` EN Slice INT8)
| Suite | CER (↓) | Strict 1C/1T CPU Speed | Notes |
| :--- | :---: | :---: | :--- |
| **`REAL_VAL` (`1,071` real commercial crops, bucketed)** | **`4.21%`** (`68.91%` exact) | **`3.61 ms/line`** (`w=320`, EN slice) | Zero-copy `[0:332]` slice, exact `space_id=331` |
| **`LATINEXT` (`200` Yoruba / IPA / Euro scan)** | **`4.31%`** | `~5.0 ms/line` | Full diacritics & symbols |
| **`ULTRA_TINY` (`300` low-DPI 6–9pt lines)** | **`9.11%`** (`9.95%` INT8) | **`7.64 ms/line`** (`w=640`, EN slice) | Handles 10–17px native font upscales |
| **`IAM_HW` (`600` held-out handwritten lines)** | **`19.34%`** | `~7–10 ms/line` | Real cursive & print handwriting |
| **`5-SCRIPT` (`250` balanced wide lines, INT8)** | **`9.11%`** | **`10.71 ms/line`** | `Latn 5.6%` · **`Hans 7.2%`** (beats `World-v4` `8.08%`) · `Deva 5.0%` · `Arab 19.4%` · `Jpan 8.8%` |

### 3. Tables + Cell Quads & Charts (`NebulaStruct-1C v2`, `5.63 MB` INT8)
- **Verified `BitExact(K=1 == K=4)`: `3/3` tasks (100% lossless 4-token self-speculative MTP decoding)**

| Task / Suite | Accuracy | Strict 1C/1T CPU Speed | Comparison vs Baseline |
| :--- | :---: | :---: | :--- |
| **Tables Clean (`ExactGT`)** | **`92.95%` Sim** · `66.8%` BoxIoU | **`30–48 ms/crop`** (`3.92 tok/step`) | `1.5×–2.3×` faster than `SLANet+` (`69.8 ms`, `7.50 MB`) |
| **Tables Archival / Skewed** | **`88.83%` Sim** · **`59.1%` BoxIoU** | **`47.9 ms/crop`** | **`+15.76 pp` Sim** & **`+21.3 pp` BoxIoU** over `SLANet+` (`73.07%` / `37.8%`) |
| **Charts → Markdown** | **`13.04%` CER** (`13.89%` @ 20k) | **`34.1 ms/crop`** (`3.09 tok/step`) | **`-51.35 pp` CER** over `NebulaChart-v2.4` (`64.39%`) |

### 4. Printed & Archival Math (`NebulaMath-v2.3`, `7.57 MB` INT8 Enc + Dec)
| Suite | Accuracy | Strict 1C/1T CPU Speed | Notes |
| :--- | :---: | :---: | :--- |
| **Archival Calculus (`30` degraded equations, INT8 Enc+Dec)** | **`0.85%` CER (`90.0%` exact)** *(full val `3.78%` CER)* | **`~38–66 ms/eq`** (`~3.6 tok/step`) | `stride=16` (`384×192`) resolves stacked fractions, integrals & subscripts cleanly |
| **Real Im2LaTeX (held-out val)** | **`7.14%` CER** | `~66 ms/eq` | Preserved intact via dedicated `stride=16` encoder |

### 5. Strict 1-Core / 1-Thread CPU Throughput Summary (`0 MiB` VRAM, Warm Steady-State)
| Stage / Workload | Latency (1C/1T CPU) | Throughput (1C/1T CPU) |
| :--- | :---: | :---: |
| **`NebulaPage-1C v2`** (Layout25 + Order + TextDet) | `55.62 ms/page` | **`18.0 pages/sec`** |
| **`NebulaRead-1C v2` EN Slice (`w=320` / `w=640`)** | `3.61 ms` / `7.64 ms` per line | **`277.0` / `130.9 lines/sec`** |
| **`NebulaRead-1C v2` Full 5-Script (wide bucketed)** | `10.71 ms/line` | **`93.4 lines/sec`** |
| **`NebulaStruct-1C v2` Tables (`K=4` MTP)** | `30.6 – 47.9 ms/table` | **`20.9 – 32.7 tables/sec`** |
| **`NebulaStruct-1C v2` Charts (`K=4` MTP)** | `34.1 – 39.7 ms/chart` | **`25.2 – 29.3 charts/sec`** |
| **`NebulaMath-v2.3` INT8 (`K=4` MTP)** | `38.0 – 66.0 ms/eq` | **`15.2 – 26.3 equations/sec`** |
| **End-to-End Plain EN Document / Invoice** *(1 page + 25–35 EN lines)* | **`~146 – 182 ms/page`** | **`~5.5 – 6.8 pages/sec`** (`~330–410 pages/min`) |
| **End-to-End Dense STEM Page** *(1 page + 30 lines + 1 table + 1 chart + 2 formulas)* | **`~320 – 400 ms/page`** | **`~2.5 – 3.1 pages/sec`** (`~150–185 pages/min`) |

*(Scales linearly across CPU cores by running independent worker processes with `threads=1` per core — e.g., an 8-core CPU reaches `~44–54 plain pages/sec` or `~20–25 dense STEM pages/sec` with `0 MiB` VRAM.)*

---

## Known Accuracy Tradeoffs & Roadmap Notes

The only two real accuracy tradeoffs left vs. maximum possible quality are:
1. **Chart fine numbers**: due to `NebulaStruct-1C v2`'s `stride=32` (`16×16`) patches, small `9pt` bar data labels can still swap digits even though Markdown layout/headers are accurate (`13.04%` CER) — solved either by OCRing chart text boxes with `NebulaRead-1C` in your parser, or upgrading `NebulaStruct` to `stride=16`.
2. **Pure English/Tiny & Tables**: the dedicated single-task specialists (`NebulaRec v1.6/v1.7` at `3.14%` EN / `4.79%` Tiny and `NebulaTSR-v4-MTP` at `97.87%` Clean / `95.24%` Degraded) are `~1–5 pp` sharper than the multi-task unified versions (for `~4 MiB` extra if you ever wanted peak specialist accuracy over minimum model count).

Additional note:
- **Arabic BiDi**: Arabic CER is `19.4%` on wide multilingual lines (mixed RTL/LTR text is automatically visually unflipped via `_arab_visual_flip`).

---

## License
All weights, training recipes, and inference scripts in `prod_v1` are **100% Apache-2.0** (trained solely on clean commercial / synthetic / permissive datasets).
