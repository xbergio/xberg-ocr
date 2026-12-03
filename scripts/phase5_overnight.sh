#!/usr/bin/env bash
# Autonomous Overnight Phase-5 Training & Evaluation Pipeline (runs inside persistent tmux)
set -u

ROOT="/home/ubuntu/nebula-ocr"
PY="/opt/pytorch/bin/python"
LOGDIR="$ROOT/experiments/logs"
REPORT="$ROOT/experiments/phase5_overnight_report.md"
mkdir -p "$LOGDIR"

echo "# Phase 5 Overnight Autonomous Report ($(date -u '+%Y-%m-%d %H:%M UTC'))" > "$REPORT"
echo "" >> "$REPORT"

# ==============================================================================
# STAGE 1: exp20 — NebulaMath-v2.2-LoopedKV (2x2 Full-KV Looped Math Specialist)
# ==============================================================================
echo "=== [STAGE 1/4] exp20: NebulaMath-v2.2-LoopedKV ==="
mkdir -p "$ROOT/models/nebula-math-v2.2"
ln -sf "$LOGDIR/phase5_math_v22.log" "$ROOT/models/nebula-math-v2.2/train.log"
cd "$ROOT/training"
$PY -u train_nebula_math_v2_2_loopedkv.py \
  --out-dir "$ROOT/models/nebula-math-v2.2" \
  --steps 22000 --batch-size 128 --lr 2.2e-3 --eval-every 1000 \
  2>&1 | tee "$LOGDIR/phase5_math_v22.log"
echo "## Stage 1: exp20 NebulaMath-v2.2-LoopedKV" >> "$REPORT"
grep -E "\[NebulaMath|\[VAL |\[EXPORT\]|\[DONE\]" "$LOGDIR/phase5_math_v22.log" | tail -n 8 >> "$REPORT"
echo "" >> "$REPORT"

# ==============================================================================
# STAGE 2: Download 2 more shards per script (Latn/Hans/Deva/Arab/Jpan) + exp18c NebulaWorld-1C v3
# ==============================================================================
echo "=== [STAGE 2/4] exp18c: Downloading extra multilingual shards + NebulaWorld-1C v3 ==="
mkdir -p "$ROOT/models/nebula-world-1c-v3"
ln -sf "$LOGDIR/phase5_world_v3.log" "$ROOT/models/nebula-world-1c-v3/train.log"
cd "$ROOT"
uv run --with huggingface_hub python -u -c "
from huggingface_hub import hf_hub_download
for sc in ('Latn', 'Hans', 'Deva', 'Arab', 'Jpan'):
    for idx in (2, 3):
        f = f'data/{sc}/synthdog-{sc}-{idx:05d}.tar'
        print(f'[DL] {f}', flush=True)
        hf_hub_download('nvidia/OCR-Synthetic-Multilingual-v2', filename=f, repo_type='dataset', local_dir='$ROOT/training/data/nvidia_phase5/OCR-Synthetic-Multilingual-v2')
" 2>&1 | tee "$LOGDIR/phase5_world_v3.log"

cd "$ROOT/training"
$PY -u train_nebula_world_1c_v3.py \
  --out-dir "$ROOT/models/nebula-world-1c-v3" \
  --max-crops-per-script 28000 --max-vocab 4000 --steps 32000 --batch-size 160 --lr 2.2e-3 --eval-every 2000 \
  2>&1 | tee -a "$LOGDIR/phase5_world_v3.log"
echo "## Stage 2: exp18c NebulaWorld-1C v3 (Top-5 Spoken + Top-5 Business)" >> "$REPORT"
grep -E "\[NebulaWorld|\[VAL |\[EXPORT\]|\[DONE\]" "$LOGDIR/phase5_world_v3.log" | tail -n 10 >> "$REPORT"
echo "" >> "$REPORT"

# ==============================================================================
# STAGE 3: exp21 — NebulaChart-v2.4-LoopedKV on NVIDIA Synthetic-Charts-V1
# ==============================================================================
echo "=== [STAGE 3/4] exp21: NebulaChart-v2.4-LoopedKV ==="
mkdir -p "$ROOT/models/nebula-chart-v2.4"
ln -sf "$LOGDIR/phase5_chart_v24.log" "$ROOT/models/nebula-chart-v2.4/train.log"
cd "$ROOT/training"
$PY -u train_nebula_chart_v2_4.py \
  --out-dir "$ROOT/models/nebula-chart-v2.4" \
  --steps 14000 --batch-size 96 --lr 2.0e-3 --eval-every 1000 \
  2>&1 | tee "$LOGDIR/phase5_chart_v24.log"
echo "## Stage 3: exp21 NebulaChart-v2.4-LoopedKV" >> "$REPORT"
grep -E "\[NebulaChart|\[VAL |\[EXPORT\]|\[DONE\]" "$LOGDIR/phase5_chart_v24.log" | tail -n 8 >> "$REPORT"
echo "" >> "$REPORT"

# ==============================================================================
# STAGE 4: Automated Benchmarks (1C/1T CPU Latency + L4 GPU olmOCR-bench w/ Math v2.2)
# ==============================================================================
echo "=== [STAGE 4/4] Automated Phase-5 Benchmarks & Latency Report ==="
echo "## Stage 4: Verified 1C/1T CPU Latency & End-to-End Benchmarks" >> "$REPORT"

taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --with onnxruntime python -u -c "
import time, numpy as np, onnxruntime as ort
from pathlib import Path
opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1

# 1. NebulaWorld-1C v3 INT8
p = Path('$ROOT/models/nebula-world-1c-v3/nebula_world_1c_v3_int8.onnx')
if p.exists():
    s = ort.InferenceSession(str(p), opts, providers=['CPUExecutionProvider'])
    x = np.random.randn(40, 3, 48, 448).astype(np.float32)
    for _ in range(2): s.run(None, {'x': x})
    t0 = time.perf_counter()
    for _ in range(5): s.run(None, {'x': x})
    dt = (time.perf_counter()-t0)/5*1000
    print(f'- NebulaWorld-1C v3 INT8 ({p.stat().st_size/1e6:.2f} MB): {dt:.1f} ms / 40 lines ({dt/40:.2f} ms/line)')

# 2. NebulaMath-v2.2-LoopedKV INT8
pe = Path('$ROOT/models/nebula-math-v2.2/chartmath_encoder.onnx')
pd = Path('$ROOT/models/nebula-math-v2.2/chartmath_decoder_mtp_int8.onnx')
if pe.exists() and pd.exists():
    se = ort.InferenceSession(str(pe), opts, providers=['CPUExecutionProvider'])
    sd = ort.InferenceSession(str(pd), opts, providers=['CPUExecutionProvider'])
    img = np.random.randn(1, 3, 192, 384).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(8):
        mem = se.run(None, {'image': img})[0]
        ids = np.array([[1, 4]], dtype=np.int64)
        for _ in range(10):
            nxt = sd.run(None, {'token_ids': ids, 'memory': mem})[0][0, -1].argmax(axis=-1).astype(np.int64)[None, :]
            ids = np.concatenate([ids, nxt], axis=1)
    dt = (time.perf_counter()-t0)/8*1000
    print(f'- NebulaMath-v2.2-LoopedKV ({pe.stat().st_size/1e6:.2f} + {pd.stat().st_size/1e6:.2f} MB INT8): {dt:.2f} ms (enc + 40 tok MTP)')
" 2>&1 | tee -a "$REPORT"

# L4 GPU olmOCR-bench (n=20) with NebulaMath-v2.2-LoopedKV
if [ -f "$ROOT/models/nebula-math-v2.2/chartmath_decoder_mtp.onnx" ]; then
  cd "$ROOT/benchmarks/olmocr"
  NEBULA_OCR_DEVICE=cuda NEBULA_OCR_CHARTMATH=on NEBULA_OCR_CHARTMATH_DIR="$ROOT/models/nebula-math-v2.2" \
    uv run python ../run_olmocr_bench.py --variant nano --device cuda --sample 20 --out-dir runs/phase5_math_v22_cuda \
    2>&1 | tee "$LOGDIR/phase5_bench_olm_math_v22.log"
  echo "### olmOCR-bench (L4 GPU, NebulaMath-v2.2-LoopedKV)" >> "$REPORT"
  grep -E "Average Score|arxiv_math|old_scans_math|pages_per_sec" "$LOGDIR/phase5_bench_olm_math_v22.log" | tail -n 12 >> "$REPORT"
fi

echo "" >> "$REPORT"
echo "[OVERNIGHT PIPELINE COMPLETE $(date -u '+%Y-%m-%d %H:%M UTC')]" | tee -a "$REPORT"
