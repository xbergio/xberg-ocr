#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ubuntu/nebula-ocr"
LOG_DIR="$ROOT/experiments/logs"
RES_DIR="$ROOT/experiments/results"
mkdir -p "$LOG_DIR" "$RES_DIR"

SUMMARY="$RES_DIR/all_next_summary.txt"
exec > >(tee -a "$RES_DIR/pipeline_master.log") 2>&1

echo "=================================================================="
echo "[NEBULA PIPELINE] Started at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "=================================================================="

# ------------------------------------------------------------------
# STAGE A: exp7 — v2.1-Math Dedicated High-Res (144-tok) Specialist
# ------------------------------------------------------------------
echo "[STAGE A] Launching exp7: v2.1-Math (144 visual tokens, 4L d=256, vocab=768, 20k steps, 100% Clean CC0+CC-BY)..."
/opt/pytorch/bin/python -u "$ROOT/training/train_nebula_chartmath.py" \
  --math-only \
  --s4-stride-w 1 \
  --n-layers 4 \
  --d-model 256 \
  --vocab-size 768 \
  --steps 20000 \
  --batch-size 96 \
  --lr 2.0e-3 \
  --warmup-steps 600 \
  --eval-every 500 \
  --workers 6 \
  --out-dir "$ROOT/models/nebula-math-v2.1" \
  2>&1 | tee "$LOG_DIR/exp7_math_v2_1.log"

echo "[STAGE A] Completed exp7 at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"

# Quick benchmark of v2.1-Math with Playwright KaTeX on olmOCR-bench
echo "[STAGE A EVAL] Benchmarking v2.1-Math on olmOCR-bench (CUDA + Playwright KaTeX)..."
(
  unset NEBULA_OCR_DEVICE NEBULA_OCR_INTRA_THREADS NEBULA_OCR_MAX_LONG_EDGE NEBULA_OCR_DET_LIMIT_SIDE_LEN NEBULA_OCR_CHART
  export NEBULA_OCR_CHARTMATH=on
  export NEBULA_OCR_CHARTMATH_DIR="$ROOT/models/nebula-math-v2.1"
  export NEBULA_OCR_LAYOUT_MODEL="$ROOT/models/layout/pp-doclayout-s.onnx"
  export NEBULA_OCR_LAYOUT_MODEL_NAME=pp_doclayout_s
  cd "$ROOT/benchmarks/olmocr"
  uv run python ../run_olmocr_bench.py --variant nano --device cuda --sample 20 --out-dir "$RES_DIR/eval_v2_1_math_olmocr"
) | tee "$RES_DIR/eval_v2_1_math_olmocr.log"

# ------------------------------------------------------------------
# STAGE B: exp8 — v1.2-HyperTurbo-1C Clean Commercial Polish (2.70 MB FP32)
# ------------------------------------------------------------------
echo "[STAGE B] Launching exp8: v1.2-HyperTurbo-1C (warm-start from v1.1, 100% Clean Commercial, 12k steps)..."
/opt/pytorch/bin/python -u "$ROOT/training/train_nebula_turbo.py" \
  --out-dir "$ROOT/models/nebula-hyperturbo-1c-v1.2" \
  --resume-ckpt "$ROOT/models/nebula-hyperturbo-1c/best_ema.pt" \
  --real-shard "$ROOT/training/data/real_shards/docmatix_clean_train.bin" \
  --real-shard "$ROOT/training/data/real_shards/cordv2_clean_train.bin" \
  --real-shard "$ROOT/training/data/real_shards/olmocr_archival_train.bin" \
  --real-val-shard "$ROOT/training/data/real_shards/clean_commercial_val.bin" \
  --d-model 160 \
  --n-layers 2 \
  --aux-weight 0.35 \
  --real-ratio 0.85 \
  --steps 12000 \
  --qat-start-step 999999 \
  --batch-size 256 \
  --lr 8.0e-4 \
  --warmup-steps 300 \
  --eval-every 500 \
  --workers 8 \
  --seed 4099 \
  2>&1 | tee "$LOG_DIR/exp8_hyperturbo_v1_2.log"

echo "[STAGE B] Completed exp8 at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"

# Deploy v1.2 if its best_combined_CER beats v1.1 (1.16%)
V12_DEPLOYED="no"
V12_CER=$(rg -o "best_combined_CER=[0-9.]+" "$LOG_DIR/exp8_hyperturbo_v1_2.log" | tail -n 1 | cut -d= -f2 || echo "99.99")
echo "[STAGE B] v1.2 best_combined_CER=${V12_CER}% (v1.1 baseline = 1.16%)"
if python3 -c "import sys; sys.exit(0 if float('${V12_CER}') < 1.16 else 1)"; then
  cp -f "$ROOT/models/nebula-ocr-v0/nebula_nano_rec.onnx" "$ROOT/models/nebula-ocr-v0/nebula_nano_rec.v1.1.bak.onnx"
  cp -f "$ROOT/models/nebula-hyperturbo-1c-v1.2/nebula_nano_rec.onnx" "$ROOT/models/nebula-ocr-v0/nebula_nano_rec.onnx"
  V12_DEPLOYED="yes"
  echo "[STAGE B] DEPLOYED v1.2 -> models/nebula-ocr-v0/nebula_nano_rec.onnx (backup saved at .v1.1.bak.onnx)!"
else
  echo "[STAGE B] Kept v1.1 deployed (v1.2 CER ${V12_CER}% >= 1.16%); v1.2 artifact preserved at models/nebula-hyperturbo-1c-v1.2/."
fi

# ------------------------------------------------------------------
# STAGE C: Full Automated Benchmark Suite (L4 GPU + Strict 1C/1T CPU)
# ------------------------------------------------------------------
echo "[STAGE C] Running Final Full 3-Benchmark Suite (GPU + Strict 1C/1T CPU) with v2.1-Math..."
{
  echo "=== NEBULA-OCR FINAL BENCHMARK SUMMARY ($(date -u '+%Y-%m-%d %H:%M:%S UTC')) ==="
  echo "v1.2_CER=${V12_CER}% | v1.2_deployed=${V12_DEPLOYED}"
} > "$SUMMARY"

# C1. GPU Benchmarks (with v2.1-Math enabled)
(
  unset NEBULA_OCR_DEVICE NEBULA_OCR_INTRA_THREADS NEBULA_OCR_MAX_LONG_EDGE NEBULA_OCR_DET_LIMIT_SIDE_LEN NEBULA_OCR_CHART
  export NEBULA_OCR_CHARTMATH=on
  export NEBULA_OCR_CHARTMATH_DIR="$ROOT/models/nebula-math-v2.1"
  export NEBULA_OCR_LAYOUT_MODEL="$ROOT/models/layout/pp-doclayout-s.onnx"
  export NEBULA_OCR_LAYOUT_MODEL_NAME=pp_doclayout_s

  echo "--- [GPU] olmOCR-bench ---" | tee -a "$SUMMARY"
  (cd "$ROOT/benchmarks/olmocr" && uv run python ../run_olmocr_bench.py --variant nano --device cuda --sample 20 --out-dir "$RES_DIR/final_gpu_olmocr") \
    | rg "Average Score:|arxiv_math|baseline |headers_footers|long_tiny_text|multi_column|old_scans|table_tests|pages_per_sec" | tee -a "$SUMMARY"

  echo "--- [GPU] OmniParseBench ---" | tee -a "$SUMMARY"
  (cd "$ROOT/benchmarks/omniparsebench" && uv run python ../run_omniparse.py --variant nano --device cuda --out-dir "$RES_DIR/final_gpu_omniparse") \
    | rg "\"headline\":|\"pages_per_sec\"|\"text\":|\"tables\":|\"layout\":|\"score\":" | head -n 12 | tee -a "$SUMMARY"

  echo "--- [GPU] ParseBench-2 ---" | tee -a "$SUMMARY"
  (cd "$ROOT/benchmarks/parsebench" && uv run python ../run_parsebench2.py --variant nano --device cuda --out-dir "$RES_DIR/final_gpu_parsebench2" >/dev/null)
  python3 -c "
import json
from pathlib import Path
d = json.loads(Path('$RES_DIR/final_gpu_parsebench2/nebula_summary.json').read_text())
am = d['eval_summary']['aggregate_metrics']
prim = ['avg_forms_v2', 'avg_form_kv_md_composite', 'avg_formatting_v2', 'avg_table_next', 'avg_text_next', 'avg_chart_next']
print('GPU PB2 primary:', {k: round(am[k]*100, 2) for k in prim if k in am})
print('GPU PB2 mean_primary:', round(sum(am[k] for k in prim if k in am)/len(prim)*100, 2), '| pages/s:', d['pages_per_sec'])
" | tee -a "$SUMMARY"
)

# C2. Strict 1-Core · 1-Thread · 1-Worker CPU Benchmarks (with v2.1-Math enabled)
(
  unset NEBULA_OCR_MAX_LONG_EDGE NEBULA_OCR_DET_LIMIT_SIDE_LEN NEBULA_OCR_CHART
  export NEBULA_OCR_DEVICE=cpu
  export NEBULA_OCR_INTRA_THREADS=1
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export RAYON_NUM_THREADS=1
  export NEBULA_OCR_CHARTMATH=on
  export NEBULA_OCR_CHARTMATH_DIR="$ROOT/models/nebula-math-v2.1"
  export NEBULA_OCR_LAYOUT_MODEL="$ROOT/models/layout/pp-doclayout-s.onnx"
  export NEBULA_OCR_LAYOUT_MODEL_NAME=pp_doclayout_s

  echo "--- [1C/1T CPU] olmOCR-bench ---" | tee -a "$SUMMARY"
  (cd "$ROOT/benchmarks/olmocr" && taskset -c 0 uv run python ../run_olmocr_bench.py --variant nano --device cpu --sample 20 --out-dir "$RES_DIR/final_1c_cpu_olmocr") \
    | rg "Average Score:|arxiv_math|baseline |headers_footers|long_tiny_text|multi_column|old_scans|table_tests|pages_per_sec" | tee -a "$SUMMARY"

  echo "--- [1C/1T CPU] OmniParseBench ---" | tee -a "$SUMMARY"
  (cd "$ROOT/benchmarks/omniparsebench" && taskset -c 0 uv run python ../run_omniparse.py --variant nano --device cpu --out-dir "$RES_DIR/final_1c_cpu_omniparse") \
    | rg "\"headline\":|\"pages_per_sec\"|\"text\":|\"tables\":|\"layout\":|\"score\":" | head -n 12 | tee -a "$SUMMARY"

  echo "--- [1C/1T CPU] ParseBench-2 ---" | tee -a "$SUMMARY"
  (cd "$ROOT/benchmarks/parsebench" && taskset -c 0 uv run python ../run_parsebench2.py --variant nano --device cpu --out-dir "$RES_DIR/final_1c_cpu_parsebench2" >/dev/null)
  python3 -c "
import json
from pathlib import Path
d = json.loads(Path('$RES_DIR/final_1c_cpu_parsebench2/nebula_summary.json').read_text())
am = d['eval_summary']['aggregate_metrics']
prim = ['avg_forms_v2', 'avg_form_kv_md_composite', 'avg_formatting_v2', 'avg_table_next', 'avg_text_next', 'avg_chart_next']
print('1C/1T CPU PB2 primary:', {k: round(am[k]*100, 2) for k in prim if k in am})
print('1C/1T CPU PB2 mean_primary:', round(sum(am[k] for k in prim if k in am)/len(prim)*100, 2), '| pages/s:', d['pages_per_sec'])
" | tee -a "$SUMMARY"
)

echo "=================================================================="
echo "[NEBULA PIPELINE] ALL STAGES COMPLETE at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "Summary saved to: $SUMMARY"
echo "=================================================================="
