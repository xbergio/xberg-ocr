#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="/home/ubuntu/nebula-ocr/experiments/logs"
mkdir -p "$LOG_DIR"
PY="/opt/pytorch/bin/python"

echo "========================================================================"
echo "[PHASE-5 UNIFIED SUITE] Resuming Stages 2 & 3 on L4 GPU"
echo "  Stage 1 (exp27b): NebulaPage-1C v2 — ALREADY COMPLETED (3.84 MB INT8, 55.62 ms/pg, JOINT=77.69%)"
echo "  Stage 2 (exp28) : NebulaRead-1C Unified All-Text CTC        (~65 min)"
echo "  Stage 3 (exp29) : NebulaStruct-1C Unified 2D MTP            (~75 min)"
echo "  Started at: $(date -Is)"
echo "========================================================================"

echo ""
echo ">>> [STAGE 2/3] exp28: NebulaRead-1C (EN/Scan + IAM-HW + UltraTiny + 5-Script)..."
PYTHONUNBUFFERED=1 "$PY" /home/ubuntu/nebula-ocr/training/train_nebula_read_1c.py \
  --steps 14000 \
  --batch-size 128 \
  --lr 6.5e-4 \
  --eval-every 2000 \
  --max-crops-per-script 26000 \
  --workers 6 \
  --out-dir /home/ubuntu/nebula-ocr/models/nebula-read-1c \
  2>&1 | tee "$LOG_DIR/exp28_nebula_read_1c.log"

echo ""
echo ">>> [STAGE 3/3] exp29: NebulaStruct-1C (Tables+Quads + Archival Math + Charts 4-Token MTP)..."
PYTHONUNBUFFERED=1 "$PY" /home/ubuntu/nebula-ocr/training/train_nebula_struct_1c.py \
  --steps 16000 \
  --batch-size 20 \
  --lr 1.2e-3 \
  --eval-every 2000 \
  --workers 6 \
  --out-dir /home/ubuntu/nebula-ocr/models/nebula-struct-1c \
  2>&1 | tee "$LOG_DIR/exp29_nebula_struct_1c.log"

echo ""
echo "========================================================================"
echo "[PHASE-5 UNIFIED SUITE] STAGES 2 & 3 COMPLETED SUCCESSFULLY!"
echo "  Finished at: $(date -Is)"
echo "========================================================================"
