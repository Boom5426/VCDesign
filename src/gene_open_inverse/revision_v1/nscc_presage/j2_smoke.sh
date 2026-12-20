#!/bin/bash
# J2: timing smoke for the main run. Nothing from it is graded or reused as a result.
#   phase 1: one process, one fold model, 3 epochs: the uncontended seconds per epoch
#   phase 2: twelve processes (RPE1, STATIC, both seeds, six models), epochs capped at 60: contention and early stopping
#   phase 3: twelve processes on the EXP table, 3 epochs: the cost of the extra five sources
set -euo pipefail
source "$RUN_DIR/env.sh"
RT="$RUN_DIR/code/nscc_presage/run_tasks.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
nproc
echo "== phase 1"
HELD=RPE1 ARMS=STATIC SEEDS=20261106 MODELS=1 WORKERS=1 MAX_EPOCHS=3 OUT_NAME=smoke_p1 bash "$RT"
echo "== phase 2"
HELD=RPE1 ARMS=STATIC SEEDS="20261106 20261107" WORKERS=12 MAX_EPOCHS=60 OUT_NAME=smoke_p2 bash "$RT"
echo "== phase 3"
HELD=RPE1 ARMS=EXP SEEDS="20261106 20261107" WORKERS=12 MAX_EPOCHS=3 OUT_NAME=smoke_p3 bash "$RT"
echo "smoke done"
