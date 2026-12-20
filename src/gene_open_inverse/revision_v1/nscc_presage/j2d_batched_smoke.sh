#!/bin/bash
# J2d: timing smoke of the batched graph layer on one H200. Nothing from it is graded or reused as a result.
#   phase A: one task alone, 5 epochs: the uncontended seconds per epoch
#   phase B: twelve STATIC tasks at once (RPE1, both seeds, six models), epochs capped at 200: contention and the
#            number of epochs early stopping takes under the released rule
#   phase C: twelve EXP tasks at once, 5 epochs: the cost of the five extra sources
set -euo pipefail
source "$RUN_DIR/env.sh"
RT="$RUN_DIR/code/nscc_presage/run_tasks.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
nproc
echo "== phase A"
HELD=RPE1 ARMS=STATIC SEEDS=20261106 MODELS=1 WORKERS=1 MAX_EPOCHS=5 OUT_NAME=b_pA bash "$RT"
echo "== phase B"
HELD=RPE1 ARMS=STATIC SEEDS="20261106 20261107" WORKERS=12 MAX_EPOCHS=200 OUT_NAME=b_pB bash "$RT"
echo "== phase C"
HELD=RPE1 ARMS=EXP SEEDS="20261106 20261107" WORKERS=12 MAX_EPOCHS=5 OUT_NAME=b_pC bash "$RT"
echo "batched smoke done"
