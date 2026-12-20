#!/bin/bash
# J2c: CPU timing of the real training path, no GPU. Nothing from it is graded or reused as a result.
#   phase A: one task alone, to see the uncontended seconds per epoch at the chosen thread count
#   phase B: all 36 STATIC tasks at once (3 held contexts x 2 seeds x 6 models), epochs capped at 3, at the
#            scale and thread count the main run would use, to see the contended seconds per epoch
set -euo pipefail
source "$RUN_DIR/env.sh"
RT="$RUN_DIR/code/nscc_presage/run_tasks.sh"
nproc
lscpu | grep -E "Model name|^Socket|^Thread|^Core|^CPU\(s\)|MHz" || true
free -g | head -2
export DEVICE=cpu THREADS=4
echo "== phase A"
HELD=RPE1 ARMS=STATIC SEEDS=20261106 MODELS=1 WORKERS=1 MAX_EPOCHS=2 OUT_NAME=cpu_pA bash "$RT"
echo "== phase B"
HELD="RPE1 HepG2 Jurkat" ARMS=STATIC SEEDS="20261106 20261107" WORKERS=36 MAX_EPOCHS=3 OUT_NAME=cpu_pB bash "$RT"
echo "cpu timing done"
