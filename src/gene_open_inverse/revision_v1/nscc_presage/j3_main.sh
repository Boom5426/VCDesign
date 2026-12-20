#!/bin/bash
# J3: the main run. First the on-device equivalence check of the batched graph layer (it aborts the job when the
# batched forward differs from the released per-sample loop), then STATIC for every held context and seed, then
# EXP if ARMS lists it. Environment as for run_tasks.sh: HELD, SEEDS, WORKERS, THREADS. STATIC is trained first so
# that, if the walltime ran out, EXP would be the arm that is lost.
set -euo pipefail
source "$RUN_DIR/env.sh"
python "$RUN_DIR/code/presage_nscc.py" check-gat --presage-src "$B/presage_src" --output-dir "$RUN_DIR" --device cuda
for arm in ${ARMS:-STATIC}; do
  echo "== arm $arm"
  ARMS="$arm" OUT_NAME="out_$arm" bash "$RUN_DIR/code/nscc_presage/run_tasks.sh"
done
echo "main run done"
