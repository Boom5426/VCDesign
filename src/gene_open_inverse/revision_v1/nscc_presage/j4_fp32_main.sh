#!/bin/bash
# J4: strict-fp32 robustness run (amendment Paper/notes/PRESAGE_MASKED_FP32_ROBUSTNESS_2026-11-14.md). The frozen
# code runs unchanged behind fp32_entry.py. First a probe of the container default (the control that the run of
# record used TF32 products) and of the strict setting, then the on-device check of the batched graph layer in strict
# fp32, then STATIC and EXP. Environment as for run_tasks.sh: HELD, SEEDS, WORKERS, THREADS, ARMS.
set -euo pipefail
source "$RUN_DIR/env.sh"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
ENTRY="$RUN_DIR/code/nscc_presage/fp32_entry.py"
echo "== control: the container default"
TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 python "$ENTRY" --probe --default
echo "== strict fp32"
python "$ENTRY" --probe
python "$ENTRY" check-gat --presage-src "$B/presage_src" --output-dir "$RUN_DIR" --device cuda
for arm in ${ARMS:-STATIC}; do
  echo "== arm $arm"
  ARMS="$arm" OUT_NAME="out_$arm" bash "$RUN_DIR/code/nscc_presage/run_tasks_fp32.sh"
done
echo "fp32 run done"
