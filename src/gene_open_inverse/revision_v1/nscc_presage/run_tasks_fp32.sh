#!/bin/bash
# Train PRESAGE models for the listed held contexts, arms and seeds, WORKERS processes at a time on one GPU.
#
# Environment: HELD, ARMS, SEEDS (space separated lists), MODELS (default "0 1 2 3 4 5": seen model and five
# masking folds), WORKERS (default 12), MAX_EPOCHS (unset for the formal run), OUT_NAME (output directory name
# under the run directory, default "out"), DEVICE (cuda or cpu, default cuda) and THREADS (intra-op threads per
# task, default 2). Tasks whose outputs exist are skipped, so a rerun resumes.
set -euo pipefail
source "$RUN_DIR/env.sh"
OUT="$RUN_DIR/${OUT_NAME:-out}"
mkdir -p "$OUT"
export OMP_NUM_THREADS="${THREADS:-2}" MKL_NUM_THREADS="${THREADS:-2}" OPENBLAS_NUM_THREADS="${THREADS:-2}"
export OUT B RUN_DIR DEVICE="${DEVICE:-cuda}" THREADS="${THREADS:-2}"
export EXTRA="${MAX_EPOCHS:+--max-epochs $MAX_EPOCHS}"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY
for held in $HELD; do for arm in $ARMS; do for seed in $SEEDS; do for model in ${MODELS:-0 1 2 3 4 5}; do
  echo "$held $arm $seed $model"
done; done; done; done | xargs -P "${WORKERS:-12}" -L1 bash -c '
  python "$RUN_DIR/code/nscc_presage/fp32_entry.py" train --bundle "$B/bundles/bundle_$1.npz" --static "$B/static/static_all.npz" \
    --held "$1" --arm "$2" --seed "$3" --model "$4" --presage-src "$B/presage_src" --configs-dir "$B/inputs/cache_sel/cache/configs" --output-dir "$OUT" --device "$DEVICE" --threads "$THREADS" $EXTRA \
    > "$OUT/stdout_$1_$2_$3_m$4.txt" 2>&1 || exit 255' _
echo "outputs: $(ls "$OUT"/pred_*.npz | wc -l) predictions, $(ls "$OUT"/train_*.json | wc -l) records"
