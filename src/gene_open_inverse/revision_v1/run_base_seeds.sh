#!/bin/bash
# Base-scorer seed sensitivity, end to end on the 4090. Each step gates the next.
#   1. re-score with the published checkpoint; must reproduce the cached packs
#   2. re-run the frozen selection on the published training run; must pick epoch 8
#   3. per new seed: train, select, re-score
# Grading runs separately (base_seeds grade) once the P0 strict run has finished.
set -euo pipefail

PY=${PY:?set PY to the python interpreter}
CODE=${CODE:?set CODE to the checkout of this package}
RUN=${RUN:?set RUN to the output directory}
SEEDS=${SEEDS:-"20261106 20261107"}

CACHE=${CACHE:?set CACHE to the directory holding the frozen run outputs}
CONFIG=${CONFIG:?set CONFIG to the asset configuration JSON}
FC=$CACHE/four_context_v1_runs/20260918T210000Z__inverse-model__fc_v1
EXT=$CACHE/external_context_v1_runs/20260918T180000Z__inverse-model__rpe1__b097634
FINAL=$CACHE/final_clean_model_v1_runs/20260918T150000Z__inverse-model__final_clean__b097634
ELIG=$CACHE/utility_gt_v2_runs/20260918T000000Z__inverse-model__utility_gt_v2_phase12__b097634/run
QUAD=$CACHE/measurement_v2_quad_runs/20260917T220000Z__inverse-model__quad_split__b097634/responses
DIST=$CACHE/candidate_effect_distillation_v1_runs/20260918T120000Z__inverse-model__ced_v1__b097634/probe

cd "$CODE"
mkdir -p "$RUN"
CTX=(--context "RPE1=$FC/RPE1" --context "HepG2=$FC/HepG2" --context "Jurkat=$FC/Jurkat")
RESCORE=(-m gene_open_inverse.revision_v1.base_seeds rescore "${CTX[@]}" --config "$CONFIG"
         --genes "$FC/genes/G_4.npy" --anchor-genes "$EXT/anchor_gene_axis.npy")

selected() {  # selected CLEAN_BASE checkpoint path from a selection.json
  "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['selected']['CLEAN_BASE']['checkpoint'])" "$1"
}

echo "[1] re-score with the published checkpoint"
"$PY" "${RESCORE[@]}" --checkpoint "$FINAL/clean_base/epoch_008.pt" \
  --reference-packs "$FC/packs" --output "$RUN/base_published"

echo "[2] frozen selection on the published training run"
"$PY" -m gene_open_inverse.final_clean_model_v1.select --config "$CONFIG" --eligibility "$ELIG" \
  --asset "$QUAD" --checkpoints "$FINAL/clean_base" --distillation "$DIST" \
  --output "$RUN/select_published.json"
CHOSEN=$(selected "$RUN/select_published.json")
[ "$CHOSEN" = "$FINAL/clean_base/epoch_008.pt" ] || { echo "selection gate FAILED: $CHOSEN"; exit 1; }
echo "selection gate passed: $CHOSEN"

for SEED in $SEEDS; do
  echo "[3] seed $SEED"
  "$PY" -m gene_open_inverse.revision_v1.base_seeds train --seed "$SEED" --config "$CONFIG" \
    --output "$RUN/train_$SEED"
  "$PY" -m gene_open_inverse.final_clean_model_v1.select --config "$CONFIG" --eligibility "$ELIG" \
    --asset "$QUAD" --checkpoints "$RUN/train_$SEED" --distillation "$DIST" \
    --output "$RUN/select_$SEED.json"
  "$PY" "${RESCORE[@]}" --checkpoint "$(selected "$RUN/select_$SEED.json")" \
    --output "$RUN/base_$SEED"
done
echo "done"
