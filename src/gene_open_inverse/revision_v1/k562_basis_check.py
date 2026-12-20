#!/usr/bin/env python3
"""Does a fold-local basis change the K562 penalty?

The single-context K562 predictor has one row per identity, so its row folds are already
identity folds. It still builds the response basis on every G_fit response before the
folds are cut. This keeps the frozen fold partition and changes only that: each fold's
basis is rebuilt without the fold's held identities. Gate: the frozen procedure must
select the recorded penalty (1e4).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..candidate_effect_distillation_v1 import basis as bs
from ..candidate_effect_distillation_v1 import contract as ced
from ..candidate_effect_distillation_v1 import predictor as pr
from ..final_clean_model_v1.scoring import strict_legal_role
from ..model.decision_alignment_v1.assets import AuditConfig
from ..model.global_objective_knowledge_attribution_v1.assets import GlobalAttributionAssets

RECORDED_PENALTY = 1e4


def fold_local(features, consensus, keep, penalties=ced.RIDGE_PENALTIES):
    folds = pr.identity_folds(keep.size)
    cosine = {p: [] for p in penalties}
    for held in folds:
        train = np.setdiff1d(np.arange(keep.size), held)
        held_rows, train_rows = keep[held], keep[train]
        basis_rows = np.setdiff1d(np.arange(consensus.shape[0]), held_rows)
        basis = bs.randomized_basis(consensus[basis_rows])
        path = pr.RidgePath(features[train_rows], basis.project(consensus[train_rows]))
        truth = consensus[held_rows]
        for p in penalties:
            recon = basis.reconstruct(path.predict(features[held_rows], p))
            norm = np.linalg.norm(recon, axis=1) * np.linalg.norm(truth, axis=1)
            cosine[p].append(np.einsum("ij,ij->i", recon, truth) / np.maximum(norm, 1e-30))
    curve = {str(p): float(np.concatenate(v).mean()) for p, v in cosine.items()}
    return curve, float(max(penalties, key=lambda p: curve[str(p)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    config = AuditConfig.load(Path(args.config))
    assets = GlobalAttributionAssets(modalities=("STRING", "MAPKG", "TEXT"), **config.asset_arguments())
    role = strict_legal_role(assets.role_arrays("G_fit"))
    consensus = bs.consensus_response(np.asarray(role.base.transitions, dtype=np.float64))
    features = pr.static_features(role, ced.PRIMARY_MODALITIES)
    keep = features.fit_rows()
    basis = bs.randomized_basis(consensus)
    frozen = pr.cross_validate(features.values[keep], basis.project(consensus)[keep],
                               consensus[keep], basis)
    if float(frozen["selected_penalty"]) != RECORDED_PENALTY:
        raise AssertionError(f"frozen CV selects {frozen['selected_penalty']}, not the recorded 1e4")
    curve, selected = fold_local(features.values, consensus, keep)
    record = {"identities": int(consensus.shape[0]), "fit_rows": int(keep.size),
              "frozen": {"selected_penalty": float(frozen["selected_penalty"]),
                         "held_out_cosine": frozen["held_out_cosine"]},
              "fold_local_basis": {"selected_penalty": selected, "held_out_cosine": curve},
              "penalty_unchanged": selected == RECORDED_PENALTY}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: record[k] for k in ("identities", "fit_rows", "penalty_unchanged")}),
          "frozen", frozen["selected_penalty"], "fold-local", selected)
    print("frozen curve", {k: round(v, 4) for k, v in frozen["held_out_cosine"].items()})
    print("fold-local curve", {k: round(v, 4) for k, v in curve.items()})


if __name__ == "__main__":
    raise SystemExit(main())
