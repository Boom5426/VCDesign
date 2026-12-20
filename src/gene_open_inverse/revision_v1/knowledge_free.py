#!/usr/bin/env python3
"""Where do knowledge-free candidates sit after per-query z-scoring?

A candidate with neither STRING nor MAP-KG gets the declared neutral in the effect branch and,
by construction, a constant in the base branch. After row z-scoring that constant lands wherever the
row mean puts it, which need not be the bottom. This rebuilds the locked K562 evaluation-split
scores exactly as ``final_clean_model_v1.gcheck`` does, and reports:

1. the raw base and effect scores of knowledge-free candidates (are they constant?);
2. their rank percentile and their utility percentile in every query-view row;
3. the paired change in every reported metric if they are demoted to the bottom of each ranking.

This is descriptive. It re-reads the locked split, selects nothing, and the demotion is a
counterfactual, not a proposed method change.

Gate: the all-missing count, the top-B knowledge-free shares and the MBRU medians must match the
locked evaluation record.
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ..decision_consistent_effect_v1 import stats as st
from ..final_clean_model_v1 import contract as fc
from ..final_clean_model_v1.model import CleanAttributionModel
from ..final_clean_model_v1.scoring import (
    ACKNOWLEDGEMENT, FrozenEffectPredictor, base_scores, effect_scores, fuse, locked_check_arrays,
    row_z, strict_legal_dims, strict_legal_role,
)
from ..model.decision_aligned_sampler_v1.evaluate import _direction_metrics
from ..model.decision_alignment_v1.assets import AuditConfig
from ..model.decision_alignment_v1.contract import BUDGETS
from ..model.global_objective_knowledge_attribution_v1.assets import GlobalAttributionAssets
from ..model.open_vocab_dual_encoder_v1.data import FrozenTransitionAssets
from ..model.open_vocab_dual_encoder_v1.metrics import stable_order
from ..utility_gt_v2 import contract as gt

ARMS = ("CLEAN_BASE", "CLEAN_EFFECT", "EFFECT_BRANCH_ONLY")
SHARE_TOLERANCE = 1e-12
MEDIAN_TOLERANCE = 1e-6


def orders(matrix: np.ndarray, ids: np.ndarray, rows: np.ndarray) -> list[np.ndarray]:
    result = []
    for query in rows.tolist():
        order = stable_order(matrix[query], ids, excluded_index=query)
        result.append(order[order != query])
    return result


def placement(matrix, utility, ids, rows, missing) -> dict:
    """Rank and utility percentiles of knowledge-free candidates, pooled over query rows."""
    rank_pct, utility_pct, z_values, top = [], [], [], {b: [] for b in BUDGETS}
    z = row_z(matrix)
    for query, order in zip(rows.tolist(), orders(matrix, ids, rows)):
        n = order.size
        position = np.empty(ids.size, dtype=np.int64)
        position[order] = np.arange(n)
        legal = np.delete(np.arange(ids.size), query)
        target = legal[missing[legal]]
        rank_pct.extend((position[target] / (n - 1)).tolist())
        u = utility[query, legal]
        u_rank = np.argsort(np.argsort(-u, kind="stable"), kind="stable") / (n - 1)
        utility_pct.extend(u_rank[missing[legal]].tolist())
        z_values.extend(z[query, target].tolist())
        for budget in BUDGETS:
            top[budget].append(float(missing[order[:budget]].mean()))
    rank_pct, utility_pct, z_values = map(np.asarray, (rank_pct, utility_pct, z_values))
    quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)
    return {"rank_percentile_0_is_top": {str(q): float(np.quantile(rank_pct, q)) for q in quantiles},
            "rank_percentile_mean": float(rank_pct.mean()),
            "utility_percentile_0_is_best": {str(q): float(np.quantile(utility_pct, q)) for q in quantiles},
            "utility_percentile_mean": float(utility_pct.mean()),
            "row_z": {str(q): float(np.quantile(z_values, q)) for q in quantiles},
            "share_of_top_B": {str(b): float(np.mean(v)) for b, v in top.items()}}


def run(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    record_of = json.loads(Path(args.locked_record).read_text())
    device = torch.device(args.device)
    config = AuditConfig.load(Path(args.config))
    assets = GlobalAttributionAssets(modalities=("STRING", "MAPKG", "TEXT"), **config.asset_arguments())
    dims = strict_legal_dims(assets)
    fit_role = strict_legal_role(assets.role_arrays("G_fit"))
    check_role = strict_legal_role(locked_check_arrays(assets, ACKNOWLEDGEMENT))
    ids = np.asarray([str(v) for v in check_role.base.ids])
    transitions = np.asarray(check_role.base.transitions, dtype=np.float64)
    gate = gt.eligibility(gt.cross_view_gram(transitions[0], transitions[1]), gt.PRIMARY_FDR)
    rows = np.flatnonzero(gate.eligible)
    utility = [np.asarray(FrozenTransitionAssets.cross_view_utility(check_role.base, view),
                          dtype=np.float64) for view in (0, 1)]

    lock = json.loads(Path(args.lock).read_text())
    predictor = FrozenEffectPredictor(fit_role, float(lock["effect_predictor"]["ridge_penalty"]))
    saved = np.load(Path(args.distillation) / "predicted_effect_G_select.npy")
    reproduction = predictor.verify_against(saved, strict_legal_role(assets.role_arrays("G_select")))
    if reproduction > 1e-3:
        raise RuntimeError(f"the effect predictor is not the locked one ({reproduction:.3g})")
    effect = predictor.effect(check_role)
    effect_matrices = effect_scores(check_role, effect)
    missing = np.linalg.norm(effect, axis=1) <= 0.0

    scores = {"EFFECT_BRANCH_ONLY": effect_matrices}
    raw_base = {}
    for arm in fc.ARMS:
        entry = lock["selected_checkpoints"][arm]
        model = CleanAttributionModel(dims).to(device)
        payload = torch.load(entry["checkpoint"], map_location=device, weights_only=False)
        model.load_state_dict(payload["model_state"], strict=True)
        base = base_scores(model, check_role, device)
        raw_base[arm] = base
        scores[arm] = base if arm == "CLEAN_BASE" else fuse(base, effect_matrices)
        del model

    gates = {"all_missing_candidates": [int(missing.sum()), int(record_of["all_missing_candidates"])]}
    passes = gates["all_missing_candidates"][0] == gates["all_missing_candidates"][1]
    analysis, metrics, kept = {}, {}, {}
    labels = np.concatenate([ids[rows], ids[rows]])
    for arm in ARMS:
        per_view = [placement(scores[arm][v], utility[v], ids, rows, missing) for v in (0, 1)]
        shares = {str(b): float(np.mean([p["share_of_top_B"][str(b)] for p in per_view])) for b in BUDGETS}
        recorded = record_of["rows"][arm]["all_missing_fraction_of_prefix"]
        share_error = max(abs(shares[k] - float(recorded[k])) for k in shares)
        as_is = [_direction_metrics(scores[arm][v], utility[v], ids, rows) for v in (0, 1)]
        demoted_scores = []
        for v in (0, 1):
            matrix = np.array(scores[arm][v], dtype=np.float64, copy=True)
            matrix[:, missing] = -np.inf
            demoted_scores.append(matrix)
        demoted = [_direction_metrics(demoted_scores[v], utility[v], ids, rows) for v in (0, 1)]
        mbru = np.concatenate([e["MBRU"] for e in as_is])
        median_error = abs(float(np.median(mbru)) - float(record_of["rows"][arm]["direction"]["MBRU"]["median"]))
        gates[arm] = {"share_max_abs_error": share_error, "mbru_median_abs_error": median_error}
        passes &= share_error <= SHARE_TOLERANCE and median_error <= MEDIAN_TOLERANCE
        contrasts = {}
        for key in as_is[0]:
            first = np.concatenate([e[key] for e in as_is])
            second = np.concatenate([e[key] for e in demoted])
            result = st.cluster_bootstrap_labels(first - second, labels)
            result["as_is_median"] = float(np.median(first))
            result["demoted_median"] = float(np.median(second))
            result["rows_changed"] = int((np.abs(first - second) > 1e-12).sum())
            contrasts[key] = result
        metrics[arm] = {"as_is_minus_demoted": contrasts}
        kept[arm] = {key: (np.concatenate([e[key] for e in as_is]),
                           np.concatenate([e[key] for e in demoted])) for key in as_is[0]}
        analysis[arm] = {"view0": per_view[0], "view1": per_view[1], "share_of_top_B_both_views": shares}
        print(arm, "shares", {k: round(v, 4) for k, v in shares.items()},
              "rank pct median", [round(p["rank_percentile_0_is_top"]["0.5"], 3) for p in per_view],
              "utility pct median", [round(p["utility_percentile_0_is_best"]["0.5"], 3) for p in per_view],
              "MBRU as-is minus demoted", round(contrasts["MBRU"]["median"], 5),
              [round(x, 5) for x in contrasts["MBRU"]["median_ci95"]], flush=True)

    # How much of the CED gain is the demotion of knowledge-free candidates?
    cross = {}
    for name, use_demoted in (("CLEAN_EFFECT - CLEAN_BASE", False),
                              ("CLEAN_EFFECT - CLEAN_BASE_demoted", True)):
        cross[name] = {}
        for key, (effect_rows, _) in kept["CLEAN_EFFECT"].items():
            base_rows = kept["CLEAN_BASE"][key][1 if use_demoted else 0]
            cross[name][key] = st.cluster_bootstrap_labels(effect_rows - base_rows, labels)
        print(name, {k: (round(v["median"], 4), [round(x, 4) for x in v["median_ci95"]], round(v.get("mean", float("nan")), 4))
                     for k, v in cross[name].items()}, flush=True)
    recorded_gain = record_of.get("paired", {}).get("CLEAN_EFFECT_minus_CLEAN_BASE", {}).get("median")
    if recorded_gain is not None:
        gates["paired_gain_median_abs_error"] = abs(cross["CLEAN_EFFECT - CLEAN_BASE"]["MBRU"]["median"] - float(recorded_gain))
        passes &= gates["paired_gain_median_abs_error"] <= MEDIAN_TOLERANCE
    constant = {}
    for arm, base in raw_base.items():
        block = np.concatenate([base[v][np.ix_(rows, np.flatnonzero(missing))].ravel() for v in (0, 1)])
        constant[arm] = {"min": float(block.min()), "max": float(block.max()),
                         "other_candidates_median": float(np.median(np.concatenate(
                             [base[v][np.ix_(rows, np.flatnonzero(~missing))].ravel() for v in (0, 1)])))}
    effect_block = np.concatenate([effect_matrices[v][:, missing].ravel() for v in (0, 1)])
    constant["EFFECT_BRANCH"] = {"min": float(effect_block.min()), "max": float(effect_block.max()),
                                 "declared_neutral": float(fc.ALL_MISSING_CONTRIBUTION)}

    record = {"schema": "VCDESIGN_REBUTTAL_KNOWLEDGE_FREE_PLACEMENT",
              "split": "K562 locked evaluation split (G_check), re-read for a descriptive analysis",
              "queries": int(rows.size), "candidates": int(ids.size),
              "knowledge_free_candidates": int(missing.sum()),
              "definition": "effect predictor output is zero: neither STRING nor MAP-KG present",
              "gate": gates, "gate_passes": bool(passes), "raw_scores_of_knowledge_free": constant,
              "placement": analysis, "metrics": metrics, "cross_arm": cross,
              "bootstrap": "query-gene cluster bootstrap, both views resampled together",
              "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(),
                          "python": platform.python_version(), "numpy": np.__version__,
                          "torch": torch.__version__}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print("knowledge-free", int(missing.sum()), "of", ids.size, "gate", gates)
    print("raw scores", json.dumps(constant))
    if not passes:
        raise AssertionError(f"does not reproduce the locked record: {gates}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("config", "lock", "distillation", "locked_record", "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
