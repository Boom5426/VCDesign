"""Post hoc fixed CED/kNN score blend under the MASKED evaluation contract.

Alpha is the CED score share.  Alpha=0.5 is the fixed analysis; the other values
describe an exploratory curve and must not be selected on held-context outcomes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..decision_consistent_effect_v1 import stats as st
from ..four_context_v1 import contract as fc
from ..four_context_v1 import evaluate as ev
from ..ppm_v1.contract_readout import _rows
from . import string_knn as sk

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
CONTEXTS = ("RPE1", "HepG2", "Jurkat")
METRICS = ("BU@20", "BU@10", "BU@50", "HvHit@20")


def blend_scores(base: list, ced_cos: list, knn_cos: list, alpha: float) -> list:
    """Full-pool z(Base) + alpha*z(CED cosine) + (1-alpha)*z(kNN cosine)."""
    return [ev.row_z(base[v]) + alpha * ev.row_z(ced_cos[v]) +
            (1.0 - alpha) * ev.row_z(knn_cos[v]) for v in (0, 1)]


def knn_effect(packs: dict, held: str, eligible: np.ndarray,
               folds: np.ndarray, record: dict) -> np.ndarray:
    pack = packs[held]
    training = tuple(name for name in fc.CONTEXTS if name != held)
    full = sk.atlas(packs, training, set())
    x, present = sk.string_unit(pack.features)
    selected = record["full_atlas_k"]
    effect = sk.predict(x, present, full, selected["selected_k"], selected["selected_mode"])
    for fold in range(5):
        target = eligible & (folds == fold)
        excluded = set(pack.ids[target].tolist())
        train = sk.subset_atlas(full, excluded)
        if excluded & set(train["ids"].tolist()):
            raise AssertionError("masked gene survived in kNN atlas")
        selected = record["folds"][str(fold)]["cv"]
        effect[target] = sk.predict(x[target], present[target], train,
                                    selected["selected_k"], selected["selected_mode"])
    return effect


def summarize(per: dict) -> dict:
    pooled_labels = np.concatenate([per[h]["labels"] for h in CONTEXTS])
    result = {"absolute": {}, "paired": {}}
    arms = ("BASE",) + tuple(f"alpha_{alpha:g}" for alpha in ALPHAS)
    for arm in arms:
        result["absolute"][arm] = {}
        for scope in (*CONTEXTS, "pooled"):
            hs = CONTEXTS if scope == "pooled" else (scope,)
            result["absolute"][arm][scope] = {m: {
                "median": float(np.median(np.concatenate([per[h][arm][m] for h in hs]))),
                "mean": float(np.mean(np.concatenate([per[h][arm][m] for h in hs])))}
                for m in METRICS}
    for alpha in ALPHAS:
        arm = f"alpha_{alpha:g}"
        result["paired"][arm] = {}
        for scope in (*CONTEXTS, "pooled"):
            hs = CONTEXTS if scope == "pooled" else (scope,)
            labels = pooled_labels if scope == "pooled" else per[scope]["labels"]
            result["paired"][arm][scope] = {}
            references = ("BASE", "alpha_0", "alpha_1") if alpha == 0.5 else ("BASE",)
            metrics = METRICS if alpha == 0.5 else ("BU@20",)
            for reference in references:
                if reference == arm:
                    continue
                result["paired"][arm][scope][f"minus_{reference}"] = {}
                for metric in metrics:
                    diff = np.concatenate([per[h][arm][metric] - per[h][reference][metric]
                                           for h in hs])
                    result["paired"][arm][scope][f"minus_{reference}"][metric] = \
                        st.cluster_bootstrap_labels(diff, labels)
    return result


def run(packs_dir: Path, scores_dir: Path, ced_dir: Path,
        knn_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    knn_record = json.loads((knn_dir / "result.json").read_text())
    packs = {name: sk.load_pack(packs_dir / f"{name}.npz", name in CONTEXTS)
             for name in fc.CONTEXTS}
    per, audit = {}, {}
    for held in CONTEXTS:
        pack = packs[held]
        with np.load(scores_dir / f"{held}.npz", allow_pickle=False) as d:
            scores = {key: d[key] for key in d.files if key in
                      ("ids", "eligible", "folds", "self_positions") or key.startswith("MASKED|")}
        eligible, folds = sk.validate_score_cache(pack, scores)
        with np.load(ced_dir / f"effects_{held}.npz", allow_pickle=False) as d:
            if not np.array_equal(d["eligible"], eligible) or not np.array_equal(d["folds"], folds):
                raise ValueError("CED and kNN masking axes differ")
            ced = np.asarray(d["unit_cross"], dtype=np.float64)
        knn = knn_effect(packs, held, eligible, folds, knn_record["audit"][held])
        ced_cos = [ev.effect_cosine(pack.query_responses, ced, v) for v in (0, 1)]
        knn_cos = [ev.effect_cosine(pack.query_responses, knn, v) for v in (0, 1)]
        gate = max(float(np.abs(ced_cos[v] -
                                scores[f"MASKED|INTERNAL_FORWARD_THEN_MATCH|{v}"]).max())
                   for v in (0, 1))
        if gate > 1e-10:
            raise ValueError(f"frozen CED effect cosine gate failed: {held} {gate}")
        views = {"BASE": pack.base}
        for alpha in ALPHAS:
            views[f"alpha_{alpha:g}"] = blend_scores(pack.base, ced_cos, knn_cos, alpha)
        columns = np.flatnonzero(eligible)
        per[held] = {arm: _rows(pack, value, columns) for arm, value in views.items()}
        ids = pack.ids[pack.self_positions]
        per[held]["labels"] = np.concatenate([ids, ids])
        with np.load(knn_dir / f"per_query_{held}.npz", allow_pickle=False) as d:
            k_gate = max(float(np.abs(per[held]["alpha_0"][m] -
                                     d[f"BASE_PLUS_STRING_KNN|{m}"]).max()) for m in METRICS)
            c_gate = max(float(np.abs(per[held]["alpha_1"][m] -
                                     d[f"VCDesign_CED|{m}"]).max()) for m in METRICS)
        if max(k_gate, c_gate) > 1e-10:
            raise ValueError(f"endpoint per-query gate failed: {held}, {k_gate}, {c_gate}")
        np.savez(output / f"per_query_{held}.npz", labels=per[held]["labels"],
                 **{f"{arm}|{metric}": per[held][arm][metric] for arm in views for metric in METRICS})
        audit[held] = {"eligible": int(eligible.sum()), "query_genes": int(len(ids)),
                       "ced_cosine_gate": gate, "knn_endpoint_per_query_gate": k_gate,
                       "ced_endpoint_per_query_gate": c_gate,
                       "k_by_fold": [knn_record["audit"][held]["folds"][str(i)]["cv"]["selected_k"]
                                     for i in range(5)]}
        print(f"{held}: endpoint gates {gate:.2g}, {k_gate:.2g}, {c_gate:.2g}", flush=True)
        del scores, ced, knn, ced_cos, knn_cos, views
    result = {"design": "post_hoc_fixed_score_blend", "ced_share_alpha": ALPHAS,
              "primary_alpha": 0.5, "knn_source": str(knn_dir), "ced_source": str(ced_dir),
              "audit": audit, "results": summarize(per)}
    (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packs", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--ced-effects", type=Path, required=True)
    parser.add_argument("--knn-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.packs, args.scores, args.ced_effects, args.knn_result, args.output)


if __name__ == "__main__":
    main()
