"""Post hoc STRING-neighbor response transfer under the frozen MASKED contract.

Every held context and mask fold selects K by five-fold gene-identity CV solely
inside that fold's legal training atlas.  Output files must be in a new directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..decision_consistent_effect_v1 import stats as st
from ..evaluation_contract_v1 import metrics as mt
from ..four_context_v1 import contract as fc
from ..four_context_v1 import evaluate as ev
from ..open_vocab_generalization_v1 import masking as mk
from ..ppm_v1.contract_readout import _rows

KS = (1, 5, 10, 20, 50, 100, 200)
MODES = ("raw", "unit")
CV_SEED = 20260918
METRICS = ("BU@20", "BU@10", "BU@50", "HvHit@20")
ARMS = ("BASE", "STRING_KNN_EFFECT", "BASE_PLUS_STRING_KNN", "CED_EFFECT", "VCDesign_CED")


def load_pack(path: Path, held: bool = False) -> SimpleNamespace:
    """Only read the arrays needed here; staged packs omit verification JSON."""
    with np.load(path, allow_pickle=False) as d:
        fields = ("ids", "fit_mask", "features", "responses")
        if held:
            fields += ("present", "self_positions", "query_responses", "base_0", "base_1",
                       "utility_0", "utility_1")
        values = {k: d[k] for k in fields}
    values["ids"] = values["ids"].astype(str)
    if held:
        values["base"] = [values.pop("base_0"), values.pop("base_1")]
        values["utility"] = [values.pop("utility_0"), values.pop("utility_1")]
    return SimpleNamespace(**values)


def string_unit(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """static_features packs STRING[0:512], MAPKG[512:1536], two flags."""
    if features.ndim != 2 or features.shape[1] != 1538:
        raise ValueError(f"unexpected static feature width: {features.shape}")
    x = np.asarray(features[:, :512], dtype=np.float32)
    present = np.asarray(features[:, -2] > 0.5, dtype=bool)
    norm = np.linalg.norm(x, axis=1)
    present &= norm > 0
    return x / np.maximum(norm[:, None], 1e-30), present


def atlas(packs: dict, training: tuple[str, ...], excluded: set[str]) -> dict:
    """Average response rows across available training contexts by gene identity."""
    genes: dict[str, list] = {}
    for name in training:
        pack = packs[name]
        x, present = string_unit(pack.features)
        for row in np.flatnonzero(pack.fit_mask & present):
            gene = str(pack.ids[row])
            if gene in excluded:
                continue
            response = ev.consensus(pack.responses[:, row])
            if gene in genes:
                old_x, total, total_unit, count = genes[gene]
                if not np.allclose(old_x, x[row], atol=1e-5, rtol=1e-5):
                    raise ValueError(f"STRING feature differs across contexts: {gene}")
                total += response
                total_unit += response / max(np.linalg.norm(response), 1e-30)
                genes[gene][3] = count + 1
            else:
                genes[gene] = [x[row].copy(), response,
                               response / max(np.linalg.norm(response), 1e-30), 1]
    ids = np.asarray(sorted(genes), dtype=str)
    return {"ids": ids,
            "x": np.stack([genes[g][0] for g in ids]).astype(np.float32),
            "response_raw": np.stack([genes[g][1] / genes[g][3] for g in ids]).astype(np.float32),
            "response_unit": np.stack([genes[g][2] / genes[g][3] for g in ids]).astype(np.float32),
            "context_counts": np.asarray([genes[g][3] for g in ids], dtype=np.int16)}


def predict(x: np.ndarray, present: np.ndarray, train: dict,
            k: int, mode: str, batch: int = 16) -> np.ndarray:
    """Positive-cosine weighted response average, zero for unsupported targets."""
    response = train[f"response_{mode}"]
    out = np.zeros((x.shape[0], response.shape[1]), dtype=np.float32)
    legal = np.flatnonzero(present)
    if not legal.size or not train["ids"].size:
        return out
    k = min(k, train["ids"].size)
    for start in range(0, legal.size, batch):
        rows = legal[start:start + batch]
        sims = x[rows] @ train["x"].T
        top = np.argpartition(sims, -k, axis=1)[:, -k:]
        weights = np.maximum(np.take_along_axis(sims, top, axis=1), 0.0)
        denom = weights.sum(axis=1)
        good = denom > 0
        if good.any():
            out[rows[good]] = np.einsum("bk,bkg->bg", weights[good], response[top[good]],
                                        optimize=True) / denom[good, None]
    return out


def select_k(train: dict, similarities: np.ndarray, seed: int = CV_SEED) -> dict:
    """Five-fold identity CV, median response cosine; ties choose smaller K."""
    n = len(train["ids"])
    if n < 100:
        raise ValueError(f"too few training genes for K selection: {n}")
    folds = np.array_split(np.random.default_rng(seed).permutation(n), 5)
    cosine = {(mode, k): [] for mode in MODES for k in KS}
    positions = train["full_positions"]
    for held in folds:
        inside = np.ones(n, dtype=bool)
        inside[held] = False
        fit = {key: value[inside] for key, value in train.items()}
        # Sort each validation gene's positive-cosine top 50 once; reuse for all K.
        for start in range(0, held.size, 16):
            rows = held[start:start + 16]
            sims = similarities[np.ix_(positions[rows], positions[inside])]
            top = np.argpartition(sims, -max(KS), axis=1)[:, -max(KS):]
            order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1, kind="stable")
            top = np.take_along_axis(top, order, axis=1)
            w = np.maximum(np.take_along_axis(sims, top, axis=1), 0.0)
            truth = train["response_raw"][rows]
            truth_norm = np.linalg.norm(truth, axis=1)
            for mode in MODES:
                response = fit[f"response_{mode}"]
                for k in KS:
                    denom = w[:, :k].sum(axis=1)
                    pred = np.einsum("bk,bkg->bg", w[:, :k], response[top[:, :k]],
                                     optimize=True)
                    pred /= np.maximum(denom[:, None], 1e-30)
                    score = np.einsum("ij,ij->i", pred, truth) / np.maximum(
                        np.linalg.norm(pred, axis=1) * truth_norm, 1e-30)
                    cosine[mode, k].extend(score.tolist())
    medians = {f"{mode}|{k}": float(np.median(cosine[mode, k])) for mode in MODES for k in KS}
    selected = max(((mode, k) for mode in MODES for k in KS),
                   key=lambda pair: (medians[f"{pair[0]}|{pair[1]}"], -pair[1],
                                     -MODES.index(pair[0])))
    return {"selected_mode": selected[0], "selected_k": selected[1], "median_cosine": medians,
            "validation_genes": n, "fold_sizes": [len(f) for f in folds], "seed": seed}


def subset_atlas(full: dict, excluded: set[str]) -> dict:
    keep = ~np.isin(full["ids"], np.asarray(sorted(excluded), dtype=str))
    return {key: value[keep] for key, value in full.items()}


def validate_score_cache(pack, scores: dict) -> tuple[np.ndarray, np.ndarray]:
    if not np.array_equal(pack.ids, scores["ids"].astype(str)):
        raise ValueError("score cache and pack candidate axes differ")
    if not np.array_equal(pack.self_positions, scores["self_positions"]):
        raise ValueError("score cache and pack query axes differ")
    for view in (0, 1):
        if not np.array_equal(pack.base[view], scores[f"MASKED|BASE|{view}"]):
            raise ValueError("score cache and pack BASE differ")
    eligible = np.asarray(scores["eligible"], dtype=bool)
    folds = mk.fold_assignment(pack.ids)
    if not np.array_equal(folds, scores["folds"]):
        raise ValueError("score cache and masking fold assignment differ")
    return eligible, folds


def summarize(per: dict) -> dict:
    contexts = ("RPE1", "HepG2", "Jurkat")
    labels = np.concatenate([per[h]["labels"] for h in contexts])
    out = {"absolute": {}, "paired": {}}
    for arm in ARMS:
        out["absolute"][arm] = {}
        for scope in (*contexts, "pooled"):
            selected = contexts if scope == "pooled" else (scope,)
            out["absolute"][arm][scope] = {m: {
                "median": float(np.median(np.concatenate([per[h][arm][m] for h in selected]))),
                "mean": float(np.mean(np.concatenate([per[h][arm][m] for h in selected])))}
                for m in METRICS}
    for better, worse in (("STRING_KNN_EFFECT", "BASE"), ("BASE_PLUS_STRING_KNN", "BASE"),
                          ("VCDesign_CED", "BASE"), ("BASE_PLUS_STRING_KNN", "VCDesign_CED"),
                          ("STRING_KNN_EFFECT", "CED_EFFECT")):
        pair = f"{better}_minus_{worse}"
        out["paired"][pair] = {}
        for scope in (*contexts, "pooled"):
            selected = contexts if scope == "pooled" else (scope,)
            labs = labels if scope == "pooled" else per[scope]["labels"]
            out["paired"][pair][scope] = {}
            for metric in METRICS:
                diff = np.concatenate([per[h][better][metric] - per[h][worse][metric]
                                       for h in selected])
                out["paired"][pair][scope][metric] = st.cluster_bootstrap_labels(diff, labs)
    return out


def run(packs_dir: Path, scores_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    contexts = ("RPE1", "HepG2", "Jurkat")
    packs = {name: load_pack(packs_dir / f"{name}.npz", name in contexts) for name in fc.CONTEXTS}
    per, audit = {}, {}
    for held in contexts:
        pack = packs[held]
        with np.load(scores_dir / f"{held}.npz", allow_pickle=False) as d:
            scores = {key: d[key] for key in d.files if key in ("ids", "eligible", "folds", "self_positions")
                      or key.startswith("MASKED|")}
        eligible, folds = validate_score_cache(pack, scores)
        training = tuple(name for name in fc.CONTEXTS if name != held)
        full = atlas(packs, training, set())
        full["full_positions"] = np.arange(len(full["ids"]))
        similarities = full["x"] @ full["x"].T
        x, present = string_unit(pack.features)
        # Non-eligible candidates retain a full-atlas prediction, matching MASKED CED.
        full_k = select_k(full, similarities)
        effect = predict(x, present, full, full_k["selected_k"], full_k["selected_mode"])
        fold_audit = {}
        for fold in range(5):
            target = eligible & (folds == fold)
            excluded = set(pack.ids[target].tolist())
            train = subset_atlas(full, excluded)
            if excluded & set(train["ids"].tolist()):
                raise AssertionError("masked response survived in training atlas")
            cv = select_k(train, similarities)
            effect[target] = predict(x[target], present[target], train, cv["selected_k"],
                                     cv["selected_mode"])
            fold_audit[str(fold)] = {"masked_genes": int(target.sum()), "training_genes": len(train["ids"]),
                                     "cv": cv}
            print(f"{held} fold {fold}: {cv['selected_mode']} K={cv['selected_k']} "
                  f"({int(target.sum())} masked)", flush=True)
        cosine = [ev.effect_cosine(pack.query_responses, effect, v) for v in (0, 1)]
        views = {
            "BASE": [scores[f"MASKED|BASE|{v}"] for v in (0, 1)],
            "STRING_KNN_EFFECT": cosine,
            "BASE_PLUS_STRING_KNN": [ev.fuse(pack.base[v], cosine[v]) for v in (0, 1)],
            "CED_EFFECT": [scores[f"MASKED|INTERNAL_FORWARD_THEN_MATCH|{v}"] for v in (0, 1)],
            "VCDesign_CED": [scores[f"MASKED|VCDESIGN_BASE_PLUS_RIDGE_UNIT|{v}"] for v in (0, 1)],
        }
        columns = np.flatnonzero(eligible)
        per[held] = {arm: _rows(pack, value, columns) for arm, value in views.items()}
        ids = pack.ids[pack.self_positions]
        per[held]["labels"] = np.concatenate([ids, ids])
        np.savez(output / f"per_query_{held}.npz", labels=per[held]["labels"],
                 **{f"{arm}|{metric}": per[held][arm][metric] for arm in ARMS for metric in METRICS})
        audit[held] = {"eligible": int(eligible.sum()), "query_genes": int(len(ids)),
                       "training_contexts": training, "full_atlas_k": full_k,
                       "folds": fold_audit, "string_present_eligible": int(present[eligible].sum()),
                       "nonzero_effect_eligible": int(np.any(effect[eligible], axis=1).sum())}
        del scores, full, similarities, effect, cosine, views
    result = {"design": "post_hoc_STRING_kNN_response_transfer", "masking": "C-016 five-fold",
              "k_grid": KS, "mode_grid": MODES, "weight": "max(0, cosine STRING512)",
              "response": "mean raw or mean per-context unit direction, selected by training CV",
              "fusion": "frozen full-pool row_z(BASE)+row_z(effect_cosine)",
              "audit": audit, "results": summarize(per)}
    (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def main() -> None:
    global KS
    parser = argparse.ArgumentParser()
    parser.add_argument("--packs", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k-grid", default=",".join(str(k) for k in KS),
                        help="training-CV neighbor grid; e.g. 1,5,10,20,50")
    args = parser.parse_args()
    KS = tuple(int(value) for value in args.k_grid.split(","))
    if not KS or min(KS) < 1 or len(KS) != len(set(KS)) or tuple(sorted(KS)) != KS:
        raise ValueError("K grid must contain distinct ascending positive integers")
    run(args.packs, args.scores, args.output)


if __name__ == "__main__":
    main()
