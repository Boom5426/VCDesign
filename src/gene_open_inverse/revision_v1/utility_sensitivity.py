#!/usr/bin/env python3
"""UTILITY_SENSITIVITY_V1: do the key orderings depend on the utility? (post-hoc diagnostic)

Rules: ``Paper/notes/UTILITY_SENSITIVITY_POSTHOC_2026-11-13.md`` (preregistered before the run), fixed before
any number here was computed.

Nothing is trained or selected. The frozen effects (C-018 CED, det4 STRING-kNN), base scores and
fusion are graded under four utilities:

    U0   the frozen cosine (single-gene: ``cross_view_utility``; programme: P1-6's own-removed cosine)
    U1   the same cosine with the common response axis u removed from both vectors
    U2   magnitude: <unit(t), r_c> (single-gene) or VCDesign-RSI's signed programme score
    U2r  U2 minus alpha * <r_c, u>, alpha the OLS slope fitted on the training atlas

u is the unit gene-wise mean of the training-context atlas. No held-context response enters it.

Stages:
    run        per held context; gates G0 (own U0 equals the pack utility), G1 (U0 rows equal the
               frozen det4 and P1-6 rows) and G2 (kNN effects carry their det4 hashes) first.
    summarize  pooled contrasts D1 to D3 under every utility, levels and the fixed readings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HELD = ("RPE1", "HepG2", "Jurkat")
UTILITIES = ("U0", "U1", "U2", "U2r")
KS = (1, 5, 20, 200)
PRIMARY_K = 20
BASE_SCALE = 1.0
ROW_TOLERANCE = 1e-12
UTILITY_TOLERANCE = 1e-12


# ----------------------------------------------------------------------------- pure functions

def unit_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-30)


def common_axis(atlas_responses: np.ndarray) -> np.ndarray:
    """Unit gene-wise mean of the training atlas rows."""
    mean = np.asarray(atlas_responses, dtype=np.float64).mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if not norm > 0:
        raise ValueError("the training atlas has a zero mean response")
    return mean / norm


def ols_slope(y: np.ndarray, x: np.ndarray) -> float:
    """Slope, with intercept, of y on x (VCDesign-RSI ``metrics.residual_slope``)."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    keep = np.isfinite(y) & np.isfinite(x)
    centred = x[keep] - x[keep].mean()
    denominator = float(centred @ centred)
    if denominator == 0:
        raise ValueError("the common-axis projection is constant on the atlas")
    return float(centred @ (y[keep] - y[keep].mean()) / denominator)


def ols_slopes(ys: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``ols_slope`` of every column of ys [rows, goals] on x [rows], all values finite."""
    ys = np.asarray(ys, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if not (np.isfinite(ys).all() and np.isfinite(x).all()):
        raise ValueError("ols_slopes needs finite values; use ols_slope per goal")
    centred = x - x.mean()
    denominator = float(centred @ centred)
    if denominator == 0:
        raise ValueError("the common-axis projection is constant on the atlas")
    return centred @ (ys - ys.mean(axis=0)) / denominator


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = unit_rows(a) @ unit_rows(b).T
    out[:, np.linalg.norm(b, axis=1) <= 0.0] = 0.0
    out[np.linalg.norm(a, axis=1) <= 0.0, :] = 0.0
    return out


def gene_utilities(targets: np.ndarray, responses: np.ndarray, axis: np.ndarray,
                   atlas: np.ndarray) -> dict[str, np.ndarray]:
    """[targets, candidates] utility per definition, single-gene targets, no own-gene removal.

    ``targets`` are the query responses and ``responses`` the candidate responses, both in the
    grading view. ``atlas`` rows are the training atlas, used only for alpha in U2r.
    """
    targets = np.asarray(targets, dtype=np.float64)
    responses = np.asarray(responses, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    atlas = np.asarray(atlas, dtype=np.float64)
    perp_t = targets - np.outer(targets @ axis, axis)
    perp_r = responses - np.outer(responses @ axis, axis)
    direction = unit_rows(targets)
    magnitude = direction @ responses.T
    on_axis = responses @ axis
    alpha = ols_slopes(atlas @ direction.T, atlas @ axis)
    return {"U0": _cosine(targets, responses), "U1": _cosine(perp_t, perp_r), "U2": magnitude,
            "U2r": magnitude - alpha[:, None] * on_axis[None, :]}


def own_removed_residual_cosine(targets: np.ndarray, responses: np.ndarray, own: np.ndarray,
                                axis: np.ndarray) -> np.ndarray:
    """cos(P_c t', P_c r_c'): own gene removed from t, r_c and u, then u_c projected out.

    t' and r_c' drop candidate c's own gene; u_c is u without that gene, renormalized; P_c removes
    u_c. Zero where either residual vanishes. own = -1 removes nothing.
    """
    targets = np.asarray(targets, dtype=np.float64)
    responses = np.asarray(responses, dtype=np.float64)
    own = np.asarray(own, dtype=np.int64)
    axis = np.asarray(axis, dtype=np.float64)
    n_t, n_c = targets.shape[0], responses.shape[0]
    has = own >= 0
    safe = np.where(has, own, 0)
    t_own = np.where(has[None, :], targets[:, safe], 0.0)                 # [T, C]
    r_own = np.where(has, responses[np.arange(n_c), safe], 0.0)           # [C]
    u_own = np.where(has, axis[safe], 0.0)                                 # [C]
    scale = np.sqrt(np.maximum(1.0 - u_own * u_own, 0.0))                  # [C]
    a = targets @ responses.T - t_own * r_own[None, :]
    b = ((targets @ axis)[:, None] - t_own * u_own[None, :]) / np.maximum(scale[None, :], 1e-30)
    d = (responses @ axis - r_own * u_own) / np.maximum(scale, 1e-30)
    tt = np.broadcast_to(np.sum(targets * targets, axis=1)[:, None], (n_t, n_c)) - t_own * t_own
    rr = np.sum(responses * responses, axis=1) - r_own * r_own
    numerator = a - b * d[None, :]
    t_perp = np.maximum(tt - b * b, 0.0)
    r_perp = np.maximum(rr - d * d, 0.0)
    denominator = np.sqrt(t_perp * r_perp[None, :])
    out = np.zeros((n_t, n_c))
    good = denominator > 1e-24
    out[good] = numerator[good] / denominator[good]
    return out


def programme_score(targets: np.ndarray, responses: np.ndarray, own: np.ndarray) -> np.ndarray:
    """VCDesign-RSI's signed programme score with unit weights, own gene excluded.

    P(t, c) = sum_j s_j r_cj / #{j}, over covered genes j (s_j = sign(t_j) != 0) other than c's
    own gene. NaN where no covered gene remains.
    """
    signs = np.sign(np.asarray(targets, dtype=np.float64))
    responses = np.asarray(responses, dtype=np.float64)
    own = np.asarray(own, dtype=np.int64)
    numerator = signs @ responses.T
    count = np.broadcast_to(np.abs(signs).sum(axis=1)[:, None], numerator.shape).copy()
    has = np.flatnonzero(own >= 0)
    if has.size:
        s_own = signs[:, own[has]]
        numerator[:, has] -= s_own * responses[has, own[has]][None, :]
        count[:, has] -= np.abs(s_own)
    out = np.full(numerator.shape, np.nan)
    good = count > 0
    out[good] = numerator[good] / count[good]
    return out


def programme_utilities(targets: np.ndarray, responses: np.ndarray, own: np.ndarray, axis: np.ndarray,
                        atlas: np.ndarray, atlas_own: np.ndarray) -> dict[str, np.ndarray]:
    """[targets, candidates] utility per definition, programme targets, own gene removed."""
    from . import programme_targets as pt

    responses = np.asarray(responses, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    magnitude = programme_score(targets, responses, own)
    atlas_scores = programme_score(targets, atlas, atlas_own)
    atlas_on_axis = np.asarray(atlas, dtype=np.float64) @ axis
    alpha = np.asarray([ols_slope(row, atlas_on_axis) for row in atlas_scores])
    return {"U0": pt.own_removed_cosine(targets, responses, own),
            "U1": own_removed_residual_cosine(targets, responses, own, axis),
            "U2": magnitude, "U2r": magnitude - alpha[:, None] * (responses @ axis)[None, :]}


def goal_independent(values: np.ndarray, goals: int) -> np.ndarray:
    """The same candidate score for every goal."""
    values = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(np.broadcast_to(values[None, :], (goals, values.size)))


def strength_spearman(utility: np.ndarray, strength: np.ndarray, eligible: np.ndarray) -> float:
    """Median over rows of Spearman(utility row, candidate strength) on the eligible pool."""
    from . import programme_targets as pt

    columns = np.flatnonzero(eligible)
    values = [pt.spearman(row[columns], strength[columns]) for row in np.asarray(utility)]
    return float(np.nanmedian(values))


# ----------------------------------------------------------------------------- io helpers

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=float)
        stream.write("\n")


def _runtime() -> dict:
    return {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "numpy": np.__version__}


def _check_note(args) -> str:
    recorded = Path(args.note_sha256).read_text().split()[0]
    observed = _sha256(Path(args.note))
    if observed != recorded:
        raise AssertionError("the post-hoc note differs from its recorded hash")
    return observed


def training_atlas(packs_dir: Path, held: str) -> dict:
    """The kNN training atlas of ``held``, built from the training packs only."""
    from ..four_context_v1 import contract as fc
    from ..knowledge_baselines_v1 import string_knn as sk

    training = tuple(name for name in fc.CONTEXTS if name != held)
    packs = {name: sk.load_pack(Path(packs_dir) / f"{name}.npz", False) for name in training}
    return sk.atlas(packs, training, set())


def stage_run(args):
    from ..four_context_v1 import evaluate as ev
    from ..four_context_v1 import harness as hn
    from ..open_vocab_generalization_v1 import masking as mk
    from . import knn_det
    from . import p0_strict as p0
    from . import programme_targets as pt

    held = args.held
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name in (f"rows_gene_{held}.npz", f"rows_programme_{held}.npz", f"run_{held}.json"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    gates = {"note_sha256": _check_note(args)}

    pack = hn.load_pack(held, args.packs)
    ids = np.asarray(pack.ids, dtype=str)
    c018 = Path(args.c018) / f"effects_{held}.npz"
    with np.load(c018, allow_pickle=False) as store:
        eligible = store["eligible"].astype(bool)
        folds = store["folds"].astype(np.int64)
        ced_unit = store["unit_cross"]
        ced_raw = store["raw_cross"]
    if not np.array_equal(folds, mk.fold_assignment(ids)):
        raise AssertionError(f"{held}: C-018 folds are not the published masking folds")
    gates["c018_effects_sha256"] = _sha256(c018)

    atlas = training_atlas(Path(args.packs), held)
    atlas_responses = np.asarray(atlas["response_raw"], dtype=np.float64)
    axis = common_axis(atlas_responses)

    det4 = json.loads((Path(args.det4) / "knn_curve.json").read_text())["effect_sha256"]
    knn = pt.knn_effects(Path(args.packs), held, eligible, folds)
    gates["G2_knn_hash_matches"] = {str(k): hashlib.sha256(np.ascontiguousarray(knn[k]).tobytes()).hexdigest()
                                    == det4[f"{held}|raw|{k}"] for k in KS}

    strength_pred = np.linalg.norm(np.asarray(ced_raw, dtype=np.float64), axis=1)
    responses = [np.asarray(pack.responses[v], dtype=np.float64) for v in (0, 1)]
    strength_oracle = [np.linalg.norm(responses[v], axis=1) for v in (0, 1)]
    self_positions = np.asarray(pack.self_positions, dtype=np.int64)

    # ------------------------------------------------------------------ single-gene targets
    grading = [gene_utilities(responses[1 - v][self_positions], responses[1 - v], axis, atlas_responses)
               for v in (0, 1)]
    selecting = [gene_utilities(responses[v][self_positions], responses[v], axis, atlas_responses)
                 for v in (0, 1)]
    gates["G0_gene_U0_max_abs_error"] = max(float(np.abs(grading[v]["U0"] - pack.utility[v]).max())
                                            for v in (0, 1))
    utility = {name: [grading[v][name] for v in (0, 1)] for name in UTILITIES}
    utility["U0"] = [pack.utility[0], pack.utility[1]]          # the frozen arrays themselves
    queries = self_positions.size
    ced_cos = [ev.effect_cosine(pack.query_responses, ced_unit, v) for v in (0, 1)]
    knn_cos = {k: [knn_det.effect_cosine_det(pack.query_responses, knn[k], v) for v in (0, 1)] for k in KS}
    scores = {"BASE": [pack.base[v] for v in (0, 1)],
              "CED|FULL": [ev.fuse(pack.base[v], ced_cos[v]) for v in (0, 1)],
              "CED|EFFECT": ced_cos,
              "STRENGTH-PRED": [goal_independent(strength_pred, queries)] * 2,
              "STRENGTH-ORACLE": [goal_independent(strength_oracle[v], queries) for v in (0, 1)]}
    for k in KS:
        scores[f"KNN{k}|FULL"] = [ev.fuse(pack.base[v], knn_cos[k][v]) for v in (0, 1)]
        scores[f"KNN{k}|EFFECT"] = knn_cos[k]
    gene_rows = {}
    for name in UTILITIES:
        for arm, value in scores.items():
            gene_rows[f"{name}|{arm}"] = pt.grade_views(value, utility[name], ids, eligible, self_positions)
        gene_rows[f"{name}|MEASURED"] = pt.grade_views([selecting[v][name] for v in (0, 1)], utility[name],
                                                       ids, eligible, self_positions)
    with np.load(Path(args.det4) / f"rows_{held}.npz", allow_pickle=False) as store:
        frozen = {key: store[key] for key in store.files}
    if not np.array_equal(frozen["query_gene"].astype(str), p0.query_labels(pack)):
        raise AssertionError(f"{held}: det4 rows are in another query order")
    pairs = {"BASE": "BASE", "CED|FULL": "CED|FULL", "CED|EFFECT": "CED|EFFECT"}
    pairs.update({f"KNN{k}|FULL": f"KNN|raw|{k}|FULL" for k in KS})
    pairs.update({f"KNN{k}|EFFECT": f"KNN|raw|{k}|EFFECT" for k in KS})
    gates["G1_gene_max_abs_error"] = {arm: float(np.abs(gene_rows[f"U0|{arm}"] - frozen[key]).max())
                                      for arm, key in pairs.items()}

    # ------------------------------------------------------------------ programme targets
    p16 = Path(args.p16)
    with np.load(p16 / "targets.npz", allow_pickle=False) as store:
        vectors, labels, signs = store["vectors"], store["labels"].astype(str), store["signs"]
        genes = store["genes"].astype(str)
    own = pt.own_columns(ids, genes)
    atlas_own = pt.own_columns(np.asarray(atlas["ids"], dtype=str), genes)
    with np.load(p16 / f"base_{held}.npz", allow_pickle=False) as store:
        if not np.array_equal(store["ids"].astype(str), ids):
            raise AssertionError(f"{held}: base scores are on another candidate axis")
        base = [store[f"base_{BASE_SCALE}_{v}"] for v in (0, 1)]
    grading_p = [programme_utilities(vectors, responses[1 - v], own, axis, atlas_responses, atlas_own)
                 for v in (0, 1)]
    selecting_p = [programme_utilities(vectors, responses[v], own, axis, atlas_responses, atlas_own)
                   for v in (0, 1)]
    utility_p = {name: [grading_p[v][name] for v in (0, 1)] for name in UTILITIES}
    goals = vectors.shape[0]
    nobody = np.full(goals, -1, dtype=np.int64)
    targets = np.stack([vectors, vectors])
    ced_cos_p = [ev.effect_cosine(targets, ced_unit, v) for v in (0, 1)]
    knn_cos_p = {k: [knn_det.effect_cosine_det(targets, knn[k], v) for v in (0, 1)] for k in KS}
    member = pt.membership(pt.parse_gmt(Path(args.gmt)), labels, ids)
    scores_p = {"BASE": base,
                "CED|FULL": [ev.fuse(base[v], ced_cos_p[v]) for v in (0, 1)],
                "CED|EFFECT": ced_cos_p, "MEMBER": [member, member],
                "STRENGTH-PRED": [goal_independent(strength_pred, goals)] * 2,
                "STRENGTH-ORACLE": [goal_independent(strength_oracle[v], goals) for v in (0, 1)]}
    for k in KS:
        scores_p[f"KNN{k}|FULL"] = [ev.fuse(base[v], knn_cos_p[k][v]) for v in (0, 1)]
        scores_p[f"KNN{k}|EFFECT"] = knn_cos_p[k]
    programme_rows = {}
    for name in UTILITIES:
        for arm, value in scores_p.items():
            programme_rows[f"{name}|{arm}"] = pt.grade_views(value, utility_p[name], ids, eligible, nobody)
        programme_rows[f"{name}|MEASURED"] = pt.grade_views([selecting_p[v][name] for v in (0, 1)],
                                                            utility_p[name], ids, eligible, nobody)
    with np.load(p16 / f"rows_{held}.npz", allow_pickle=False) as store:
        frozen_p = {key: store[key] for key in store.files}
    pairs_p = {"BASE": f"BASE|s{BASE_SCALE}", "CED|FULL": f"CED|FULL|s{BASE_SCALE}", "CED|EFFECT": "CED|EFFECT",
               "MEASURED": "MEASURED", "MEMBER": "MEMBER"}
    pairs_p.update({f"KNN{k}|FULL": f"KNN|{k}|FULL|s{BASE_SCALE}" for k in KS})
    pairs_p.update({f"KNN{k}|EFFECT": f"KNN|{k}|EFFECT" for k in KS})
    gates["G1_programme_max_abs_error"] = {arm: float(np.abs(programme_rows[f"U0|{arm}"] - frozen_p[key]).max())
                                           for arm, key in pairs_p.items()}

    gates["passes"] = bool(gates["G0_gene_U0_max_abs_error"] <= UTILITY_TOLERANCE
                           and all(gates["G2_knn_hash_matches"].values())
                           and max(gates["G1_gene_max_abs_error"].values()) <= ROW_TOLERANCE
                           and max(gates["G1_programme_max_abs_error"].values()) <= ROW_TOLERANCE)
    if not gates["passes"]:
        _write_json(output / f"GATES_FAILED_{held}.json", gates)
        raise AssertionError(f"{held}: gates failed: {gates}")

    # Descriptive only: the shared axis and how much each utility rewards strength alone.
    held_mean = unit_rows(0.5 * (responses[0] + responses[1]).mean(axis=0)[None])[0]
    share = [float(np.median((responses[1 - v] @ axis) ** 2 / np.maximum(strength_oracle[1 - v] ** 2, 1e-30)))
             for v in (0, 1)]
    descriptive = {
        "cos_training_axis_vs_held_mean_response": float(axis @ held_mean),
        "median_share_of_candidate_energy_on_axis": share,
        "atlas_genes": int(atlas_responses.shape[0]),
        "strength_spearman_gene": {name: float(np.mean([strength_spearman(utility[name][v], strength_oracle[1 - v],
                                                                          eligible) for v in (0, 1)]))
                                   for name in UTILITIES},
        "strength_spearman_programme": {name: float(np.mean([strength_spearman(utility_p[name][v],
                                                                               strength_oracle[1 - v], eligible)
                                                             for v in (0, 1)]))
                                        for name in UTILITIES},
    }
    with (output / f"rows_gene_{held}.npz").open("xb") as stream:
        np.savez(stream, query_gene=p0.query_labels(pack), **gene_rows)
    with (output / f"rows_programme_{held}.npz").open("xb") as stream:
        np.savez(stream, set=np.concatenate([labels, labels]), sign=np.concatenate([signs, signs]),
                 view=np.repeat([0, 1], labels.size), **programme_rows)
    record = {"held": held, "gates": gates, "eligible": int(eligible.sum()), "pool": int(ids.size),
              "queries": int(queries), "programme_targets": int(goals), "descriptive": descriptive,
              "medians_gene": {k: float(np.median(v)) for k, v in gene_rows.items()},
              "medians_programme": {k: float(np.median(v)) for k, v in programme_rows.items()},
              "runtime": _runtime()}
    _write_json(output / f"run_{held}.json", record)
    print(held, json.dumps(descriptive, default=float), flush=True)


def _sign(value: float) -> int:
    return int(np.sign(value))


def readings(gene: dict, programme: dict) -> dict:
    """The fixed readings R1 to R5 of the note, from pooled contrast summaries."""
    def ci(block, contrast, utility):
        return block[f"{utility}|{contrast}"]["median_ci95"]

    def med(block, contrast, utility):
        return block[f"{utility}|{contrast}"]["median"]

    d1 = f"D1 KNN{PRIMARY_K}|FULL - CED|FULL"
    d2 = "D2 CED|FULL - BASE"
    d3 = ("D3 CED|FULL - STRENGTH-PRED", f"D3 KNN{PRIMARY_K}|FULL - STRENGTH-PRED")
    low, high = ci(gene, d1, "U1")
    keeps = _sign(med(gene, d1, "U1")) == _sign(med(gene, d1, "U0")) and (low > 0 or high < 0)
    out = {"R1_knn_edge_candidate_specific": keeps, "R2_knn_edge_on_shared_axis": not keeps}
    d2_low = ci(gene, d2, "U1")[0]
    out["R5_headline_gain_candidate_specific"] = d2_low > 0
    for name, block in (("gene", gene), ("programme", programme)):
        best = max(d3, key=lambda c: med(block, c, "U2"))
        out[f"R3_{name}_magnitude_shortcut_dominated"] = ci(block, best, "U2")[0] <= 0
        out[f"R3_{name}_best_D3_under_U2"] = best
        for contrast in (d1, d2):
            flips = _sign(med(block, contrast, "U2")) != _sign(med(block, contrast, "U0"))
            restored = _sign(med(block, contrast, "U2r")) == _sign(med(block, contrast, "U0"))
            out[f"R4_{name}_{contrast.split()[0]}_flip_attributed_to_strength"] = bool(flips and restored)
    return out


def stage_summarize(args):
    from ..decision_consistent_effect_v1 import stats as st

    output = Path(args.output_dir)
    if (output / "summary.json").exists():
        raise FileExistsError(output / "summary.json")
    summaries = {}
    for kind, label_key in (("gene", "query_gene"), ("programme", "set")):
        loaded = {}
        for held in HELD:
            with np.load(output / f"rows_{kind}_{held}.npz", allow_pickle=False) as store:
                loaded[held] = {key: store[key] for key in store.files}
        labels = np.concatenate([loaded[h][label_key].astype(str) for h in HELD])
        context = np.concatenate([np.full(loaded[h][label_key].size, h) for h in HELD])
        arms = [key for key in loaded[HELD[0]] if "|" in key]
        rows = {arm: np.concatenate([loaded[h][arm] for h in HELD]) for arm in arms}

        def stat(values):
            r = st.cluster_bootstrap_labels(values, labels)
            return {"median": r["median"], "median_ci95": r["median_ci95"], "mean": r["mean"],
                    "by_context_median": {h: float(np.median(values[context == h])) for h in HELD}}

        contrasts = {}
        for name in UTILITIES:
            def row(arm):
                return rows[f"{name}|{arm}"]
            contrasts[f"{name}|D1 KNN{PRIMARY_K}|FULL - CED|FULL"] = row(f"KNN{PRIMARY_K}|FULL") - row("CED|FULL")
            for k in KS:
                if k != PRIMARY_K:
                    contrasts[f"{name}|D1s KNN{k}|FULL - CED|FULL"] = row(f"KNN{k}|FULL") - row("CED|FULL")
            contrasts[f"{name}|D1e KNN{PRIMARY_K}|EFFECT - CED|EFFECT"] = (row(f"KNN{PRIMARY_K}|EFFECT")
                                                                           - row("CED|EFFECT"))
            contrasts[f"{name}|D2 CED|FULL - BASE"] = row("CED|FULL") - row("BASE")
            contrasts[f"{name}|D2k KNN{PRIMARY_K}|FULL - BASE"] = row(f"KNN{PRIMARY_K}|FULL") - row("BASE")
            contrasts[f"{name}|D3 CED|FULL - STRENGTH-PRED"] = row("CED|FULL") - row("STRENGTH-PRED")
            contrasts[f"{name}|D3 KNN{PRIMARY_K}|FULL - STRENGTH-PRED"] = (row(f"KNN{PRIMARY_K}|FULL")
                                                                          - row("STRENGTH-PRED"))
        summaries[kind] = {"rows": int(labels.size), "clusters": int(np.unique(labels).size),
                           "contrasts": {key: stat(value) for key, value in contrasts.items()},
                           "levels": {key: stat(value) for key, value in rows.items()}}
    summary = {"status": "UTILITY_SENSITIVITY_V1, post-hoc diagnostic", "metric": "BU@20 on E_h",
               "note_sha256": _check_note(args),
               "readings": readings(summaries["gene"]["contrasts"], summaries["programme"]["contrasts"]),
               "gene": summaries["gene"], "programme": summaries["programme"], "runtime": _runtime()}
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary["readings"], indent=1))
    for kind in ("gene", "programme"):
        for key, value in summary[kind]["contrasts"].items():
            low, high = value["median_ci95"]
            print(f"{kind} {key}: {value['median']:+.4f} [{low:+.4f}, {high:+.4f}]",
                  {h: round(v, 4) for h, v in value["by_context_median"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("run", "summarize"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--note", required=True)
    parser.add_argument("--note-sha256", required=True)
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--packs")
    parser.add_argument("--c018")
    parser.add_argument("--det4")
    parser.add_argument("--p16")
    parser.add_argument("--gmt")
    args = parser.parse_args()
    if args.stage == "run":
        missing = [name for name in ("held", "packs", "c018", "det4", "p16", "gmt") if not getattr(args, name)]
        if missing:
            parser.error(f"--stage run needs {missing}")
        stage_run(args)
    else:
        stage_summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
