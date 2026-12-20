#!/usr/bin/env python3
"""Read-only analyses for the revision (roadmap 2026-11-11, section 8.1 item 3). Descriptive only.

Nothing here is preregistered, and nothing selects a model, a threshold or a target. Every input is
a frozen artifact: the cached packs, the C-018 masked effects, the det4 kNN effects (recomputed and
checked against their recorded sha256), the P1-6 rows, targets and base scores, and the det4 graded
rows. Rules below were fixed in this docstring before any number was computed.

Stages:
    programme  P1-6 strata (context x direction) and Hallmark redundancy:
               - correlation of the 39 programmes' utility vectors over the K562 inclusion
                 candidates (the population and data the inclusion rule used);
               - participation-ratio effective number N_eff = p^2 / ||C||_F^2;
               - groups: average linkage on 1 - |Pearson|, cut at distance 0.5;
               - primary and key secondary contrasts re-bootstrapped with groups as clusters.
    coverage   single-gene targets, masked regime: kNN20 (raw, det4) against CED (unit, C-018).
               - query level: BU@20 difference by tertile (pooled over contexts) of the query's
                 module density, the mean of its 20 largest STRING cosines to other eligible
                 candidates; also by whether the query gene is in the training atlas;
               - candidate level: cosine of predicted to measured (consensus) response, by tertile
                 of neighbour support, the mean of the 20 largest positive STRING cosines to genes
                 left in the candidate's fold atlas.
    pdgap      prediction against decision, single-gene targets, eligible pool, masked regime:
               - fit: median cos(predicted, measured consensus) over eligible candidates;
               - specificity: mean cosine of each unit prediction to the candidate-mean prediction;
               - decision: pooled median effect-only BU@20 (det4 rows);
               - rank concordance: median over query-views of Spearman(score, utility) on E_h
                 without the query's own column;
               - top-20 overlap between CED and kNN20 picks, effect-only and fused.
               Programme targets: the same Spearman per target for BASE, CED, kNN20, kNN200 and
               MEASURED. Forward-model scores were not saved, so their concordance is not computed.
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
KS = (1, 5, 10, 20, 50, 100, 200)
TOP = 20
GROUP_CUT = 0.5


def participation_ratio(correlation: np.ndarray) -> float:
    """p^2 / ||C||_F^2: p for independent items, 1 for identical items."""
    correlation = np.asarray(correlation, dtype=np.float64)
    return float(correlation.shape[0] ** 2 / np.sum(correlation * correlation))


def average_linkage_groups(correlation: np.ndarray, cut: float = GROUP_CUT) -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    distance = 1.0 - np.abs(np.asarray(correlation, dtype=np.float64))
    np.fill_diagonal(distance, 0.0)
    distance = (distance + distance.T) / 2.0
    return fcluster(linkage(squareform(distance, checks=False), "average"), t=cut, criterion="distance")


def rank_concordance(scores: np.ndarray, utility: np.ndarray, columns: np.ndarray,
                     self_positions: np.ndarray) -> np.ndarray:
    """Per-row Spearman(score, utility) over ``columns``, the row's own column left out."""
    from scipy.stats import rankdata

    out = np.empty(scores.shape[0])
    for row in range(scores.shape[0]):
        keep = columns[columns != self_positions[row]] if self_positions[row] >= 0 else columns
        a, b = rankdata(scores[row, keep]), rankdata(utility[row, keep])
        a, b = a - a.mean(), b - b.mean()
        denominator = np.sqrt(np.sum(a * a) * np.sum(b * b))
        out[row] = np.sum(a * b) / denominator if denominator > 0 else np.nan
    return out


def _specificity(effect: np.ndarray) -> float:
    from ..four_context_v1 import evaluate as ev

    unit = ev.unit(np.asarray(effect, dtype=np.float64))
    unit = unit[np.linalg.norm(effect, axis=1) > 0]
    centre = unit.mean(axis=0)
    return float(np.mean(unit @ (centre / np.linalg.norm(centre))))


def _fit(effect: np.ndarray, measured: np.ndarray) -> np.ndarray:
    from ..four_context_v1 import evaluate as ev

    present = np.linalg.norm(effect, axis=1) > 0
    out = np.full(effect.shape[0], np.nan)
    out[present] = np.sum(ev.unit(effect[present]) * ev.unit(measured[present]), axis=1)
    return out


def _stat(values, labels) -> dict:
    from ..decision_consistent_effect_v1 import stats as st

    values = np.asarray(values, dtype=np.float64)
    keep = np.isfinite(values)
    if not keep.any():      # e.g. candidates without STRING: the kNN predicts nothing for them
        return {"median": None, "median_ci95": None, "n": 0, "clusters": 0}
    r = st.cluster_bootstrap_labels(values[keep], np.asarray(labels)[keep])
    return {"median": r["median"], "median_ci95": r["median_ci95"], "n": int(keep.sum()),
            "clusters": int(np.unique(np.asarray(labels)[keep]).size)}


def _write(path: Path, value: dict) -> None:
    value["runtime"] = {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                        "numpy": np.__version__}
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=float)
        stream.write("\n")


def _inputs(args, held):
    """Pack, C-018 effects and det4 kNN effects for one held context, hashes checked."""
    from ..four_context_v1 import harness as hn
    from . import programme_targets as pt

    pack = hn.load_pack(held, args.packs)
    with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
        eligible, folds = store["eligible"].astype(bool), store["folds"].astype(np.int64)
        ced = {"unit": store["unit_cross"], "raw": store["raw_cross"]}
    knn = pt.knn_effects(Path(args.packs), held, eligible, folds)
    det4 = json.loads((Path(args.det4) / "knn_curve.json").read_text())["effect_sha256"]
    for k, effect in knn.items():
        if hashlib.sha256(np.ascontiguousarray(effect).tobytes()).hexdigest() != det4[f"{held}|raw|{k}"]:
            raise AssertionError(f"{held} k={k}: kNN effect differs from det4")
    return pack, eligible, folds, ced, knn


# ----------------------------------------------------------------------------- stages

def stage_programme(args):
    from ..decision_consistent_effect_v1 import stats as st
    from ..four_context_v1 import harness as hn
    from . import programme_targets as pt

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    p16 = Path(args.p16)
    registry = json.loads((p16 / "registry.json").read_text())
    with np.load(p16 / "targets.npz", allow_pickle=False) as store:
        vectors, labels, genes = store["vectors"], store["labels"].astype(str), store["genes"].astype(str)
    positive = vectors[0::2]
    names = labels[0::2]
    # Redundancy on the inclusion population: K562 candidates in the held libraries.
    k562 = hn.load_pack("K562", args.packs)
    library = pt.library_ids(Path(args.packs), HELD)
    keep = np.isin(k562.ids, np.asarray(sorted(library)))
    own = pt.own_columns(k562.ids[keep], genes)
    # Both views' utilities, concatenated per programme (U_v uses view 1 - v responses).
    utility = np.concatenate([pt.own_removed_cosine(positive, k562.responses[v][keep], own) for v in (0, 1)],
                             axis=1)
    correlation = np.corrcoef(utility)
    groups = average_linkage_groups(correlation)
    group_of = dict(zip(names.tolist(), groups.tolist()))
    jaccard = np.zeros((names.size, names.size))
    support = positive > 0
    for i in range(names.size):
        for j in range(names.size):
            jaccard[i, j] = (support[i] & support[j]).sum() / (support[i] | support[j]).sum()
    held_neff = {}
    for held in HELD:
        pack = hn.load_pack(held, args.packs)
        with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
            columns = np.flatnonzero(store["eligible"])
        own_held = pt.own_columns(pack.ids[columns], genes)
        u = np.concatenate([pt.own_removed_cosine(positive, pack.responses[v][columns], own_held) for v in (0, 1)],
                           axis=1)
        held_neff[held] = participation_ratio(np.corrcoef(u))

    rows, sets, signs, context = {}, [], [], []
    for held in HELD:
        with np.load(p16 / f"rows_{held}.npz", allow_pickle=False) as store:
            for key in store.files:
                if key not in ("set", "sign", "view"):
                    rows.setdefault(key, []).append(store[key])
            sets.append(store["set"].astype(str))
            signs.append(store["sign"])
            context.append(np.full(store["set"].size, held))
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    sets, signs, context = np.concatenate(sets), np.concatenate(signs), np.concatenate(context)
    group_labels = np.asarray([f"G{group_of[s]}" for s in sets])
    contrasts = {"primary BASE+CED - BASE": rows["CED|FULL|s1.0"] - rows["BASE|s1.0"],
                 "key secondary BASE+KNN20 - BASE+CED": rows["KNN|20|FULL|s1.0"] - rows["CED|FULL|s1.0"],
                 "CED alone - BASE": rows["CED|EFFECT"] - rows["BASE|s1.0"],
                 "KNN20 alone - CED alone": rows["KNN|20|EFFECT"] - rows["CED|EFFECT"],
                 "CED alone - BASE+CED": rows["CED|EFFECT"] - rows["CED|FULL|s1.0"]}
    grouped = {name: {"set_clusters": _stat(v, sets), "group_clusters": _stat(v, group_labels)}
               for name, v in contrasts.items()}
    arms = ("BASE|s1.0", "CED|EFFECT", "CED|FULL|s1.0", "KNN|20|EFFECT", "KNN|20|FULL|s1.0", "KNN|200|EFFECT",
            "MEASURED", "MEMBER")
    strata = {}
    for held in HELD + ("pooled",):
        for sign in (1, -1, 0):
            mask = (context == held if held != "pooled" else np.ones(sets.size, bool)) & \
                   (signs == sign if sign != 0 else np.ones(sets.size, bool))
            key = f"{held}|{ {1: 'up', -1: 'down', 0: 'both'}[sign] }"
            strata[key] = {"levels": {a: _stat(rows[a][mask], sets[mask]) for a in arms},
                           "contrasts": {n: _stat(v[mask], sets[mask]) for n, v in contrasts.items()}}
    per_set = {name: {"group": int(group_of[name]),
                      "primary_median": float(np.median(contrasts["primary BASE+CED - BASE"][sets == name])),
                      "ced_alone_minus_base": float(np.median(contrasts["CED alone - BASE"][sets == name])),
                      "measured": float(np.median(rows["MEASURED"][sets == name])),
                      "k562_split_half": registry["sets"][name]["primary"]["split_half_spearman"]}
               for name in names.tolist()}
    leave_one_group = {}
    for g in sorted(set(groups.tolist())):
        mask = group_labels != f"G{g}"
        leave_one_group[f"G{g}"] = float(np.median(contrasts["primary BASE+CED - BASE"][mask]))
    off = ~np.eye(names.size, dtype=bool)
    record = {"sets": int(names.size), "k562_candidates": int(keep.sum()),
              "N_eff_k562_participation_ratio": participation_ratio(correlation),
              "N_eff_held_descriptive": held_neff,
              "abs_correlation_offdiag": {"median": float(np.median(np.abs(correlation[off]))),
                                          "max": float(np.max(np.abs(correlation[off])))},
              "jaccard_offdiag": {"median": float(np.median(jaccard[off])), "max": float(np.max(jaccard[off]))},
              "groups": {f"G{g}": sorted(n for n, x in group_of.items() if x == g) for g in sorted(set(groups.tolist()))},
              "group_rule": f"average linkage on 1 - |Pearson| of K562 utilities, cut at {GROUP_CUT}",
              "contrasts_set_vs_group_clusters": grouped, "strata": strata, "per_set": per_set,
              "primary_median_leaving_out_each_group": leave_one_group,
              "bootstrap": {"replicates": st.dc.BOOTSTRAP_REPLICATES, "seed": st.dc.BOOTSTRAP_SEED}}
    _write(output / "programme.json", record)
    print(json.dumps({"N_eff": record["N_eff_k562_participation_ratio"], "held": held_neff,
                      "groups": len(record["groups"]),
                      "grouped": {k: (round(v["group_clusters"]["median"], 4),
                                      [round(x, 4) for x in v["group_clusters"]["median_ci95"]])
                                  for k, v in grouped.items()},
                      "leave_one_group_range": [min(leave_one_group.values()), max(leave_one_group.values())]},
                     indent=1))


def stage_coverage(args):
    from ..four_context_v1 import contract as fc
    from ..four_context_v1 import evaluate as ev
    from ..knowledge_baselines_v1 import string_knn as sk
    from . import p0_strict as p0

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    skpacks = {name: sk.load_pack(Path(args.packs) / f"{name}.npz", name in HELD) for name in fc.CONTEXTS}
    query_rows, candidate_rows = [], []
    for held in HELD:
        pack, eligible, folds, ced, knn = _inputs(args, held)
        ids = np.asarray(pack.ids, dtype=str)
        x, present = sk.string_unit(pack.features)
        training = tuple(name for name in fc.CONTEXTS if name != held)
        full = sk.atlas(skpacks, training, set())
        atlas_ids = set(full["ids"].tolist())
        columns = np.flatnonzero(eligible)
        # query level
        positions = np.asarray(pack.self_positions)
        density = np.full(positions.size, np.nan)
        for i, q in enumerate(positions):
            if present[q]:
                others = columns[(columns != q) & present[columns]]
                sims = np.sort(np.asarray(x[others], dtype=np.float64) @ np.asarray(x[q], dtype=np.float64))[::-1]
                density[i] = float(np.mean(sims[:TOP]))
        in_atlas = np.asarray([ids[q] in atlas_ids for q in positions])
        with np.load(Path(args.det4_rows) / f"rows_{held}.npz", allow_pickle=False) as store:
            if not np.array_equal(store["query_gene"].astype(str), p0.query_labels(pack)):
                raise AssertionError(f"{held}: det4 rows in another order")
            fused = store["KNN|raw|20|FULL"] - store["CED|FULL"]
            effect = store["KNN|raw|20|EFFECT"] - store["CED|EFFECT"]
        query_rows.append({"context": np.full(fused.size, held), "gene": p0.query_labels(pack),
                           "density": np.concatenate([density, density]),
                           "in_atlas": np.concatenate([in_atlas, in_atlas]), "fused": fused, "effect": effect})
        # candidate level
        measured = ev.consensus(pack.responses)
        support = np.full(ids.size, np.nan)
        for fold in range(5):
            inside = eligible & (folds == fold)
            train = sk.subset_atlas(full, set(ids[inside].tolist()))
            atlas_x = np.asarray(train["x"], dtype=np.float64)
            rows = np.flatnonzero(inside & present)
            sims = np.asarray(x[rows], dtype=np.float64) @ atlas_x.T
            top = -np.sort(-sims, axis=1)[:, :TOP]
            support[rows] = np.mean(np.maximum(top, 0.0), axis=1)
        candidate_rows.append({"context": np.full(columns.size, held), "gene": ids[columns],
                               "support": support[columns],
                               "fit_ced": _fit(ced["unit"], measured)[columns],
                               "fit_knn20": _fit(knn[20], measured)[columns],
                               "fit_knn1": _fit(knn[1], measured)[columns]})
        print(f"{held} coverage done", flush=True)

    q = {k: np.concatenate([r[k] for r in query_rows]) for k in query_rows[0]}
    c = {k: np.concatenate([r[k] for r in candidate_rows]) for k in candidate_rows[0]}
    finite = np.isfinite(q["density"])
    cuts = np.quantile(q["density"][finite], [1 / 3, 2 / 3])
    tertile = np.where(~finite, "no STRING", np.where(q["density"] <= cuts[0], "low",
                                                      np.where(q["density"] <= cuts[1], "mid", "high")))
    by_density = {t: {"fused KNN20 - CED": _stat(q["fused"][tertile == t], q["gene"][tertile == t]),
                      "effect KNN20 - CED": _stat(q["effect"][tertile == t], q["gene"][tertile == t])}
                  for t in ("low", "mid", "high", "no STRING")}
    by_atlas = {str(v): {"fused KNN20 - CED": _stat(q["fused"][q["in_atlas"] == v], q["gene"][q["in_atlas"] == v]),
                         "effect KNN20 - CED": _stat(q["effect"][q["in_atlas"] == v], q["gene"][q["in_atlas"] == v])}
                for v in (True, False) if (q["in_atlas"] == v).any()}
    cfinite = np.isfinite(c["support"])
    ccuts = np.quantile(c["support"][cfinite], [1 / 3, 2 / 3])
    ctertile = np.where(~cfinite, "no STRING", np.where(c["support"] <= ccuts[0], "low",
                                                        np.where(c["support"] <= ccuts[1], "mid", "high")))
    by_support = {}
    for t in ("low", "mid", "high", "no STRING"):
        m = ctertile == t
        by_support[t] = {"candidates": int(m.sum()),
                         "fit_ced_median": float(np.nanmedian(c["fit_ced"][m])) if m.any() else None,
                         "fit_knn20_median": float(np.nanmedian(c["fit_knn20"][m])) if m.any() else None,
                         "fit_knn1_median": float(np.nanmedian(c["fit_knn1"][m])) if m.any() else None,
                         "fit_knn20_minus_ced": _stat(c["fit_knn20"][m] - c["fit_ced"][m], c["gene"][m]) if m.any() else None}
    record = {"query_density_tertile_cuts": cuts.tolist(), "candidate_support_tertile_cuts": ccuts.tolist(),
              "query_level_by_density": by_density, "query_level_by_query_in_atlas": by_atlas,
              "query_in_atlas_share": float(np.mean(q["in_atlas"])),
              "candidate_level_by_support": by_support,
              "spearman_density_vs_fused_difference": _spearman(q["density"][finite], q["fused"][finite]),
              "spearman_density_vs_effect_difference": _spearman(q["density"][finite], q["effect"][finite]),
              "note": "descriptive stratification; association, not a causal effect of coverage"}
    _write(output / "coverage.json", record)
    print(json.dumps({t: {k: round(v["median"], 4) for k, v in d.items()} for t, d in by_density.items()}, indent=1))
    print(json.dumps({t: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()
                          if not isinstance(v, dict)} for t, d in by_support.items()}, indent=1))


def _spearman(a, b) -> float:
    from . import programme_targets as pt
    return pt.spearman(np.asarray(a), np.asarray(b))


def stage_pdgap(args):
    from ..four_context_v1 import evaluate as ev
    from ..decision_consistent_effect_v1 import stats as st
    from . import knn_det
    from . import p0_strict as p0
    from . import programme_targets as pt

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fits, specificity, concord, overlap, labels, gates = {}, {}, {}, {}, {}, {}
    programme = {}
    p16 = Path(args.p16)
    with np.load(p16 / "targets.npz", allow_pickle=False) as store:
        vectors, genes = store["vectors"], store["genes"].astype(str)
    for held in HELD:
        pack, eligible, folds, ced, knn = _inputs(args, held)
        ids = np.asarray(pack.ids, dtype=str)
        columns = np.flatnonzero(eligible)
        measured = ev.consensus(pack.responses)
        effects = {"CED|unit": ced["unit"], "CED|raw": ced["raw"], **{f"KNN|{k}": e for k, e in knn.items()}}
        positions = np.asarray(pack.self_positions)
        for name, effect in effects.items():
            fits.setdefault(name, []).append(_fit(effect, measured)[columns])
            specificity.setdefault(name, {})[held] = _specificity(effect[columns])
            cosine_of = knn_det.effect_cosine_det if name.startswith("KNN") else ev.effect_cosine
            if name in ("CED|unit", "KNN|1", "KNN|5", "KNN|20", "KNN|200"):
                for view in (0, 1):
                    scores = cosine_of(pack.query_responses, effect, view)
                    concord.setdefault(f"{name}|EFFECT", []).append(
                        rank_concordance(scores, pack.utility[view], columns, positions))
                    if name in ("CED|unit", "KNN|20"):
                        concord.setdefault(f"{name}|FULL", []).append(rank_concordance(
                            ev.fuse(pack.base[view], scores), pack.utility[view], columns, positions))
        for view in (0, 1):
            concord.setdefault("BASE", []).append(rank_concordance(pack.base[view], pack.utility[view], columns,
                                                                   positions))
            labels.setdefault("query", []).append(ids[positions])
        ced_scores = [ev.effect_cosine(pack.query_responses, ced["unit"], v) for v in (0, 1)]
        knn_scores = [knn_det.effect_cosine_det(pack.query_responses, knn[20], v) for v in (0, 1)]
        # Gate: the scores analysed here are the ones that produced the det4 BU rows.
        with np.load(Path(args.det4_rows) / f"rows_{held}.npz", allow_pickle=False) as store:
            for key, scores in (("CED|FULL", [ev.fuse(pack.base[v], ced_scores[v]) for v in (0, 1)]),
                                ("CED|EFFECT", ced_scores),
                                ("KNN|raw|20|FULL", [ev.fuse(pack.base[v], knn_scores[v]) for v in (0, 1)])):
                error = float(np.abs(p0.grade(pack, scores, eligible) - store[key]).max())
                gates[f"{held}|{key}"] = error
                if error > 1e-12:
                    raise AssertionError(f"{held} {key}: rebuilt rows differ from det4 by {error}")
        overlap.setdefault("effect CED vs KNN20", []).append(
            st.per_query_overlap(ced_scores, knn_scores, ids, positions, eligible, budget=TOP))
        overlap.setdefault("fused CED vs KNN20", []).append(st.per_query_overlap(
            [ev.fuse(pack.base[v], ced_scores[v]) for v in (0, 1)],
            [ev.fuse(pack.base[v], knn_scores[v]) for v in (0, 1)], ids, positions, eligible, budget=TOP))
        # programme targets
        with np.load(p16 / f"base_{held}.npz", allow_pickle=False) as store:
            base = [store[f"base_1.0_{v}"] for v in (0, 1)]
        own = pt.own_columns(ids, genes)
        queries = np.stack([vectors, vectors])
        nobody = np.full(vectors.shape[0], -1)
        utilities = [pt.own_removed_cosine(vectors, pack.responses[1 - v], own) for v in (0, 1)]
        arms = {"BASE": base,
                "CED": [ev.effect_cosine(queries, ced["unit"], v) for v in (0, 1)],
                "KNN20": [knn_det.effect_cosine_det(queries, knn[20], v) for v in (0, 1)],
                "KNN200": [knn_det.effect_cosine_det(queries, knn[200], v) for v in (0, 1)],
                "MEASURED": [pt.own_removed_cosine(vectors, pack.responses[v], own) for v in (0, 1)]}
        # Gate: the programme scores analysed here reproduce the P1-6 rows.
        with np.load(p16 / f"rows_{held}.npz", allow_pickle=False) as store:
            for name, key in (("BASE", "BASE|s1.0"), ("CED", "CED|EFFECT"), ("KNN20", "KNN|20|EFFECT"),
                              ("MEASURED", "MEASURED")):
                error = float(np.abs(pt.grade_views(arms[name], utilities, ids, eligible, nobody) - store[key]).max())
                gates[f"{held}|programme|{key}"] = error
                if error > 1e-12:
                    raise AssertionError(f"{held} programme {key}: rebuilt rows differ from P1-6 by {error}")
        for view in (0, 1):
            for name, scores in arms.items():
                programme.setdefault(name, []).append(rank_concordance(scores[view], utilities[view], columns,
                                                                       nobody))
        print(f"{held} pdgap done", flush=True)

    query = np.concatenate(labels["query"])
    decision = {}
    for held in HELD:
        with np.load(Path(args.det4_rows) / f"rows_{held}.npz", allow_pickle=False) as store:
            for key in ["CED|EFFECT"] + [f"KNN|raw|{k}|EFFECT" for k in KS]:
                decision.setdefault(key, []).append(store[key])
    decision = {k: float(np.median(np.concatenate(v))) for k, v in decision.items()}
    table = {}
    for name in fits:
        fit = np.concatenate(fits[name])
        row = {"fit_median_cos": float(np.nanmedian(fit)),
               "specificity_mean": float(np.mean(list(specificity[name].values()))),
               "specificity_by_context": specificity[name]}
        key = "CED|EFFECT" if name == "CED|unit" else (f"KNN|raw|{name.split('|')[1]}|EFFECT" if name.startswith("KNN") else None)
        if key:
            row["decision_effect_only_BU20"] = decision[key]
        table[name] = row
    concordance = {k: _stat(np.concatenate(v), query) for k, v in concord.items()}
    overlaps = {k: _stat(np.concatenate(v), query) for k, v in overlap.items()}
    sets = np.tile(np.repeat(np.asarray([f"S{i}" for i in range(vectors.shape[0] // 2)]), 2), 6)
    programme_concordance = {k: _stat(np.concatenate(v), sets) for k, v in programme.items()}
    forward = {}
    for directory, tag in ((args.p13, "FWD"), (args.fwdc, "FWD-C")):
        if directory:
            for path in sorted(Path(directory).glob("posthoc_diag_*.json")):
                d = json.loads(path.read_text())
                forward[f"{tag}|{d['held']}"] = {"specificity_seen": d["real_source"]["specificity_cos_to_candidate_mean"],
                                                 "ridge_seen_specificity": d["ridge_unit_seen_specificity"]}
            for path in sorted(Path(directory).glob("run_*.json")):
                d = json.loads(path.read_text())
                if isinstance(d.get("training"), dict) and "seen_specificity" in d["training"]:
                    forward[f"{tag}|{path.stem}"] = {"specificity_seen": d["training"]["seen_specificity"]}
    record = {"gates_max_abs_error": gates, "single_gene_fit_specificity_decision": table, "single_gene_rank_concordance": concordance,
              "single_gene_top20_overlap": overlaps, "programme_rank_concordance": programme_concordance,
              "forward_specificity_from_saved_records": forward,
              "not_computed": "forward-model rank concordance and fit on E_h: forward scores were not saved"}
    _write(output / "pdgap.json", record)
    for name, row in table.items():
        print(name, {k: (round(v, 4) if isinstance(v, float) else None) for k, v in row.items()
                     if not isinstance(v, dict)})
    print({k: round(v["median"], 4) for k, v in concordance.items()})
    print({k: round(v["median"], 4) for k, v in overlaps.items()})
    print({k: round(v["median"], 4) for k, v in programme_concordance.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("programme", "coverage", "pdgap"), required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--packs", required=True)
    parser.add_argument("--c018", required=True)
    parser.add_argument("--det4", help="det4 run directory (knn_curve.json with effect hashes)")
    parser.add_argument("--det4-rows", dest="det4_rows", help="det4 run directory (graded rows)")
    parser.add_argument("--p16", help="P1-6 run directory")
    parser.add_argument("--p13", help="P1-3 run directory (post-hoc diagnostic JSONs)")
    parser.add_argument("--fwdc", help="centred forward run directory")
    args = parser.parse_args()
    {"programme": stage_programme, "coverage": stage_coverage, "pdgap": stage_pdgap}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
