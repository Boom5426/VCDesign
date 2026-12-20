#!/usr/bin/env python3
"""P1-2: STRING-community masking against a size-matched random-gene control.

Preregistration: ``Paper/notes/P1-2_COMMUNITY_MASKING_PREREG_2026-11-06.md`` (preregistered before the run). This file implements it.

Stages:
    design     communities, folds and the manipulation check; reads no outcome
    context    one held context under one scheme: CED and kNN refits per fold, graded rows
    summarize  the preregistered statistics
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..decision_consistent_effect_v1 import stats as st
from ..four_context_v1 import contract as fc
from ..four_context_v1 import evaluate as ev
from ..four_context_v1 import harness as hn
from ..open_vocab_generalization_v1 import masking as mk
from ..knowledge_baselines_v1 import string_knn as sk
from . import grouped_fit as gf
from . import knn_det
from . import p0_strict as p0

HELD = ("RPE1", "HepG2", "Jurkat")
SCHEMES = ("RANDOM_GENE", "COMMUNITY")
FOLDS = 5
LADDER = (1.0, 2.0, 4.0, 8.0, 16.0)
LEIDEN_SEED = 20261106
NEIGHBOURS = 20
MAX_FOLD_SHARE = 0.25
MAX_RETAINED = 0.5
NAMESPACE = "VCDESIGN_REBUTTAL_P1-2"
KS = (1, 5, 10, 20, 50, 100, 200)
PRIMARY_K = 20
ROBUST_KS = (5, 50)
REPLICATES = 10000
BOOT_SEED = 20260916


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _write(path: Path, record: dict) -> None:
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")


# ---------------------------------------------------------------- design (no outcomes)

def communities(adjacency: Path, gamma: float) -> dict[str, str]:
    import igraph
    import leidenalg

    with np.load(adjacency, allow_pickle=False) as store:
        genes = store["genes"].astype(str)
        edges = np.stack([store["edge_row"], store["edge_col"]], axis=1)
        weights = store["edge_w"].astype(np.float64)
    graph = igraph.Graph(n=genes.size, edges=edges.tolist(), directed=False)
    graph.es["weight"] = weights.tolist()
    partition = leidenalg.find_partition(graph, leidenalg.RBConfigurationVertexPartition,
                                         weights="weight", resolution_parameter=gamma,
                                         seed=LEIDEN_SEED)
    degree = np.asarray(graph.degree())
    membership = np.asarray(partition.membership)
    return {gene: (f"C{membership[i]}" if degree[i] > 0 else f"S:{gene}")
            for i, gene in enumerate(genes.tolist())}


def assign_folds(universe: np.ndarray, community_of: dict[str, str]) -> dict[str, dict[str, int]]:
    groups: dict[str, list[str]] = {}
    for gene in universe.tolist():
        groups.setdefault(community_of.get(gene, f"S:{gene}"), []).append(gene)
    order = sorted(groups.values(), key=lambda members: (
        -len(members), _hash(f"{NAMESPACE}:COMMUNITY:{min(members)}")))
    sizes = [0] * FOLDS
    community_fold = {}
    for members in order:
        fold = int(np.argmin(sizes))
        sizes[fold] += len(members)
        for gene in members:
            community_fold[gene] = fold
    shuffled = sorted(universe.tolist(), key=lambda gene: _hash(f"{NAMESPACE}:RANDOM_GENE:{gene}"))
    random_fold, start = {}, 0
    for fold, size in enumerate(sizes):
        for gene in shuffled[start:start + size]:
            random_fold[gene] = fold
        start += size
    return {"COMMUNITY": community_fold, "RANDOM_GENE": random_fold}


def retained_fraction(packs, held, eligible, fold_of: dict[str, int] | None,
                      published_folds: np.ndarray | None = None) -> np.ndarray:
    """Share of each eligible candidate's 20 nearest atlas neighbours left in its fold's atlas."""
    pack = packs[held]
    training = tuple(name for name in fc.CONTEXTS if name != held)
    atlas = sk.atlas(packs, training, set())
    x, present = sk.string_unit(pack.features)
    ids = np.asarray(pack.ids, dtype=str)
    rows = np.flatnonzero(eligible & present)
    atlas_ids = atlas["ids"]
    if fold_of is not None:
        atlas_fold = np.asarray([fold_of[g] for g in atlas_ids.tolist()])
        own_fold = np.asarray([fold_of[g] for g in ids[rows].tolist()])
    else:
        lookup = dict(zip(ids[eligible].tolist(), published_folds[eligible].tolist()))
        atlas_fold = np.asarray([lookup.get(g, -1) for g in atlas_ids.tolist()])
        own_fold = published_folds[rows]
    out = np.empty(rows.size)
    atlas_x = atlas["x"].astype(np.float64)
    for start in range(0, rows.size, 64):
        block = rows[start:start + 64]
        sims = np.round(x[block].astype(np.float64) @ atlas_x.T, knn_det.PRECISION)
        self_hit = atlas_ids[None, :] == ids[block][:, None]
        sims[self_hit] = -np.inf            # the masked candidate itself is never a neighbour
        top = knn_det.neighbours(sims, NEIGHBOURS)
        removed = atlas_fold[top] == own_fold[start:start + 64][:, None]
        out[start:start + 64] = 1.0 - removed.mean(axis=1)
    return out


def run_design(args):
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "design.json"
    if target.exists():
        raise FileExistsError(target)
    packs = {name: hn.load_pack(name, args.packs) for name in fc.CONTEXTS}
    universe = np.unique(np.concatenate([np.asarray(packs[n].ids, dtype=str) for n in fc.CONTEXTS]))
    eligible, published = {}, {}
    for held in HELD:
        with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
            eligible[held] = store["eligible"].astype(bool)
            published[held] = store["folds"].astype(np.int64)
    record = {"universe": int(universe.size), "ladder": {}, "rule": {
        "max_fold_share": MAX_FOLD_SHARE, "max_median_retained": MAX_RETAINED,
        "neighbours": NEIGHBOURS, "choose": "largest gamma meeting both"}}
    record["published_retained_median"] = {h: float(np.median(retained_fraction(
        packs, h, eligible[h], None, published[h]))) for h in HELD}
    chosen, chosen_folds = None, None
    for gamma in LADDER:
        community_of = communities(Path(args.adjacency), gamma)
        folds = assign_folds(universe, community_of)
        sizes = np.bincount(list(folds["COMMUNITY"].values()), minlength=FOLDS)
        in_universe = [community_of.get(g, f"S:{g}") for g in universe.tolist()]
        _, counts = np.unique(in_universe, return_counts=True)
        retained = {s: np.concatenate([retained_fraction(packs, h, eligible[h], folds[s]) for h in HELD])
                    for s in SCHEMES}
        entry = {"communities_in_universe": int(counts.size),
                 "largest_community": int(counts.max()),
                 "community_size_quantiles": {q: float(np.quantile(counts, float(q)))
                                              for q in ("0.5", "0.9", "0.99")},
                 "fold_sizes": sizes.tolist(), "largest_fold_share": float(sizes.max() / universe.size),
                 "retained_median": {s: float(np.median(v)) for s, v in retained.items()},
                 "retained_mean": {s: float(np.mean(v)) for s, v in retained.items()}}
        entry["meets_rule"] = bool(entry["largest_fold_share"] <= MAX_FOLD_SHARE
                                   and entry["retained_median"]["COMMUNITY"] <= MAX_RETAINED)
        record["ladder"][str(gamma)] = entry
        print(gamma, json.dumps(entry), flush=True)
        if entry["meets_rule"]:
            chosen, chosen_folds = gamma, folds
    record["weak_test"] = chosen is None
    if chosen is None:
        chosen = LADDER[0]
        chosen_folds = assign_folds(universe, communities(Path(args.adjacency), chosen))
    record["chosen_gamma"] = chosen
    np.savez(output / "folds.npz", genes=universe,
             **{s: np.asarray([chosen_folds[s][g] for g in universe.tolist()]) for s in SCHEMES})
    record["runtime"] = {"timestamp": datetime.now(timezone.utc).isoformat(),
                         "python": platform.python_version(), "numpy": np.__version__}
    _write(target, record)
    print("chosen gamma", chosen, "weak" if record["weak_test"] else "")


# ---------------------------------------------------------------- one context, one scheme

def run_context(args):
    held, scheme = args.held, args.scheme
    output = Path(args.output_dir)
    target = output / f"rows_{held}_{scheme}.npz"
    if target.exists():
        raise FileExistsError(target)
    with np.load(output / "folds.npz", allow_pickle=False) as store:
        fold_of = dict(zip(store["genes"].astype(str).tolist(), store[scheme].tolist()))
    packs = {name: hn.load_pack(name, args.packs) for name in fc.CONTEXTS}
    training = tuple(name for name in fc.CONTEXTS if name != held)
    pack = packs[held]
    ids = np.asarray(pack.ids, dtype=str)
    full = hn.training_pool(packs, training)
    supervised = np.unique(gf.row_identities(full["keys"]))
    eligible = np.isin(ids, supervised) & np.asarray(pack.present, dtype=bool)
    with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
        if not np.array_equal(store["eligible"].astype(bool), eligible):
            raise AssertionError(f"{held}: eligible set differs from C-018")
    folds = np.asarray([fold_of[g] for g in ids.tolist()])
    removed_by_fold = [np.asarray([g for g, f in fold_of.items() if f == fold]) for fold in range(FOLDS)]

    raw_seen_model, unit_seen_model = p0.FITTERS["FROZEN"](full, training)
    ced = {"raw": raw_seen_model.effect(pack.features, pack.present),
           "unit": unit_seen_model.effect(pack.features, pack.present)}
    atlas = sk.atlas(packs, training, set())
    x, present = sk.string_unit(pack.features)
    knn = {(mode, k): knn_det.predict_det(x, present, atlas, k, mode) for mode in sk.MODES for k in KS}
    audit = {"folds": []}
    for fold in range(FOLDS):
        inside = eligible & (folds == fold)
        pool = mk.masked_training_pool(packs, training, removed_by_fold[fold])
        raw_model, unit_model = p0.FITTERS["FROZEN"](pool, training)
        ced["raw"][inside] = raw_model.effect(pack.features[inside], pack.present[inside])
        ced["unit"][inside] = unit_model.effect(pack.features[inside], pack.present[inside])
        train = sk.subset_atlas(atlas, set(removed_by_fold[fold].tolist()))
        if set(ids[inside].tolist()) & set(train["ids"].tolist()):
            raise AssertionError("a masked candidate survived in the kNN atlas")
        for mode in sk.MODES:
            for k in KS:
                knn[mode, k][inside] = knn_det.predict_det(x[inside], present[inside], train, k, mode)
        audit["folds"].append({"graded_candidates": int(inside.sum()),
                               "training_rows": int(np.asarray(pool["present"]).sum()),
                               "atlas_genes": int(train["ids"].size),
                               "raw_penalty": raw_model.penalty, "unit_penalty": unit_model.penalty})
        print(f"{held} {scheme} fold {fold} done", flush=True)

    rows = {"BASE": p0.grade(pack, pack.base, eligible)}
    for target_mode, effect in ced.items():
        cos = [ev.effect_cosine(pack.query_responses, effect, v) for v in (0, 1)]
        rows[f"CED|{target_mode}|FULL"] = p0.grade(pack, [ev.fuse(pack.base[v], cos[v]) for v in (0, 1)], eligible)
        rows[f"CED|{target_mode}|EVAL"] = p0.grade(
            pack, [p0.fuse_on(pack.base[v], cos[v], eligible) for v in (0, 1)], eligible)
    for (mode, k), effect in knn.items():
        cos = [knn_det.effect_cosine_det(pack.query_responses, effect, v) for v in (0, 1)]
        rows[f"KNN|{mode}|{k}|FULL"] = p0.grade(pack, [ev.fuse(pack.base[v], cos[v]) for v in (0, 1)], eligible)
        rows[f"KNN|{mode}|{k}|EVAL"] = p0.grade(
            pack, [p0.fuse_on(pack.base[v], cos[v], eligible) for v in (0, 1)], eligible)
    with target.open("xb") as stream:
        np.savez(stream, query_gene=p0.query_labels(pack), **rows)
    audit.update({"held": held, "scheme": scheme, "eligible": int(eligible.sum()),
                  "graded_per_fold": [int((eligible & (folds == f)).sum()) for f in range(FOLDS)],
                  "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(),
                              "python": platform.python_version(), "numpy": np.__version__}})
    _write(output / f"context_{held}_{scheme}.json", audit)


# ---------------------------------------------------------------- statistics

def _draws(labels: np.ndarray):
    clusters, inverse = np.unique(labels, return_inverse=True)
    members = [np.flatnonzero(inverse == c) for c in range(clusters.size)]
    generator = np.random.default_rng(BOOT_SEED)
    for _ in range(REPLICATES):
        chosen = generator.integers(0, clusters.size, clusters.size)
        yield np.concatenate([members[c] for c in chosen])


def ratio_interval(numerator: np.ndarray, denominator: np.ndarray, labels: np.ndarray) -> dict:
    values = [np.median(numerator[i]) / np.median(denominator[i]) for i in _draws(labels)]
    point = float(np.median(numerator) / np.median(denominator))
    return {"point": point, "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]}


def run_summarize(args):
    output = Path(args.output_dir)
    target = output / "summary.json"
    if target.exists():
        raise FileExistsError(target)
    rows = {s: {} for s in SCHEMES}
    labels = None
    for scheme in SCHEMES:
        parts = [np.load(output / f"rows_{h}_{scheme}.npz", allow_pickle=False) for h in HELD]
        keys = [k for k in parts[0].files if k != "query_gene"]
        rows[scheme] = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        names = np.concatenate([p["query_gene"].astype(str) for p in parts])
        if labels is not None and not np.array_equal(labels, names):
            raise AssertionError("schemes disagree on query order")
        labels = names
    if not np.array_equal(rows["COMMUNITY"]["BASE"], rows["RANDOM_GENE"]["BASE"]):
        raise AssertionError("BASE differs between schemes; the base scorer must be untouched")
    base = rows["COMMUNITY"]["BASE"]

    def stat(values):
        r = st.cluster_bootstrap_labels(values, labels)
        return {"median": r["median"], "median_ci95": r["median_ci95"], "mean": r["mean"]}

    summary = {"gain": {}, "drop": {}, "retention": {}, "difference_in_drops": {}, "head_to_head_COMMUNITY": {}}
    arms = [k for k in rows["COMMUNITY"] if k != "BASE"]
    for arm in arms:
        g = {s: rows[s][arm] - base for s in SCHEMES}
        summary["gain"][arm] = {s: stat(g[s]) for s in SCHEMES}
        summary["drop"][arm] = stat(rows["RANDOM_GENE"][arm] - rows["COMMUNITY"][arm])
    for norm in ("FULL", "EVAL"):
        ced_arm = f"CED|unit|{norm}"
        for arm in [ced_arm, f"CED|raw|{norm}"] + [f"KNN|{m}|{k}|{norm}" for m in sk.MODES for k in KS]:
            summary["retention"][arm] = ratio_interval(rows["COMMUNITY"][arm] - base,
                                                       rows["RANDOM_GENE"][arm] - base, labels)
        for mode, k in [("raw", PRIMARY_K)] + [("raw", k) for k in ROBUST_KS] + [("unit", PRIMARY_K)]:
            knn_arm = f"KNN|{mode}|{k}|{norm}"
            ced_drop = rows["RANDOM_GENE"][ced_arm] - rows["COMMUNITY"][ced_arm]
            knn_drop = rows["RANDOM_GENE"][knn_arm] - rows["COMMUNITY"][knn_arm]
            summary["difference_in_drops"][f"{ced_arm} vs {knn_arm}"] = stat(ced_drop - knn_drop)
        for mode in sk.MODES:
            for k in KS:
                knn_arm = f"KNN|{mode}|{k}|{norm}"
                summary["head_to_head_COMMUNITY"][f"{knn_arm} - {ced_arm}"] = stat(
                    rows["COMMUNITY"][knn_arm] - rows["COMMUNITY"][ced_arm])
    primary = summary["difference_in_drops"][f"CED|unit|FULL vs KNN|raw|{PRIMARY_K}|FULL"]
    robust = [summary["difference_in_drops"][f"CED|unit|FULL vs KNN|{m}|{k}|FULL"]["median"]
              for m, k in [("raw", 5), ("raw", 50), ("unit", PRIMARY_K)]]
    summary["primary"] = {"difference_in_drops": primary,
                          "robust_sign_agreement": bool(all(np.sign(v) == np.sign(primary["median"]) for v in robust))}
    summary["runtime"] = {"timestamp": datetime.now(timezone.utc).isoformat(),
                          "python": platform.python_version(), "numpy": np.__version__}
    _write(target, summary)
    for arm in ("CED|unit|FULL", f"KNN|raw|{PRIMARY_K}|FULL", "KNN|raw|5|FULL", "KNN|raw|50|FULL"):
        g = summary["gain"][arm]
        print(arm, {s: round(g[s]["median"], 4) for s in SCHEMES},
              "retention", round(summary["retention"][arm]["point"], 3),
              [round(v, 3) for v in summary["retention"][arm]["ci95"]])
    print("primary difference in drops", round(primary["median"], 4),
          [round(v, 4) for v in primary["median_ci95"]], "robust", summary["primary"]["robust_sign_agreement"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("design", "context", "summarize"), required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--packs")
    parser.add_argument("--c018")
    parser.add_argument("--adjacency")
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--scheme", choices=SCHEMES)
    args = parser.parse_args()
    {"design": run_design, "context": run_context, "summarize": run_summarize}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
