#!/usr/bin/env python3
"""Base top identities, then their STRING neighbours.

This baseline infers likely query genes from the transition and ranks
candidates by STRING proximity to them. The inference step is the base scorer: its top m
candidates for a query are taken as the inferred query genes (anchors). A candidate's
proximity score is its mean positive STRING cosine to the anchors. No response is used,
measured or predicted, so the baseline is legal in the masked regime by construction.

Anchors are chosen from scores alone. The query's own column is not excluded from anchor
selection, because which column is the query is evaluator information.

Grid m in {1, 5, 20}, every value reported. Arms: proximity alone, and proximity fused with
the base scorer by Eq. 5 under FULL (anchors and z-scores over the full context pool) and
EVAL (anchors and z-scores over the eligible pool).

Gate: BASE and CED rows must equal the rows of the kNN-curve run exactly.
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..decision_consistent_effect_v1 import stats as st
from ..four_context_v1 import contract as fc
from ..four_context_v1 import evaluate as ev
from ..knowledge_baselines_v1 import string_knn as sk
from . import p0_strict as p0

HELD = ("RPE1", "HepG2", "Jurkat")
ANCHORS = (1, 5, 20)


def proximity(base_view: np.ndarray, similarity: np.ndarray, pool: np.ndarray, m: int) -> np.ndarray:
    """Mean positive STRING cosine to the base scorer's top-m candidates within ``pool``."""
    columns = np.flatnonzero(pool)
    out = np.zeros(base_view.shape, dtype=np.float64)
    positive = np.maximum(similarity, 0.0)
    for row in range(base_view.shape[0]):
        values = base_view[row, columns]
        top = columns[np.lexsort((columns, -values))[:m]]
        out[row] = positive[top].mean(axis=0)
    return out


def run(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    packs = {name: sk.load_pack(Path(args.packs) / f"{name}.npz", True) for name in HELD}
    rows, labels, gate = {}, {}, {}
    for held in HELD:
        pack = packs[held]
        with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
            eligible = store["eligible"].astype(bool)
        x, _ = sk.string_unit(pack.features)
        x = x.astype(np.float64)
        similarity = x @ x.T
        everything = np.ones(eligible.size, dtype=bool)
        with np.load(Path(args.knn_rows) / f"rows_{held}.npz", allow_pickle=False) as store:
            reference = {key: store[key] for key in ("BASE", "CED|FULL", "CED|EVAL", "query_gene")}
        graded = {"BASE": p0.grade(pack, pack.base, eligible),
                  "CED|FULL": reference["CED|FULL"], "CED|EVAL": reference["CED|EVAL"]}
        gate[held] = float(np.abs(graded["BASE"] - reference["BASE"]).max())
        if not np.array_equal(reference["query_gene"].astype(str), p0.query_labels(pack)):
            raise AssertionError(f"{held}: kNN-curve rows are in another query order")
        for m in ANCHORS:
            full = [proximity(pack.base[v], similarity, everything, m) for v in (0, 1)]
            evaluated = [proximity(pack.base[v], similarity, eligible, m) for v in (0, 1)]
            graded[f"PROX|{m}|ALONE"] = p0.grade(pack, evaluated, eligible)
            graded[f"PROX|{m}|FULL"] = p0.grade(pack, [ev.fuse(pack.base[v], full[v]) for v in (0, 1)], eligible)
            graded[f"PROX|{m}|EVAL"] = p0.grade(
                pack, [p0.fuse_on(pack.base[v], evaluated[v], eligible) for v in (0, 1)], eligible)
        rows[held] = graded
        labels[held] = p0.query_labels(pack)
        with (output / f"rows_{held}.npz").open("xb") as stream:
            np.savez(stream, query_gene=labels[held], **graded)
        print(held, "done", flush=True)

    passes = all(value <= 1e-12 for value in gate.values())
    all_labels = np.concatenate([labels[h] for h in HELD])

    def pooled(first, second):
        values = np.concatenate([rows[h][first] - rows[h][second] for h in HELD])
        result = st.cluster_bootstrap_labels(values, all_labels)
        result["by_context_median"] = {h: float(np.median(rows[h][first] - rows[h][second])) for h in HELD}
        return result

    contrasts = {}
    for m in ANCHORS:
        contrasts[f"PROX|{m}|ALONE - BASE"] = pooled(f"PROX|{m}|ALONE", "BASE")
        for norm in ("FULL", "EVAL"):
            contrasts[f"PROX|{m}|{norm} - BASE"] = pooled(f"PROX|{m}|{norm}", "BASE")
            contrasts[f"PROX|{m}|{norm} - CED|{norm}"] = pooled(f"PROX|{m}|{norm}", f"CED|{norm}")
    record = {"schema": "VCDESIGN_REBUTTAL_STRING_PROXIMITY", "metric": "BU@20", "anchors": ANCHORS,
              "gate_base_max_abs_error": gate, "gate_passes": passes, "contrasts": contrasts,
              "levels": {arm: float(np.median(np.concatenate([rows[h][arm] for h in HELD])))
                         for arm in rows[HELD[0]]},
              "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(),
                          "python": platform.python_version(), "numpy": np.__version__}}
    with (output / "string_proximity.json").open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for key, value in contrasts.items():
        print(key, round(value["median"], 4), [round(v, 4) for v in value["median_ci95"]],
              {h: round(v, 4) for h, v in value["by_context_median"].items()})
    if not passes:
        raise AssertionError(f"BASE rows differ from the kNN-curve run: {gate}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--packs", required=True)
    parser.add_argument("--c018", required=True)
    parser.add_argument("--knn-rows", dest="knn_rows", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
