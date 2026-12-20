#!/usr/bin/env python3
"""STRING-kNN as a k-sensitivity curve.

The two September runs chose k by inner CV on the median cosine between a predicted and
a held-out response. That criterion rises monotonically in k over the whole grid, so it
always returned the largest k offered (50 in v1, 200 in v2), and the head-to-head margin
against CED was a property of the grid. This reports BU@20 at every k instead, with no
selection.

Neighbour prediction, atlas construction and masking are the frozen
``knowledge_baselines_v1.string_knn`` functions, called at a fixed k. CED is the published
C-018 unit-direction masked effect. Both are fused with the base scorer under the
published full-pool normalization (FULL) and under evaluated-pool normalization (EVAL).

Gate: raw mode at k=50 must reproduce the v1 per-query rows and k=200 the v2 rows.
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
from ..open_vocab_generalization_v1 import masking as mk
from ..knowledge_baselines_v1 import string_knn as sk
from . import knn_det
from . import p0_strict as p0

HELD = ("RPE1", "HepG2", "Jurkat")
KS = (1, 5, 10, 20, 50, 100, 200)
MODES = ("raw", "unit")
GATES = {50: "v1", 200: "v2"}
TOLERANCE = 1e-12


def run(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    # The frozen kNN loader: the atlas needs fit_mask and the training responses.
    packs = {name: sk.load_pack(Path(args.packs) / f"{name}.npz", name in HELD)
             for name in fc.CONTEXTS}
    rows, labels, gate, audit, hashes = {}, {}, {}, {}, {}
    predict = knn_det.predict_det if args.predictor == "deterministic" else sk.predict
    for held in HELD:
        pack = packs[held]
        ids = np.asarray(pack.ids, dtype=str)
        training = tuple(name for name in fc.CONTEXTS if name != held)
        with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
            eligible = store["eligible"].astype(bool)
            folds = store["folds"].astype(np.int64)
            ced_unit = store["unit_cross"]
        if not np.array_equal(folds, mk.fold_assignment(ids)):
            raise AssertionError(f"{held}: C-018 folds are not the published masking folds")
        full = sk.atlas(packs, training, set())
        x, present = sk.string_unit(pack.features)
        trains = []
        for fold in range(5):
            target = eligible & (folds == fold)
            train = sk.subset_atlas(full, set(ids[target].tolist()))
            if set(ids[target].tolist()) & set(train["ids"].tolist()):
                raise AssertionError("a masked response survived in the kNN atlas")
            trains.append((target, train))

        ced_cos = [ev.effect_cosine(pack.query_responses, ced_unit, v) for v in (0, 1)]
        graded = {"BASE": p0.grade(pack, pack.base, eligible),
                  "CED|FULL": p0.grade(pack, [ev.fuse(pack.base[v], ced_cos[v]) for v in (0, 1)], eligible),
                  "CED|EVAL": p0.grade(pack, [p0.fuse_on(pack.base[v], ced_cos[v], eligible)
                                              for v in (0, 1)], eligible),
                  "CED|EFFECT": p0.grade(pack, ced_cos, eligible)}
        for mode in MODES:
            for k in KS:
                effect = predict(x, present, full, k, mode)
                for target, train in trains:
                    effect[target] = predict(x[target], present[target], train, k, mode)
                hashes[f"{held}|{mode}|{k}"] = hashlib.sha256(np.ascontiguousarray(effect).tobytes()).hexdigest()
                cosine_of = knn_det.effect_cosine_det if args.predictor == "deterministic" else ev.effect_cosine
                cos = [cosine_of(pack.query_responses, effect, v) for v in (0, 1)]
                graded[f"KNN|{mode}|{k}|FULL"] = p0.grade(
                    pack, [ev.fuse(pack.base[v], cos[v]) for v in (0, 1)], eligible)
                graded[f"KNN|{mode}|{k}|EVAL"] = p0.grade(
                    pack, [p0.fuse_on(pack.base[v], cos[v], eligible) for v in (0, 1)], eligible)
                graded[f"KNN|{mode}|{k}|EFFECT"] = p0.grade(pack, cos, eligible)
            print(f"{held} {mode} done", flush=True)

        for k, version in GATES.items():
            with np.load(Path(args.saved[version]) / f"per_query_{held}.npz", allow_pickle=False) as store:
                saved = store["BASE_PLUS_STRING_KNN|BU@20"]
                saved_ced = store["VCDesign_CED|BU@20"]
                saved_base = store["BASE|BU@20"]
                saved_effect = store["STRING_KNN_EFFECT|BU@20"]
                if not np.array_equal(store["labels"].astype(str), p0.query_labels(pack)):
                    raise AssertionError(f"{held}: saved {version} rows are in another query order")
            gate[f"{held}|k{k}"] = float(np.abs(graded[f"KNN|raw|{k}|FULL"] - saved).max())
            gate[f"{held}|ced_vs_{version}"] = float(np.abs(graded["CED|FULL"] - saved_ced).max())
            gate[f"{held}|base_vs_{version}"] = float(np.abs(graded["BASE"] - saved_base).max())
            gate[f"{held}|effect_k{k}"] = float(np.abs(graded[f"KNN|raw|{k}|EFFECT"] - saved_effect).max())
        rows[held] = graded
        labels[held] = p0.query_labels(pack)
        audit[held] = {"eligible": int(eligible.sum()), "atlas_genes": int(full["ids"].size),
                       "string_present_eligible": int(present[eligible].sum())}
        with (output / f"rows_{held}.npz").open("xb") as stream:
            np.savez(stream, query_gene=labels[held], **graded)

    # The frozen predictor must reproduce the September rows. The deterministic one changes
    # near-tie neighbour sets by design, so only its BASE and CED rows are gated; its kNN rows
    # are compared with September and reported, and its determinism is checked across BLAS
    # builds by comparing ``effect_sha256`` between runs.
    gated = {key: value for key, value in gate.items()
             if args.predictor == "frozen" or "ced_vs" in key or "base_vs" in key}
    passes = all(value <= TOLERANCE for value in gated.values())
    all_labels = np.concatenate([labels[h] for h in HELD])

    def pooled(first, second):
        values = np.concatenate([rows[h][first] - rows[h][second] for h in HELD])
        result = st.cluster_bootstrap_labels(values, all_labels)
        result["by_context_median"] = {h: float(np.median(rows[h][first] - rows[h][second]))
                                       for h in HELD}
        return result

    curve = {}
    for norm in ("FULL", "EVAL"):
        for mode in MODES:
            for k in KS:
                arm = f"KNN|{mode}|{k}|{norm}"
                curve[f"{norm}|{mode}|{k}"] = {"minus_BASE": pooled(arm, "BASE"),
                                               "minus_CED": pooled(arm, f"CED|{norm}")}
    effect_only = {f"{mode}|{k}": pooled(f"KNN|{mode}|{k}|EFFECT", "CED|EFFECT")
                   for mode in MODES for k in KS}
    record = {"schema": "VCDESIGN_REBUTTAL_KNN_CURVE", "metric": "BU@20", "k_grid": KS,
              "predictor": args.predictor, "effect_sha256": hashes, "gated_keys": sorted(gated),
              "selection": "none; every k reported", "gate": gate, "gate_passes": passes,
              "CED_minus_BASE": {norm: pooled(f"CED|{norm}", "BASE") for norm in ("FULL", "EVAL")},
              "curve": curve, "effect_only_KNN_minus_CED": effect_only, "audit": audit,
              "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(),
                          "python": platform.python_version(), "numpy": np.__version__}}
    with (output / "knn_curve.json").open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if not passes:
        raise AssertionError(f"kNN curve does not reproduce the saved runs: {gate}")
    for norm in ("FULL", "EVAL"):
        for k in KS:
            entry = curve[f"{norm}|raw|{k}"]
            print(norm, "raw", k, "vs BASE", round(entry["minus_BASE"]["median"], 4),
                  "vs CED", round(entry["minus_CED"]["median"], 4),
                  [round(v, 4) for v in entry["minus_CED"]["median_ci95"]],
                  {h: round(v, 4) for h, v in entry["minus_CED"]["by_context_median"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--packs", required=True)
    parser.add_argument("--c018", required=True)
    parser.add_argument("--saved-v1", dest="saved_v1", required=True)
    parser.add_argument("--saved-v2", dest="saved_v2", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictor", choices=("frozen", "deterministic"), default="frozen")
    args = parser.parse_args()
    args.saved = {"v1": args.saved_v1, "v2": args.saved_v2}
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
