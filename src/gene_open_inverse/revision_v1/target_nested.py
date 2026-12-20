#!/usr/bin/env python3
"""Nested leave-one-context-out choice of the CED training target.

Preregistration: ``Paper/notes/TARGET_NORMALIZATION_NESTED_PREREG_2026-11-06.md``.

Stages:
    inner      held context h, inner validation context v: the published masked protocol on v,
               trained without h and v, raw and unit targets, graded BU@20 rows
    gate       the same code with v = HepG2 trained on all other contexts must equal the P0 rows
    summarize  the per-h choice from its two inner contexts, then the outer number from P0 rows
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
from ..four_context_v1 import harness as hn
from ..open_vocab_generalization_v1 import masking as mk
from . import grouped_fit as gf
from . import p0_strict as p0

HELD = ("RPE1", "HepG2", "Jurkat")
ANCHOR = "K562"          # the base scorer's training context: BASE is in-sample there
TARGETS = ("raw", "unit")
FOLDS = 5


def inner_contexts(held: str) -> tuple[str, ...]:
    return tuple(name for name in HELD if name != held)


def _write(path: Path, record: dict) -> None:
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")


def masked_rows(packs: dict, training: tuple[str, ...], inner: str, tag: str) -> tuple[dict, dict]:
    """The published masked protocol with ``inner`` as the held context and ``training`` as the atlas."""
    pack = packs[inner]
    ids = np.asarray(pack.ids, dtype=str)
    full = hn.training_pool(packs, training)
    eligible = np.isin(ids, np.unique(gf.row_identities(full["keys"]))) & np.asarray(pack.present, dtype=bool)
    folds = mk.fold_assignment(ids)

    raw_seen_model, unit_seen_model = p0.FITTERS["FROZEN"](full, training)
    seen = {"raw": raw_seen_model.effect(pack.features, pack.present),
            "unit": unit_seen_model.effect(pack.features, pack.present)}
    by_fold = {t: [] for t in TARGETS}
    penalties = []
    for fold in range(FOLDS):
        inside = eligible & (folds == fold)
        pool = mk.masked_training_pool(packs, training, np.take(ids, np.flatnonzero(inside)))
        raw_model, unit_model = p0.FITTERS["FROZEN"](pool, training)
        by_fold["raw"].append(raw_model.effect(pack.features, pack.present))
        by_fold["unit"].append(unit_model.effect(pack.features, pack.present))
        penalties.append({"raw": raw_model.penalty, "unit": unit_model.penalty})
        print(f"{tag} fold {fold} done", flush=True)
    rows = {"BASE": p0.grade(pack, pack.base, eligible)}
    for name in TARGETS:
        effect = mk._crossfit(seen[name], by_fold[name], eligible, folds)
        cosine = [ev.effect_cosine(pack.query_responses, effect, view) for view in (0, 1)]
        rows[f"FULL|{name}"] = p0.grade(pack, [ev.fuse(pack.base[v], cosine[v]) for v in (0, 1)], eligible)
        rows[f"EVAL|{name}"] = p0.grade(pack, [p0.fuse_on(pack.base[v], cosine[v], eligible) for v in (0, 1)],
                                        eligible)
    record = {"inner": inner, "training": list(training), "packs_loaded": sorted(packs),
              "eligible": int(eligible.sum()), "pool": int(ids.size), "fold_penalties": penalties,
              "seen_penalties": {"raw": raw_seen_model.penalty, "unit": unit_seen_model.penalty},
              "medians_minus_base": {k: float(np.median(v - rows["BASE"])) for k, v in rows.items() if k != "BASE"},
              "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                          "numpy": np.__version__}}
    return rows, record


def run_inner(args):
    held, inner = args.held, args.inner
    if inner not in inner_contexts(held):
        raise ValueError(f"{inner} is not an inner validation context of {held}")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"rows_{held}_{inner}.npz"
    if target.exists():
        raise FileExistsError(target)
    # The held context's pack is never loaded, so nothing below can read it.
    packs = {name: hn.load_pack(name, args.packs) for name in fc.CONTEXTS if name != held}
    training = tuple(name for name in fc.CONTEXTS if name not in (held, inner))
    rows, record = masked_rows(packs, training, inner, f"{held}/{inner}")
    with target.open("xb") as stream:
        np.savez(stream, query_gene=p0.query_labels(packs[inner]), **rows)
    record["held"] = held
    _write(output / f"inner_{held}_{inner}.json", record)


def run_gate(args):
    """Equal to P0 when the inner context is a held context with the published atlas."""
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"gate_{args.inner}.json"
    if target.exists():
        raise FileExistsError(target)
    packs = {name: hn.load_pack(name, args.packs) for name in fc.CONTEXTS}
    training = tuple(name for name in fc.CONTEXTS if name != args.inner)
    rows, _ = masked_rows(packs, training, args.inner, f"gate/{args.inner}")
    with np.load(Path(args.p0_rows) / f"rows_{args.inner}.npz", allow_pickle=False) as store:
        errors = {"BASE": float(np.abs(rows["BASE"] - store["BASE"]).max())}
        for key in rows:
            if key != "BASE":
                norm, name = key.split("|")
                errors[key] = float(np.abs(rows[key] - store[f"FROZEN|{norm}|{name}"]).max())
    record = {"inner": args.inner, "training": list(training), "max_abs_error_vs_p0": errors,
              "passes": bool(max(errors.values()) <= 1e-12)}
    _write(target, record)
    print(json.dumps(record, indent=1))
    if not record["passes"]:
        raise AssertionError("inner protocol does not reproduce P0")


def run_summarize(args):
    output = Path(args.output_dir)
    target = output / "summary.json"
    if target.exists():
        raise FileExistsError(target)
    choice, selection = {}, {}
    for held in HELD:
        parts = [np.load(output / f"rows_{held}_{v}.npz", allow_pickle=False) for v in inner_contexts(held)]
        unit = np.concatenate([p["FULL|unit"] for p in parts])
        raw = np.concatenate([p["FULL|raw"] for p in parts])
        labels = np.concatenate([p["query_gene"].astype(str) for p in parts])
        statistic = float(np.median(unit - raw))
        choice[held] = "unit" if statistic > 0 else "raw"
        boot = st.cluster_bootstrap_labels(unit - raw, labels)
        selection[held] = {"inner_contexts": list(inner_contexts(held)), "unit_minus_raw_median": statistic,
                           "unit_minus_raw_ci95": boot["median_ci95"],
                           "per_inner": {v: float(np.median(p["FULL|unit"] - p["FULL|raw"]))
                                         for v, p in zip(inner_contexts(held), parts)},
                           "chosen": choice[held]}
    outer = [np.load(Path(args.p0_rows) / f"rows_{h}.npz", allow_pickle=False) for h in HELD]
    labels = np.concatenate([o["query_gene"].astype(str) for o in outer])
    base = np.concatenate([o["BASE"] for o in outer])

    def stat(values):
        r = st.cluster_bootstrap_labels(values, labels)
        return {"median": r["median"], "median_ci95": r["median_ci95"], "mean": r["mean"]}

    result = {}
    for norm in ("FULL", "EVAL"):
        nested = np.concatenate([o[f"FROZEN|{norm}|{choice[h]}"] for h, o in zip(HELD, outer)])
        published = np.concatenate([o[f"FROZEN|{norm}|unit"] for o in outer])
        result[norm] = {"nested - BASE": stat(nested - base), "published unit - BASE": stat(published - base),
                        "nested - published unit": stat(nested - published),
                        "per_context_nested_minus_base": {h: float(np.median(o[f"FROZEN|{norm}|{choice[h]}"] - o["BASE"]))
                                                          for h, o in zip(HELD, outer)}}
    summary = {"selection": selection, "choice": choice, "outer": result,
               "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version()}}
    _write(target, summary)
    print(json.dumps({"choice": choice, "selection": {h: round(s["unit_minus_raw_median"], 4) for h, s in selection.items()},
                      "outer_FULL": {k: (round(v["median"], 4), [round(x, 4) for x in v["median_ci95"]])
                                     for k, v in result["FULL"].items() if "median" in v}}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("inner", "gate", "summarize"), required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--packs")
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--inner", choices=HELD)
    parser.add_argument("--p0-rows", dest="p0_rows")
    args = parser.parse_args()
    {"inner": run_inner, "gate": run_gate, "summarize": run_summarize}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
