#!/usr/bin/env python3
"""Strict-protocol rerun of the masked headline.

The published masked number is the C-018 unit-direction arm: pooled median paired BU@20
against the base scorer, +0.049201783576071106. This runner rebuilds it from the cached
four-context packs and then changes one thing at a time.

Fit (weakness 1):
    FROZEN   the published ``four_context_v1.predictors.fit``: row-level folds, basis on
             every row before the folds are cut.
    GROUPED  ``revision_v1.grouped_fit.fit_grouped``: gene-grouped folds, basis refit on
             each fold's training rows. Only the penalty selection differs.
Normalization (weakness 2):
    FULL     the published fusion: per-query z-scores over the whole context pool, then
             the evaluation restricts to the eligible (masked) candidates.
    EVAL     per-query z-scores over the evaluated candidates only, as Eq. 5 is written.

Gate: the FROZEN fits must reproduce the C-018 masked effects and penalties, and the
FROZEN x FULL unit arm must reproduce the published pooled median, before any other
arm is reported. A failed gate stops the stage.

    python -m gene_open_inverse.revision_v1.p0_strict --stage context --held RPE1 \
        --packs PACKS --c018 C018_RUN --output-dir OUT
    python -m gene_open_inverse.revision_v1.p0_strict --stage summarize --output-dir OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..decision_consistent_effect_v1 import arms
from ..decision_consistent_effect_v1 import stats as st
from ..evaluation_contract_v1 import metrics as mt
from ..four_context_v1 import contract as fc
from ..four_context_v1 import evaluate as ev
from ..four_context_v1 import harness as hn
from ..open_vocab_generalization_v1 import contract as ov
from ..open_vocab_generalization_v1 import masking as mk
from . import grouped_fit as gf

HELD = ("RPE1", "HepG2", "Jurkat")
FITS = ("FROZEN", "GROUPED")
NORMS = ("FULL", "EVAL")
TARGETS = ("raw", "unit")
PUBLISHED_UNIT_MEDIAN = 0.049201783576071106      # C-018 MASKED unit BU@20, pooled
EFFECT_TOLERANCE = 1e-8                           # C-018 witness agreed to 4.6e-15
MEDIAN_TOLERANCE = 1e-12
# P0-4: the second masking hash, fixed 2026-11-06 before any run used it.
ALTERNATIVE_NAMESPACE = "VCDESIGN_OPEN_VOCAB_CANDIDATE_MASK_V1:REBUTTAL_2026-11-06"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_new_json(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=float)
        stream.write("\n")


def fit_both_grouped(pool: dict, training: tuple) -> tuple:
    """``arms.fit_both`` with the grouped selection, unit targets built the same way."""
    raw = gf.fit_grouped(pool["features"], pool["responses"], pool["present"], pool["keys"],
                         training)
    unit_pool = arms.unit_target_pool(pool)
    unit = gf.fit_grouped(unit_pool["features"], unit_pool["responses"], unit_pool["present"],
                          unit_pool["keys"], training)
    return raw, unit


FITTERS = {"FROZEN": arms.fit_both, "GROUPED": fit_both_grouped}


def fuse_on(base, cosine, eligible):
    """Eq. 5 over the evaluated candidates only. Columns outside are never graded."""
    base = np.asarray(base, dtype=np.float64)
    cosine = np.asarray(cosine, dtype=np.float64)
    columns = np.flatnonzero(eligible)
    scores = np.zeros_like(base)
    scores[:, columns] = ev.row_z(base[:, columns]) + ev.row_z(cosine[:, columns])
    return scores


def grade(pack, scores, eligible):
    """Per query-view BU@20 on the eligible candidates, both views concatenated."""
    columns = np.flatnonzero(eligible)
    remap = {int(position): index for index, position in enumerate(columns.tolist())}
    inside = np.asarray([remap.get(int(value), -1) for value in pack.self_positions],
                        dtype=np.int64)
    stratum_ids = np.take(np.asarray(pack.ids, dtype=str), columns)
    per_view = []
    for view in (0, 1):
        block = mt.row_metrics(np.asarray(scores[view])[:, columns],
                               np.asarray(pack.utility[view])[:, columns],
                               stratum_ids, inside)
        per_view.append(block["BU@20"])
    return np.concatenate(per_view)


def query_labels(pack):
    """Query gene per query-view row, matching ``grade``'s concatenation."""
    names = np.take(np.asarray(pack.ids, dtype=str), np.asarray(pack.self_positions))
    if (np.asarray(pack.self_positions) < 0).any():
        raise ValueError("a query is not in its own pool; labels would be wrong")
    return np.concatenate([names, names])


def duplication(pool):
    """How many identities own more than one row: the leak the grouped fit removes."""
    names = gf.row_identities(np.asarray(pool["keys"])[np.asarray(pool["present"], dtype=bool)])
    _, counts = np.unique(names, return_counts=True)
    return {"identities": int(counts.size), "rows": int(counts.sum()),
            "identities_with_2plus_rows": int((counts >= 2).sum()),
            "rows_of_multi_row_identities": int(counts[counts >= 2].sum())}


def predictor_entry(model):
    record = arms.predictor_record(model)
    record["cv_held_out_cosine"] = model.cross_validation["held_out_cosine"]
    return record


def run_context(args):
    held = args.held
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    record_path = output / f"context_{held}.json"
    if record_path.exists():
        raise FileExistsError(record_path)
    packs = {name: hn.load_pack(name, args.packs) for name in fc.CONTEXTS}
    training = tuple(name for name in fc.CONTEXTS if name != held)
    pack = packs[held]
    ids = np.asarray(pack.ids, dtype=str)
    full = hn.training_pool(packs, training)
    supervised = np.unique(gf.row_identities(full["keys"]))
    eligible = np.isin(ids, supervised) & np.asarray(pack.present, dtype=bool)
    # P0-4 reruns everything with a second masking hash. The alternative
    # namespace is fixed in ALTERNATIVE_NAMESPACE before any run reads it. With it the
    # folds, and so the FROZEN effects, legitimately differ from C-018; only the
    # eligible set is gated, and the effect gate applies to the published hash alone.
    published = args.namespace == ov.MASK_NAMESPACE
    folds = mk.fold_assignment(ids, namespace=args.namespace)

    reference_path = Path(args.c018) / f"effects_{held}.npz"
    with np.load(reference_path, allow_pickle=False) as reference:
        reference = {key: reference[key] for key in reference.files}
    gate = {"c018_effects_sha256": _sha256(reference_path), "namespace": args.namespace,
            "published_namespace": published,
            "eligible_matches": bool(np.array_equal(reference["eligible"], eligible)),
            "folds_match": bool(np.array_equal(reference["folds"], folds)),
            "fold_agreement_with_published": float((reference["folds"] == folds)[eligible].mean())}
    if not gate["eligible_matches"] or (published and not gate["folds_match"]):
        raise AssertionError(f"{held}: eligible set or folds differ from C-018: {gate}")

    effects, models = {}, {}
    for fit in FITS:
        fitter = FITTERS[fit]
        raw_seen_model, unit_seen_model = fitter(full, training)
        raw_seen = raw_seen_model.effect(pack.features, pack.present)
        unit_seen = unit_seen_model.effect(pack.features, pack.present)
        raw_folds, unit_folds, fold_models, leak = [], [], [], []
        for fold in range(ov.MASK_FOLDS):
            inside = eligible & (folds == fold)
            pool = mk.masked_training_pool(packs, training, np.take(ids, np.flatnonzero(inside)))
            raw_model, unit_model = fitter(pool, training)
            raw_folds.append(raw_model.effect(pack.features, pack.present))
            unit_folds.append(unit_model.effect(pack.features, pack.present))
            fold_models.append({"raw": predictor_entry(raw_model),
                                "unit": predictor_entry(unit_model)})
            leak.append(duplication(pool))
        effects[fit] = {"raw": mk._crossfit(raw_seen, raw_folds, eligible, folds),
                        "unit": mk._crossfit(unit_seen, unit_folds, eligible, folds)}
        models[fit] = {"seen": {"raw": predictor_entry(raw_seen_model),
                                "unit": predictor_entry(unit_seen_model)},
                       "folds": fold_models, "fold_pool_duplication": leak}
        print(f"{held}: {fit} fits done", flush=True)

    frozen = models["FROZEN"]
    gate["raw_effect_max_abs_error"] = float(np.abs(effects["FROZEN"]["raw"]
                                                    - reference["raw_cross"]).max())
    gate["unit_effect_max_abs_error"] = float(np.abs(effects["FROZEN"]["unit"]
                                                     - reference["unit_cross"]).max())
    gate["raw_fold_penalties_match"] = bool(np.array_equal(
        [entry["raw"]["penalty"] for entry in frozen["folds"]], reference["raw_fold_penalties"]))
    gate["unit_fold_penalties_match"] = bool(np.array_equal(
        [entry["unit"]["penalty"] for entry in frozen["folds"]], reference["unit_fold_penalties"]))
    gate["passes"] = bool(gate["raw_effect_max_abs_error"] <= EFFECT_TOLERANCE
                          and gate["unit_effect_max_abs_error"] <= EFFECT_TOLERANCE
                          and gate["raw_fold_penalties_match"]
                          and gate["unit_fold_penalties_match"]) if published else None
    if published and not gate["passes"]:
        _write_new_json(output / f"GATE_FAILED_{held}.json", gate)
        raise AssertionError(f"{held}: FROZEN refit does not reproduce C-018: {gate}")

    rows = {"BASE": grade(pack, pack.base, eligible)}
    for fit in FITS:
        for target in TARGETS:
            cosine = [ev.effect_cosine(pack.query_responses, effects[fit][target], view)
                      for view in (0, 1)]
            full_scores = [ev.fuse(pack.base[view], cosine[view]) for view in (0, 1)]
            eval_scores = [fuse_on(pack.base[view], cosine[view], eligible) for view in (0, 1)]
            rows[f"{fit}|FULL|{target}"] = grade(pack, full_scores, eligible)
            rows[f"{fit}|EVAL|{target}"] = grade(pack, eval_scores, eligible)

    with (output / f"rows_{held}.npz").open("xb") as stream:
        np.savez(stream, query_gene=query_labels(pack), **rows)
    with (output / f"effects_GROUPED_{held}.npz").open("xb") as stream:
        np.savez(stream, eligible=eligible, folds=folds, raw_cross=effects["GROUPED"]["raw"],
                 unit_cross=effects["GROUPED"]["unit"])
    record = {
        "held": held, "training": list(training), "pool": int(ids.size),
        "eligible_candidates": int(eligible.sum()), "queries": int(pack.query_rows.size),
        "gate": gate, "models": models,
        "per_context_median_minus_base": {key: float(np.median(value - rows["BASE"]))
                                          for key, value in rows.items() if key != "BASE"},
        "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(),
                    "python": platform.python_version(), "numpy": np.__version__},
    }
    _write_new_json(record_path, record)
    print(f"{held}: wrote {record_path}", flush=True)


def summarize(args):
    output = Path(args.output_dir)
    target = output / "summary.json"
    if target.exists():
        raise FileExistsError(target)
    loaded = {}
    for held in HELD:
        with np.load(output / f"rows_{held}.npz", allow_pickle=False) as store:
            loaded[held] = {key: store[key] for key in store.files}
    labels = np.concatenate([loaded[held]["query_gene"] for held in HELD])

    def pooled(first, second):
        values = np.concatenate([loaded[h][first] - loaded[h][second] for h in HELD])
        result = st.cluster_bootstrap_labels(values, labels)
        result["by_context_median"] = {h: float(np.median(loaded[h][first] - loaded[h][second]))
                                       for h in HELD}
        return result

    contrasts = {}
    for fit in FITS:
        for norm in NORMS:
            for tgt in TARGETS:
                contrasts[f"{fit}|{norm}|{tgt} - BASE"] = pooled(f"{fit}|{norm}|{tgt}", "BASE")
    for tgt in TARGETS:
        reference = f"FROZEN|FULL|{tgt}"
        for changed in ("GROUPED|FULL", "FROZEN|EVAL", "GROUPED|EVAL"):
            contrasts[f"{changed}|{tgt} - {reference}"] = pooled(f"{changed}|{tgt}", reference)
    # Records written before the namespace option existed (run 20261106T143155Z) carry no
    # namespace field; that code could only use the published hash.
    namespaces = {json.loads((output / f"context_{h}.json").read_text())["gate"]
                  .get("namespace", ov.MASK_NAMESPACE) for h in HELD}
    if len(namespaces) != 1:
        raise AssertionError(f"contexts ran under different masking hashes: {namespaces}")
    namespace = namespaces.pop()
    rebuilt = contrasts["FROZEN|FULL|unit - BASE"]["median"]
    reproduction = {"namespace": namespace, "published": PUBLISHED_UNIT_MEDIAN, "rebuilt": rebuilt,
                    "abs_error": abs(rebuilt - PUBLISHED_UNIT_MEDIAN),
                    "passes": (abs(rebuilt - PUBLISHED_UNIT_MEDIAN) <= MEDIAN_TOLERANCE
                               if namespace == ov.MASK_NAMESPACE else None)}
    penalties = {}
    for held in HELD:
        record = json.loads((output / f"context_{held}.json").read_text())
        penalties[held] = {fit: {"seen": {t: record["models"][fit]["seen"][t]["penalty"]
                                          for t in TARGETS},
                                 "folds": {t: [entry[t]["penalty"]
                                               for entry in record["models"][fit]["folds"]]
                                           for t in TARGETS}}
                           for fit in FITS}
    summary = {"status": "revision_P0_strict_protocol", "metric": "BU@20",
               "regime": "MASKED, eligible candidate pool, three held contexts",
               "reproduction_of_published": reproduction, "penalties": penalties,
               "contrasts": contrasts}
    _write_new_json(target, summary)
    print(json.dumps({"reproduction": reproduction,
                      "headline": {k: [round(v["median"], 5), [round(x, 5) for x in v["median_ci95"]]]
                                   for k, v in contrasts.items()}}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("context", "summarize"), required=True)
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--packs", type=Path)
    parser.add_argument("--c018", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--namespace", default=ov.MASK_NAMESPACE,
                        choices=(ov.MASK_NAMESPACE, ALTERNATIVE_NAMESPACE))
    args = parser.parse_args()
    if args.stage == "context":
        if not (args.held and args.packs and args.c018):
            parser.error("--stage context needs --held, --packs and --c018")
        run_context(args)
    else:
        summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
