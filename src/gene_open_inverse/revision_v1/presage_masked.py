#!/usr/bin/env python3
"""PRESAGE under response-unseen masking, 4090 side: export, grade, summarize.

Preregistration: ``Paper/notes/PRESAGE_MASKED_PREREG_2026-11-14.md`` (preregistered before the run).

The training runs on NSCC (``presage_nscc.py``). This module holds the three stages that need the
frozen packs and the gated comparison rows, which live on the 4090:

    table-ids  the candidate identities every bundle and the knowledge table share (ids only)
    export     one held context: the training rows and candidate lists of the seed-free models
               (gates G1 and G3)
    grade      one held context, one arm, one seed: assemble the NSCC predictions, grade them
               (gates G2 and G4)
    summarize  the preregistered contrasts, per context and per seed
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
from . import forward_baseline as fb
from . import grouped_fit as gf
from . import p0_strict as p0

HELD = fb.HELD
SEEDS = fb.SEEDS
ARMS = ("STATIC", "EXP")
MODELS = ("seen", "fold0", "fold1", "fold2", "fold3", "fold4")
KINDS = ("EFFECT", "FULL", "EVAL")
# Published comparison rows (P1-3 summarize reads the same files under the same names).
PUBLISHED = {"CED": "CED|FULL", "CED_EVAL": "CED|EVAL", "CED_EFFECT": "CED|EFFECT",
             "KNN": "KNN|raw|20|FULL"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def write_new_json(path: Path, value: dict) -> None:
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=float)
        stream.write("\n")


def runtime() -> dict:
    return {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "numpy": np.__version__}


# ----------------------------------------------------------------------------------------------
# G3: the held context enters export only through its identity axis and its modality flag.
# ----------------------------------------------------------------------------------------------
def load_held_axis(packs_dir: Path, held: str) -> tuple[np.ndarray, np.ndarray]:
    """``ids`` and ``present`` of the held pack. No response array of that pack is read."""
    with np.load(Path(packs_dir) / f"{held}.npz", allow_pickle=False) as store:
        return store["ids"].astype(str), store["present"].astype(bool)


def candidate_union(packs_dir: Path) -> np.ndarray:
    """Sorted union of the identities of all four packs. Identities only."""
    union = set()
    for name in fc.CONTEXTS:
        ids, _ = load_held_axis(packs_dir, name)
        union.update(ids.tolist())
    return np.asarray(sorted(union), dtype=str)


def eligibility(held_ids: np.ndarray, held_present: np.ndarray, training_pool: dict) -> np.ndarray:
    """C-018's rule: supervised somewhere in the training contexts and carrying a legal modality."""
    supervised = np.unique(gf.row_identities(training_pool["keys"]))
    return np.isin(held_ids, supervised) & np.asarray(held_present, dtype=bool)


def model_candidates(ids: np.ndarray, eligible: np.ndarray, folds: np.ndarray) -> dict:
    """Which candidate columns each of the six models scores: the seen model scores every column
    outside the eligible set, fold ``f`` scores the eligible columns of masking fold ``f``."""
    out = {"seen": np.flatnonzero(~eligible)}
    for fold in range(5):
        out[f"fold{fold}"] = np.flatnonzero(eligible & (folds == fold))
    return out


def export_bundle(training_packs: dict, held: str, held_ids: np.ndarray, held_present: np.ndarray,
                  c018_dir: Path, p13_dir: Path | None = None) -> dict:
    """One held context's NSCC bundle contents. ``training_packs`` holds the three training contexts
    only, and the held context arrives as its identity axis and modality flag, nothing else (G3)."""
    training = tuple(name for name in fc.CONTEXTS if name != held)
    if set(training_packs) != set(training):
        raise AssertionError(f"export for {held} must receive exactly {training}, got {sorted(training_packs)}")
    ids = np.asarray(held_ids, dtype=str)
    full = hn.training_pool(training_packs, training)
    eligible = eligibility(ids, held_present, full)
    reference_path = Path(c018_dir) / f"effects_{held}.npz"
    with np.load(reference_path, allow_pickle=False) as reference:
        published_eligible = reference["eligible"].astype(bool)
        folds = reference["folds"].astype(np.int64)
    if not np.array_equal(published_eligible, eligible):
        raise AssertionError(f"{held}: eligible set differs from C-018")
    if not np.array_equal(folds, mk.fold_assignment(ids)):
        raise AssertionError(f"{held}: published folds differ from C-018")
    candidates = model_candidates(ids, eligible, folds)
    removed = {f"fold{f}": ids[eligible & (folds == f)] for f in range(5)}

    seen_pool = fb.training_rows(training_packs, training, [])
    rows = fb.usable_rows(seen_pool)
    keys = np.asarray(seen_pool["keys"][rows], dtype=str)
    responses = np.asarray(seen_pool["responses"][rows], dtype=np.float64)
    identities = gf.row_identities(keys)
    validation = fb.validation_mask(keys)
    member = np.ones((len(MODELS), keys.size), dtype=bool)
    counts = {"seen": {"rows": int(keys.size), "validation_rows": int(validation.sum()),
                       "validation_genes": int(np.unique(identities[validation]).size)}}

    # G1: every fold model's rows, as P1-3 builds them, are exactly the seen rows minus the fold's identities.
    for index, name in enumerate(MODELS[1:], start=1):
        member[index] = ~np.isin(identities, removed[name])
        fold_pool = fb.training_rows(training_packs, training, removed[name])
        fold_rows = fb.usable_rows(fold_pool)
        fold_keys = np.asarray(fold_pool["keys"][fold_rows], dtype=str)
        if not np.array_equal(fold_keys, keys[member[index]]):
            raise AssertionError(f"G1 {held} {name}: training keys differ from the P1-3 rows")
        if not np.array_equal(np.asarray(fold_pool["responses"][fold_rows], dtype=np.float64),
                              responses[member[index]]):
            raise AssertionError(f"G1 {held} {name}: training responses differ from the P1-3 rows")
        if not np.array_equal(fb.validation_mask(fold_keys), validation[member[index]]):
            raise AssertionError(f"G1 {held} {name}: validation split differs from the P1-3 split")
        counts[name] = {"rows": int(fold_keys.size), "validation_rows": int(validation[member[index]].sum()),
                        "validation_genes": int(np.unique(identities[member[index]][validation[member[index]]]).size)}
        del fold_pool
    witness = None
    if p13_dir is not None:
        witness = {}
        for seed in SEEDS:
            record = json.loads((Path(p13_dir) / f"run_{held}_PUBLISHED_{seed}.json").read_text())["training"]
            for name, mine in counts.items():
                theirs = record["seen" if name == "seen" else f"fold_{name[-1]}"]
                same = all(int(theirs[key]) == mine[key] for key in ("rows", "validation_rows", "validation_genes"))
                witness[f"{seed}|{name}"] = same
                if not same:
                    raise AssertionError(f"G1 {held} {name}: counts {mine} differ from the P1-3 record {theirs}")

    return {"keys": keys, "identities": identities, "responses": responses, "validation": validation,
            "member": member, "candidates": candidates, "eligible": eligible, "folds": folds,
            "counts": counts, "p13_witness": witness, "c018_effects_sha256": sha256_file(reference_path),
            "training": training}


def run_table_ids(args) -> None:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "table_ids.npy"
    if target.exists():
        raise FileExistsError(target)
    union = candidate_union(Path(args.packs))
    np.save(target, union)
    write_new_json(output / "table_ids.json", {"identities": int(union.size), "sha256": sha256_file(target),
                                               "contexts": list(fc.CONTEXTS), "runtime": runtime()})
    print(f"table ids: {union.size} identities -> {target}", flush=True)


def run_export(args) -> None:
    held = args.held
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"bundle_{held}.npz"
    if target.exists():
        raise FileExistsError(target)
    training = tuple(name for name in fc.CONTEXTS if name != held)
    training_packs = {name: hn.load_pack(name, args.packs) for name in training}
    held_ids, held_present = load_held_axis(Path(args.packs), held)
    result = export_bundle(training_packs, held, held_ids, held_present, Path(args.c018),
                           Path(args.p13_dir) if args.p13_dir else None)
    genes = np.load(Path(args.genes), allow_pickle=False).astype(str)
    table_ids = np.load(Path(args.table_ids), allow_pickle=False).astype(str)
    if not set(held_ids.tolist()) <= set(table_ids.tolist()):
        raise AssertionError("the shared candidate table does not cover this context")
    arrays = {"readout_genes": genes, "table_ids": table_ids, "row_keys": result["keys"],
              "row_identities": result["identities"], "responses": result["responses"].astype(np.float32),
              "validation": result["validation"], "member": result["member"],
              "model_names": np.asarray(MODELS, dtype=str)}
    for name, columns in result["candidates"].items():
        arrays[f"pred_ids_{name}"] = held_ids[columns]
    with target.open("xb") as stream:
        np.savez(stream, **arrays)
    manifest = {"held": held, "training_contexts": list(result["training"]), "bundle_sha256": sha256_file(target),
                "table_ids_sha256": sha256_file(Path(args.table_ids)), "counts": result["counts"],
                "p13_witness": result["p13_witness"], "c018_effects_sha256": result["c018_effects_sha256"],
                "eligible_sha256": sha256_array(result["eligible"]), "folds_sha256": sha256_array(result["folds"]),
                "candidates": {k: int(v.size) for k, v in result["candidates"].items()},
                "arrays": {k: list(np.shape(v)) for k, v in arrays.items()},
                "gates": {"G1": "passed", "G3": "bundle holds training-context rows and identities only"},
                "runtime": runtime()}
    write_new_json(output / f"manifest_{held}.json", manifest)
    print(f"{held}: bundle {target} rows {result['counts']['seen']['rows']} "
          f"candidates {manifest['candidates']}", flush=True)


# ----------------------------------------------------------------------------------------------
# Grading
# ----------------------------------------------------------------------------------------------
def assemble_effect(ids: np.ndarray, predictions: dict, eligible: np.ndarray, folds: np.ndarray,
                    genes: int) -> tuple[np.ndarray, np.ndarray]:
    """One predicted response per pool column, each from exactly one model (gate G4).

    ``predictions[model]`` holds ``pred_ids``, ``pred`` and ``all_masked``. A candidate whose every
    knowledge source is absent has no prediction and gets a zero row, so it scores 0.
    """
    ids = np.asarray(ids, dtype=str)
    effect = np.zeros((ids.size, genes), dtype=np.float64)
    count = np.zeros(ids.size, dtype=np.int64)
    masked = np.zeros(ids.size, dtype=bool)
    for name, columns in model_candidates(ids, eligible, folds).items():
        record = predictions[name]
        if not np.array_equal(np.asarray(record["pred_ids"], dtype=str), ids[columns]):
            raise AssertionError(f"G4 {name}: predicted candidates differ from the model's candidate list")
        block = np.asarray(record["pred"], dtype=np.float64)
        if block.shape != (columns.size, genes) or not np.isfinite(block).all():
            raise AssertionError(f"G4 {name}: prediction block is not finite with shape {(columns.size, genes)}")
        flag = np.asarray(record["all_masked"], dtype=bool)
        block[flag] = 0.0
        effect[columns] = block
        masked[columns] = flag
        count[columns] += 1
    if not (count == 1).all():
        raise AssertionError(f"G4: {int((count != 1).sum())} columns were scored by {sorted(set(count.tolist()))} models")
    return effect, masked


def prediction_specificity(effect: np.ndarray, columns: np.ndarray) -> float:
    """Mean cosine of each unit prediction to the mean unit prediction. Near 1 means one generic answer."""
    block = np.asarray(effect, dtype=np.float64)[columns]
    block = block[np.linalg.norm(block, axis=1) > 0]
    unit = block / np.linalg.norm(block, axis=1, keepdims=True)
    centre = unit.mean(axis=0)
    centre = centre / max(np.linalg.norm(centre), 1e-30)
    return float(np.mean(unit @ centre))


FORMAL_MAX_EPOCHS = 1000     # the released cap; a smaller cap marks a timing run, which is never graded


def check_provenance(trainings: dict, manifest: dict) -> dict:
    """Refuse predictions that did not come from this bundle under the formal protocol.

    Every model of one (context, arm, seed) must have trained at the released epoch cap (a timing run
    uses a smaller one), on the bundle this manifest describes, with one static table, one copy of
    ``presage.py`` and a verified release configuration.
    """
    for name, record in trainings.items():
        if record["max_epochs"] != FORMAL_MAX_EPOCHS:
            raise AssertionError(f"{name}: trained with an epoch cap of {record['max_epochs']}; "
                                 f"a capped run is a timing run and is never graded")
        if record["bundle_sha256"] != manifest["bundle_sha256"]:
            raise AssertionError(f"{name}: trained on a bundle other than the one this manifest describes")
        if not record.get("released_config", {}).get("sha256"):
            raise AssertionError(f"{name}: no verified release configuration in the training record")
    shared = {key: {t[key] if key != "presage" else t["presage"]["presage_py_sha256"] for t in trainings.values()}
              for key in ("static_sha256", "presage", "gat_forward", "code_sha256")}
    shared["config"] = {json.dumps(t["released_config"]["sha256"], sort_keys=True) for t in trainings.values()}
    if any(len(values) != 1 for values in shared.values()):
        raise AssertionError(f"the six models differ in static table, model file or release configuration: {shared}")
    return {"static_sha256": next(iter(shared["static_sha256"])), "presage_py_sha256": next(iter(shared["presage"])),
            "gat_forward": next(iter(shared["gat_forward"])), "code_sha256": next(iter(shared["code_sha256"])),
            "release_config_sha256": json.loads(next(iter(shared["config"])))}


def load_predictions(directory: Path, held: str, arm: str, seed: int) -> tuple[dict, dict]:
    predictions, trainings = {}, {}
    for index, name in enumerate(MODELS):
        stem = f"{held}_{arm}_{seed}_m{index}"
        with np.load(Path(directory) / f"pred_{stem}.npz", allow_pickle=False) as store:
            predictions[name] = {key: store[key] for key in store.files}
        trainings[name] = json.loads((Path(directory) / f"train_{stem}.json").read_text())
    return predictions, trainings


def run_grade(args) -> None:
    held, arm, seed = args.held, args.arm, int(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows_path = output / f"rows_{held}_{arm}_{seed}.npz"
    if rows_path.exists():
        raise FileExistsError(rows_path)
    pack = hn.load_pack(held, args.packs)
    ids = np.asarray(pack.ids, dtype=str)
    manifest = json.loads((Path(args.bundle_dir) / f"manifest_{held}.json").read_text())
    with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as reference:
        eligible, folds = reference["eligible"].astype(bool), reference["folds"].astype(np.int64)
    if sha256_array(eligible) != manifest["eligible_sha256"] or sha256_array(folds) != manifest["folds_sha256"]:
        raise AssertionError(f"{held}: the bundle was cut for another eligible set or fold assignment")
    predictions, trainings = load_predictions(args.predictions_dir, held, arm, seed)
    provenance = check_provenance(trainings, manifest)
    genes = int(pack.responses.shape[-1])
    effect, masked = assemble_effect(ids, predictions, eligible, folds, genes)
    # G2: the base rows are the published ones, exactly.
    base = p0.grade(pack, pack.base, eligible)
    published = np.load(Path(args.published_rows) / f"rows_{held}.npz", allow_pickle=False)
    if not np.array_equal(base, published["BASE"]):
        raise AssertionError(f"G2 {held}: BASE rows differ from the published rows")
    if not np.array_equal(p0.query_labels(pack), published["query_gene"].astype(str)):
        raise AssertionError(f"G2 {held}: query order differs from the published rows")
    cosine = [ev.effect_cosine(pack.query_responses, effect, view) for view in (0, 1)]
    rows = {"BASE": base,
            f"{arm}|EFFECT": p0.grade(pack, cosine, eligible),
            f"{arm}|FULL": p0.grade(pack, [ev.fuse(pack.base[v], cosine[v]) for v in (0, 1)], eligible),
            f"{arm}|EVAL": p0.grade(pack, [p0.fuse_on(pack.base[v], cosine[v], eligible) for v in (0, 1)], eligible)}
    with rows_path.open("xb") as stream:
        np.savez(stream, query_gene=p0.query_labels(pack), **rows)
    inside = np.flatnonzero(eligible)
    record = {"held": held, "arm": arm, "seed": seed,
              "medians": {key: float(np.median(value)) for key, value in rows.items()},
              "gates": {"G2": "BASE rows and query order equal the published rows",
                        "G4": "every column scored by exactly one model"},
              "eligible_candidates": int(inside.size), "eligible_all_sources_masked": int(masked[inside].sum()),
              "outside_all_sources_masked": int(masked[~eligible].sum()),
              "prediction_specificity_eligible": prediction_specificity(effect, inside),
              "training": {name: {key: value for key, value in t.items() if key != "validation_curve"}
                           for name, t in trainings.items()},
              "validation_best_mse": {name: t["best_validation_mse"] for name, t in trainings.items()},
              "validation_best_cosine": {name: t["best_validation_cosine"] for name, t in trainings.items()},
              "predictions_sha256": {name: sha256_array(np.asarray(p["pred"])) for name, p in predictions.items()},
              "provenance": provenance,
              "runtime": runtime()}
    write_new_json(output / f"grade_{held}_{arm}_{seed}.json", record)
    print(held, arm, seed, {k: round(v, 4) for k, v in record["medians"].items()}, flush=True)


# ----------------------------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------------------------
def pooled_statistic(values: np.ndarray, labels: np.ndarray) -> dict:
    result = st.cluster_bootstrap_labels(values, labels)
    return {"median": result["median"], "median_ci95": result["median_ci95"], "mean": result["mean"]}


def contrast_table(rows: dict, labels: np.ndarray, arm: str, tag: str) -> dict:
    """The preregistered contrasts for one arm and one seed tag (a seed or ``mean``)."""
    full, effect, evaluated = (rows[f"{arm}|{kind}|{tag}"] for kind in ("FULL", "EFFECT", "EVAL"))
    contrasts = {f"BASE+{arm} - VCDesign-CED": full - rows["CED"],
                 f"{arm} alone - CED alone": effect - rows["CED_EFFECT"],
                 f"BASE+{arm} - BASE": full - rows["BASE"],
                 f"BASE+{arm} - BASE+KNN20": full - rows["KNN"],
                 f"BASE+{arm} - VCDesign-CED (EVAL normalization)": evaluated - rows["CED_EVAL"]}
    return {name: pooled_statistic(value, labels) for name, value in contrasts.items()}


def run_summarize(args) -> None:
    output = Path(args.output_dir)
    target = output / "summary.json"
    if target.exists():
        raise FileExistsError(target)
    arms = tuple(args.arms)
    reference = [np.load(Path(args.published_rows) / f"rows_{h}.npz", allow_pickle=False) for h in HELD]
    labels = np.concatenate([r["query_gene"].astype(str) for r in reference])
    spans, start = {}, 0
    for held, ref in zip(HELD, reference):
        spans[held] = slice(start, start + ref["query_gene"].size)
        start += ref["query_gene"].size
    rows = {"BASE": np.concatenate([r["BASE"] for r in reference])}
    for name, key in PUBLISHED.items():
        rows[name] = np.concatenate([r[key] for r in reference])
    diagnostics = {}
    for arm in arms:
        for seed in SEEDS:
            mine = [np.load(output / f"rows_{h}_{arm}_{seed}.npz", allow_pickle=False) for h in HELD]
            if not np.array_equal(np.concatenate([m["query_gene"].astype(str) for m in mine]), labels):
                raise AssertionError(f"{arm} {seed}: rows are in another query order")
            if not np.array_equal(np.concatenate([m["BASE"] for m in mine]), rows["BASE"]):
                raise AssertionError(f"{arm} {seed}: BASE differs from the published rows")
            for kind in KINDS:
                rows[f"{arm}|{kind}|{seed}"] = np.concatenate([m[f"{arm}|{kind}"] for m in mine])
            for held in HELD:
                diagnostics[f"{arm}|{held}|{seed}"] = json.loads(
                    (output / f"grade_{held}_{arm}_{seed}.json").read_text())
        for kind in KINDS:
            rows[f"{arm}|{kind}|mean"] = np.mean([rows[f"{arm}|{kind}|{s}"] for s in SEEDS], axis=0)
    summary = {"contrasts": {}, "per_context": {}, "levels": {k: float(np.median(v)) for k, v in rows.items()},
               "diagnostics": {}, "arms": list(arms), "seeds": list(SEEDS)}
    for arm in arms:
        for tag in [str(s) for s in SEEDS] + ["mean"]:
            summary["contrasts"][f"{arm}|{tag}"] = contrast_table(rows, labels, arm, tag)
        for held in HELD:
            piece = {key: value[spans[held]] for key, value in rows.items()}
            summary["per_context"][f"{arm}|{held}"] = contrast_table(piece, labels[spans[held]], arm, "mean")
        for key, record in diagnostics.items():
            if key.startswith(f"{arm}|"):
                summary["diagnostics"][key] = {
                    "validation_best_cosine": record["validation_best_cosine"],
                    "validation_best_mse": record["validation_best_mse"],
                    "prediction_specificity_eligible": record["prediction_specificity_eligible"],
                    "eligible_all_sources_masked": record["eligible_all_sources_masked"],
                    "eligible_candidates": record["eligible_candidates"]}
    summary["runtime"] = runtime()
    write_new_json(target, summary)
    for key, block in summary["contrasts"].items():
        print(key, {k: (round(v["median"], 4), [round(x, 4) for x in v["median_ci95"]]) for k, v in block.items()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("table-ids", "export", "grade", "summarize"), required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--packs")
    parser.add_argument("--c018")
    parser.add_argument("--genes", help="G_4.npy, the readout gene axis")
    parser.add_argument("--table-ids", dest="table_ids")
    parser.add_argument("--p13-dir", dest="p13_dir", help="P1-3 run directory, witness for the row counts (G1)")
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["STATIC"])
    parser.add_argument("--seed")
    parser.add_argument("--bundle-dir", dest="bundle_dir")
    parser.add_argument("--predictions-dir", dest="predictions_dir")
    parser.add_argument("--published-rows", dest="published_rows")
    args = parser.parse_args()
    {"table-ids": run_table_ids, "export": run_export, "grade": run_grade,
     "summarize": run_summarize}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
