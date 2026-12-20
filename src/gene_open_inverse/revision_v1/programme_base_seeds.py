#!/usr/bin/env python3
"""Two extra base-scorer seeds on the programme targets (P1-6 Hallmark, P1-6D disease).

Closes the stated limit "one base-scorer seed for programme targets". The P0-3 base seeds
20261106 and 20261107 (frozen recipe, frozen G_select epochs) score the same targets as the
published base seed 20260916. CED and kNN effects do not depend on the base scorer and are
rebuilt exactly as P1-6 built them (det4 kNN, hash-gated; C-018 unit effects).

Preregistration: ``Paper/notes/PROGRAMME_BASE_SEEDS_PREREG_2026-11-14.md``.

Everything of P1-6 and P1-6D is reused unchanged: ``programme_targets.base_scores``,
``knn_effects``, ``own_removed_cosine``, ``grade_views`` and ``disease_targets.statistic``.
Only the base checkpoint changes.

Stages, in order:
    base       base scores of every target for every seed, scale 1.0 only; gate G1 per seed.
    run        per held context: gates (P1-6 and P1-6D published-seed rows reproduced exactly)
               first, then the other seeds' rows.
    summarize  gate (published-seed contrasts and levels equal the saved summaries), then the
               per-seed contrasts with each record's own clusters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import disease_targets as dt
from . import knn_det
from . import programme_targets as pt

HELD = pt.HELD
PUBLISHED = "20260916"
SEEDS = (PUBLISHED, "20261106", "20261107")
SELECT_FILES = {"20260916": "select_published.json", "20261106": "select_20261106.json",
                "20261107": "select_20261107.json"}
FUSED_KS = (5, 20, 200)
SET_NAMES = ("hallmark", "disease")
SCALE = 1.0                      # P1-6's primary base scale
BASE_TOLERANCE = pt.BASE_TOLERANCE
UTILITY_TOLERANCE = pt.UTILITY_TOLERANCE

# Arms that the saved P1-6 and P1-6D rows carry, under their saved names, for the gate.
PUBLISHED_ARMS = {"BASE": f"BASE|s{SCALE}", "CED|FULL": f"CED|FULL|s{SCALE}", "CED|EFFECT": "CED|EFFECT",
                  **{f"KNN|{k}|FULL": f"KNN|{k}|FULL|s{SCALE}" for k in FUSED_KS},
                  **{f"KNN|{k}|EFFECT": f"KNN|{k}|EFFECT" for k in FUSED_KS}}
SEED_ARMS = ("BASE", "CED|FULL") + tuple(f"KNN|{k}|FULL" for k in FUSED_KS)
SEED_FREE_ARMS = ("CED|EFFECT",) + tuple(f"KNN|{k}|EFFECT" for k in FUSED_KS)


# ----------------------------------------------------------------------------- pure functions

def resolve_checkpoint(select_json: Path) -> dict:
    """The checkpoint the frozen G_select rule chose, with its recorded hash checked."""
    selected = json.loads(Path(select_json).read_text())["selected"]["CLEAN_BASE"]
    path = Path(selected["checkpoint"])
    observed = pt._sha256(path)
    if observed != selected["sha256"]:
        raise AssertionError(f"{path} has sha256 {observed}, the selection recorded {selected['sha256']}")
    return {"checkpoint": str(path), "epoch": int(selected["epoch"]), "sha256": observed,
            "G_select_MBRU_median": float(selected["G_select_MBRU_median"])}


def arm_rows(base: list, ced_cosine: list, knn_cosine: dict, grade) -> dict:
    """BU@20 rows of the seed-dependent arms for one base scorer."""
    from ..four_context_v1 import evaluate as ev

    rows = {"BASE": grade(base), "CED|FULL": grade([ev.fuse(base[v], ced_cosine[v]) for v in (0, 1)])}
    for k in FUSED_KS:
        rows[f"KNN|{k}|FULL"] = grade([ev.fuse(base[v], knn_cosine[k][v]) for v in (0, 1)])
    return rows


def rows_match(saved: dict, rebuilt: dict, names: dict) -> dict:
    """Exact equality of rebuilt rows with saved rows. ``names`` maps rebuilt name to saved name."""
    out = {}
    for new, old in names.items():
        a, b = np.asarray(saved[old], dtype=np.float64), np.asarray(rebuilt[new], dtype=np.float64)
        out[new] = {"equal": bool(a.shape == b.shape and np.array_equal(a, b)),
                    "max_abs_error": float(np.abs(a - b).max()) if a.shape == b.shape and a.size else float("inf")}
    return out


def seed_contrasts(rows: dict, seed: str) -> dict:
    """The contrasts of one seed. ``rows`` holds seed-keyed arms and the seed-free effect arms."""
    def r(arm):
        return rows[f"{arm}|{seed}"] if arm in SEED_ARMS else rows[arm]

    contrasts = {
        "PRIMARY: BASE+CED - BASE": r("CED|FULL") - r("BASE"),
        "SECONDARY: BASE+kNN20 - BASE+CED": r("KNN|20|FULL") - r("CED|FULL"),
        "SECONDARY: CED alone - BASE+CED": r("CED|EFFECT") - r("CED|FULL"),
        "descriptive: BASE+kNN5 - BASE+CED": r("KNN|5|FULL") - r("CED|FULL"),
        "descriptive: BASE+kNN200 - BASE+CED": r("KNN|200|FULL") - r("CED|FULL"),
        "descriptive: BASE+kNN20 - BASE": r("KNN|20|FULL") - r("BASE"),
        "descriptive: CED alone - BASE": r("CED|EFFECT") - r("BASE"),
    }
    return contrasts


def seed_levels(rows: dict, seed: str) -> dict:
    levels = {arm: rows[f"{arm}|{seed}"] for arm in SEED_ARMS}
    levels.update({arm: rows[arm] for arm in SEED_FREE_ARMS})
    return levels


def summarize_seed(pooled: dict, clusters: np.ndarray, seed: str) -> tuple[dict, dict]:
    context, signs = pooled["context"], pooled["signs"]
    contrasts = seed_contrasts(pooled["rows"], seed)
    results = {name: dt.statistic(v, clusters, context, signs) for name, v in contrasts.items()}
    levels = {arm: dt.statistic(v, clusters, context, signs) for arm, v in seed_levels(pooled["rows"], seed).items()}
    return results, levels


# Published-seed contrasts of this module and the saved-summary entries they must equal exactly.
SAVED_CONTRASTS = {
    "PRIMARY: BASE+CED - BASE": "PRIMARY: BASE+CED (FULL) - BASE",
    "SECONDARY: BASE+kNN20 - BASE+CED": "KEY SECONDARY: BASE+KNN20 (FULL) - BASE+CED (FULL)",
    "descriptive: BASE+kNN5 - BASE+CED": "curve: BASE+KNN5 (FULL) - BASE+CED (FULL)",
    "descriptive: BASE+kNN200 - BASE+CED": "curve: BASE+KNN200 (FULL) - BASE+CED (FULL)",
    "descriptive: BASE+kNN20 - BASE": "BASE+KNN20 (FULL) - BASE",
    "descriptive: CED alone - BASE": "CED alone - BASE",
}
SAVED_LEVELS = {"BASE": f"BASE|s{SCALE}", "CED|FULL": f"CED|FULL|s{SCALE}", "CED|EFFECT": "CED|EFFECT",
                **{f"KNN|{k}|FULL": f"KNN|{k}|FULL|s{SCALE}" for k in FUSED_KS},
                **{f"KNN|{k}|EFFECT": f"KNN|{k}|EFFECT" for k in FUSED_KS}}


def compare_to_saved(results: dict, levels: dict, saved_summary: dict) -> dict:
    """Exact equality of the published-seed statistics with the saved summary's entries."""
    unequal = []
    for mine, theirs in SAVED_CONTRASTS.items():
        if dt._canonical(results[mine]) != saved_summary["contrasts"][theirs]:
            unequal.append(("contrast", mine))
    for mine, theirs in SAVED_LEVELS.items():
        if dt._canonical(levels[mine]) != saved_summary["levels"][theirs]:
            unequal.append(("level", mine))
    return {"checked_contrasts": len(SAVED_CONTRASTS), "checked_levels": len(SAVED_LEVELS),
            "unequal": unequal, "equal": not unequal}


# ----------------------------------------------------------------------------- io helpers

def _artifact_hashes(run_dir: Path) -> dict:
    """``ARTIFACTS.sha256`` of a P1-6 or P1-6D run: name to sha256."""
    out = {}
    for line in (Path(run_dir) / "ARTIFACTS.sha256").read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            out[name] = digest
    return out


def _check_artifacts(run_dir: Path, names) -> dict:
    recorded = _artifact_hashes(run_dir)
    observed = {name: pt._sha256(Path(run_dir) / name) for name in names}
    return {name: bool(recorded.get(name) == digest) for name, digest in observed.items()}


def _parse_runs(items) -> dict:
    runs = dict(item.split("=", 1) for item in items)
    if set(runs) != set(SET_NAMES):
        raise ValueError(f"--target-run must name {SET_NAMES}, got {sorted(runs)}")
    return {name: Path(path) for name, path in runs.items()}


def _load_pooled(output: Path, name: str) -> dict:
    loaded = {}
    for held in HELD:
        with np.load(Path(output) / f"rows_{name}_{held}.npz", allow_pickle=False) as store:
            loaded[held] = {key: store[key] for key in store.files}
    arms = [key for key in loaded[HELD[0]] if key not in ("set", "sign", "view")]
    return {"labels": np.concatenate([loaded[h]["set"].astype(str) for h in HELD]),
            "signs": np.concatenate([loaded[h]["sign"] for h in HELD]),
            "context": np.concatenate([np.full(loaded[h]["set"].size, h) for h in HELD]),
            "rows": {arm: np.concatenate([loaded[h][arm] for h in HELD]) for arm in arms}}


# ----------------------------------------------------------------------------- stages

def stage_base(args):
    import torch

    from ..final_clean_model_v1.model import CleanAttributionModel
    from ..final_clean_model_v1.scoring import strict_legal_dims
    from ..four_context_v1 import harness as hn
    from ..model.decision_alignment_v1.assets import AuditConfig
    from ..model.global_objective_knowledge_attribution_v1.assets import GlobalAttributionAssets

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "base.json").exists():
        raise FileExistsError(output / "base.json")
    runs = _parse_runs(args.target_run)
    device = torch.device(args.device)
    config = AuditConfig.load(Path(args.config))
    assets = GlobalAttributionAssets(modalities=("STRING", "MAPKG", "TEXT"), **config.asset_arguments())
    genes = np.asarray([str(v) for v in np.load(args.genes, allow_pickle=True)])
    bridge = hn.anchor_bridge(genes, np.asarray([str(v) for v in np.load(args.anchor_genes, allow_pickle=True)]))
    targets = {}
    for name, run in runs.items():
        with np.load(run / "targets.npz", allow_pickle=False) as store:
            if not np.array_equal(store["genes"].astype(str), genes):
                raise AssertionError(f"{name}: targets were built on another gene axis")
            targets[name] = store["vectors"]
    record = {"seeds": {}, "sets": {name: int(v.shape[0]) for name, v in targets.items()}}
    for seed in SEEDS:
        chosen = resolve_checkpoint(Path(args.select_dir) / SELECT_FILES[seed])
        if seed == PUBLISHED:
            published_run = json.loads((runs["hallmark"] / "base.json").read_text())["checkpoint"]
            if chosen["checkpoint"] != published_run:
                raise AssertionError("the published checkpoint is not the one P1-6 scored with")
        model = CleanAttributionModel(strict_legal_dims(assets)).to(device)
        model.load_state_dict(torch.load(chosen["checkpoint"], map_location=device, weights_only=False)["model_state"],
                              strict=True)
        model.eval()
        entry = {**chosen, "contexts": {}}
        for held in HELD:
            pack = hn.load_pack(held, args.packs)
            positions = np.asarray(pack.self_positions)
            if seed == PUBLISHED:
                reference = [np.asarray(pack.base[v]) for v in (0, 1)]
            else:
                with np.load(Path(args.seed_scores_dir) / f"base_{seed}" / f"base_{held}.npz",
                             allow_pickle=False) as store:
                    if not np.array_equal(store["ids"].astype(str), np.asarray(pack.ids, dtype=str)):
                        raise AssertionError(f"{seed}/{held}: reference scores are on another pool")
                    reference = [store["base_0"], store["base_1"]]
            errors = []
            for view in (0, 1):
                real = pt.base_scores(model, assets, pack.ids, pack.sources[view][positions],
                                      (pack.sources[view] + pack.responses[view])[positions], bridge, device)
                errors.append(float(np.abs(real - reference[view]).max()))
            ctx = {"G1_max_abs_error": max(errors), "G1_passes": max(errors) <= BASE_TOLERANCE}
            if not ctx["G1_passes"]:
                pt._write_json(output / f"G1_FAILED_{seed}_{held}.json", ctx)
                raise AssertionError(f"{seed}/{held}: base path does not reproduce the reference scores: {ctx}")
            norms = [float(np.median(np.linalg.norm(np.asarray(pack.query_responses[v], dtype=np.float64), axis=1)))
                     for v in (0, 1)]
            ctx["median_query_norm"] = norms
            for name, vectors in targets.items():
                arrays = {}
                for view in (0, 1):
                    source = np.asarray(pack.sources[view], dtype=np.float64).mean(axis=0)
                    sources = np.repeat(source[None], vectors.shape[0], axis=0)
                    arrays[f"base_{SCALE}_{view}"] = pt.base_scores(
                        model, assets, pack.ids, sources, sources + SCALE * norms[view] * vectors, bridge, device)
                folder = output / "base" / name / seed
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / f"base_{held}.npz").open("xb") as stream:
                    np.savez(stream, ids=pack.ids, **arrays)
                if seed == PUBLISHED:
                    with np.load(runs[name] / f"base_{held}.npz", allow_pickle=False) as store:
                        ctx[f"published_arrays_max_abs_error_{name}"] = max(
                            float(np.abs(arrays[f"base_{SCALE}_{v}"] - store[f"base_{SCALE}_{v}"]).max())
                            for v in (0, 1))
            entry["contexts"][held] = ctx
            print(seed, held, ctx, flush=True)
        record["seeds"][seed] = entry
        del model
        torch.cuda.empty_cache()
    record["runtime"] = pt._runtime()
    pt._write_json(output / "base.json", record)


def stage_run(args):
    from ..four_context_v1 import evaluate as ev
    from ..four_context_v1 import harness as hn
    from ..open_vocab_generalization_v1 import masking as mk

    held = args.held
    output = Path(args.output_dir)
    runs = _parse_runs(args.target_run)
    if any((output / f"rows_{name}_{held}.npz").exists() for name in SET_NAMES):
        raise FileExistsError(f"rows for {held} already exist in {output}")
    pack = hn.load_pack(held, args.packs)
    ids = np.asarray(pack.ids, dtype=str)
    with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
        eligible = store["eligible"].astype(bool)
        folds = store["folds"].astype(np.int64)
        ced_unit = store["unit_cross"]
    if not np.array_equal(folds, mk.fold_assignment(ids)):
        raise AssertionError(f"{held}: C-018 folds are not the published masking folds")
    gates = {"c018_effects_sha256": pt._sha256(Path(args.c018) / f"effects_{held}.npz")}

    # Inherited gates of P1-6 stage_run: G2 grade path, G4 utility path, G3 kNN hashes.
    with np.load(Path(args.p0_rows) / f"rows_{held}.npz", allow_pickle=False) as store:
        p0_base = store["BASE"]
    gates["G2_max_abs_error"] = float(np.abs(
        pt.grade_views(pack.base, pack.utility, ids, eligible, pack.self_positions) - p0_base).max())
    no_own = np.full(ids.size, -1, dtype=np.int64)
    gates["G4_max_abs_error"] = max(
        float(np.abs(pt.own_removed_cosine(np.asarray(pack.responses[1 - v])[np.asarray(pack.self_positions)],
                                           pack.responses[1 - v], no_own) - pack.utility[v]).max())
        for v in (0, 1))
    det4 = json.loads((Path(args.det4) / "knn_curve.json").read_text())["effect_sha256"]
    knn = pt.knn_effects(Path(args.packs), held, eligible, folds)
    gates["G3_knn_hash_matches"] = {str(k): hashlib.sha256(np.ascontiguousarray(e).tobytes()).hexdigest()
                                    == det4[f"{held}|raw|{k}"] for k, e in knn.items()}
    gates["inherited_pass"] = bool(gates["G2_max_abs_error"] == 0.0
                                   and gates["G4_max_abs_error"] <= UTILITY_TOLERANCE
                                   and all(gates["G3_knn_hash_matches"].values()))

    per_set = {}
    for name, run in runs.items():
        with np.load(run / "targets.npz", allow_pickle=False) as store:
            vectors, labels, signs = store["vectors"], store["labels"].astype(str), store["signs"]
            genes = store["genes"].astype(str)
        own = pt.own_columns(ids, genes)
        utility = [pt.own_removed_cosine(vectors, pack.responses[1 - v], own) for v in (0, 1)]
        queries = np.stack([vectors, vectors])
        nobody = np.full(vectors.shape[0], -1, dtype=np.int64)

        def grade(scores, utility=utility, nobody=nobody):
            return pt.grade_views(scores, utility, ids, eligible, nobody)

        ced_cosine = [ev.effect_cosine(queries, ced_unit, v) for v in (0, 1)]
        knn_cosine = {k: [knn_det.effect_cosine_det(queries, knn[k], v) for v in (0, 1)] for k in FUSED_KS}
        free = {"CED|EFFECT": grade(ced_cosine)}
        free.update({f"KNN|{k}|EFFECT": grade(knn_cosine[k]) for k in FUSED_KS})
        per_set[name] = {"labels": labels, "signs": signs, "grade": grade, "ced": ced_cosine,
                         "knn": knn_cosine, "free": free, "run": run}
        # Published seed first: the gate.
        with np.load(run / f"base_{held}.npz", allow_pickle=False) as store:
            saved_base_ids = store["ids"].astype(str)
        if not np.array_equal(saved_base_ids, ids):
            raise AssertionError(f"{name}/{held}: saved base arrays are on another pool")
        seed_base = _seed_base(output, name, PUBLISHED, held, ids)
        published = arm_rows(seed_base, ced_cosine, knn_cosine, grade)
        with np.load(run / f"rows_{held}.npz", allow_pickle=False) as store:
            saved = {key: store[key] for key in store.files}
        match = rows_match(saved, {**published, **free}, PUBLISHED_ARMS)
        gates[f"published_rows_{name}"] = match
        gates[f"artifact_hashes_{name}"] = _check_artifacts(
            run, ("targets.npz", f"rows_{held}.npz", f"base_{held}.npz"))
        per_set[name]["published"] = published
    gates["passes"] = bool(gates["inherited_pass"] and all(
        gates[f"published_rows_{name}"][arm]["equal"] for name in SET_NAMES for arm in PUBLISHED_ARMS)
        and all(all(gates[f"artifact_hashes_{name}"].values()) for name in SET_NAMES))
    pt._write_json(output / f"gates_{held}.json", gates)
    if not gates["passes"]:
        raise AssertionError(f"{held}: gates failed: {gates}")
    print(held, "gates passed", flush=True)

    for name in SET_NAMES:
        entry = per_set[name]
        rows = {f"{arm}|{PUBLISHED}": values for arm, values in entry["published"].items()}
        for seed in SEEDS:
            if seed == PUBLISHED:
                continue
            base = _seed_base(output, name, seed, held, ids)
            rows.update({f"{arm}|{seed}": values for arm, values in
                         arm_rows(base, entry["ced"], entry["knn"], entry["grade"]).items()})
        rows.update(entry["free"])
        with (output / f"rows_{name}_{held}.npz").open("xb") as stream:
            np.savez(stream, set=np.concatenate([entry["labels"], entry["labels"]]),
                     sign=np.concatenate([entry["signs"], entry["signs"]]),
                     view=np.repeat([0, 1], entry["labels"].size), **rows)
        print(held, name, {key: round(float(np.median(v)), 4) for key, v in rows.items()
                           if key.endswith("|BASE") or key.startswith("BASE|")}, flush=True)


def _seed_base(output: Path, name: str, seed: str, held: str, ids: np.ndarray) -> list:
    with np.load(Path(output) / "base" / name / seed / f"base_{held}.npz", allow_pickle=False) as store:
        if not np.array_equal(store["ids"].astype(str), ids):
            raise AssertionError(f"{name}/{seed}/{held}: base scores are on another pool")
        return [store[f"base_{SCALE}_{v}"] for v in (0, 1)]


def stage_summarize(args):
    output = Path(args.output_dir)
    target = output / "summary.json"
    if target.exists():
        raise FileExistsError(target)
    runs = _parse_runs(args.target_run)
    for held in HELD:
        if not json.loads((output / f"gates_{held}.json").read_text())["passes"]:
            raise AssertionError(f"{held}: row gates did not pass")
    summary = {"status": "revision_programme_base_seeds", "metric": "BU@20 (nRU@20) on E_h", "scale": SCALE,
               "seeds": list(SEEDS), "gate": {}, "sets": {}}
    for name in SET_NAMES:
        pooled = _load_pooled(output, name)
        if name == "hallmark":
            clusters = pooled["labels"]
        else:
            registry = json.loads((runs[name] / "registry.json").read_text())
            clusters = np.asarray([registry["signatures"][t]["cluster"] for t in pooled["labels"].tolist()], dtype=str)
        saved_summary = json.loads((runs[name] / "summary.json").read_text())
        block = {"clusters": int(np.unique(clusters).size), "rows": int(clusters.size), "seeds": {}}
        for seed in SEEDS:
            results, levels = summarize_seed(pooled, clusters, seed)
            if seed == PUBLISHED:
                gate = compare_to_saved(results, levels, saved_summary)
                summary["gate"][name] = gate
                pt._write_json(output / f"gate_summary_{name}.json", gate)
                if not gate["equal"]:
                    raise AssertionError(f"{name}: published-seed statistics differ from the saved summary: {gate}")
            block["seeds"][seed] = {"contrasts": results, "levels": levels}
        summary["sets"][name] = block
    pt._write_json(target, summary)
    for name, block in summary["sets"].items():
        print(name, f"({block['clusters']} clusters)")
        for seed, entry in block["seeds"].items():
            for contrast, value in entry["contrasts"].items():
                print(f"  {seed} {contrast}: {value['median']:+.4f} "
                      f"[{value['median_ci95'][0]:+.4f}, {value['median_ci95'][1]:+.4f}]",
                      {h: round(v, 4) for h, v in value["by_context_median"].items()})
            print(f"  {seed} levels:", {arm: round(v["median"], 4) for arm, v in entry["levels"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("base", "run", "summarize"), required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--target-run", dest="target_run", action="append", required=True,
                        help="hallmark=<P1-6 run dir> and disease=<P1-6D run dir>")
    parser.add_argument("--packs")
    parser.add_argument("--genes")
    parser.add_argument("--config")
    parser.add_argument("--anchor-genes", dest="anchor_genes")
    parser.add_argument("--select-dir", dest="select_dir", help="P0-3 run with select_*.json")
    parser.add_argument("--seed-scores-dir", dest="seed_scores_dir", help="P0-3 run with base_<seed>/ rescores")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--c018")
    parser.add_argument("--p0-rows", dest="p0_rows")
    parser.add_argument("--det4")
    args = parser.parse_args()
    {"base": stage_base, "run": stage_run, "summarize": stage_summarize}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
