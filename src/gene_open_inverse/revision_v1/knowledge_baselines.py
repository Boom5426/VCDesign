#!/usr/bin/env python3
"""KNOWLEDGE_BASELINES_V1: MAP-KG-kNN, GenePT-kNN and GenePT-ridge baselines (preregistered).

Preregistration: ``Paper/notes/KNOWLEDGE_BASELINES_PREREG_2026-11-13.md`` (preregistered before the run).

Every arm is a frozen estimator with one thing changed, the static feature block:
- kNN arms: ``knn_det.predict_det`` on an atlas built exactly as ``string_knn.atlas``, with the
  STRING block replaced by MAP-KG or GenePT unit vectors;
- GenePT-ridge: the unit-target CED recipe (``effect_v2.fit_unit``, the ``arms.fit_both`` unit arm)
  with GenePT vectors as features and GenePT presence as ``present``.
Masking is the C-018 eligible set and folds, as ``knn_curve`` and C-018 apply them.

Stages:
    convert    (local) GenePT pickle -> npz with a restricted unpickler; records sha256
    gate       G1 (STRING extractor = string_knn.atlas, det4 hashes) and G2 (ridge harness with the
               original features = published CED rows in HepG2)
    run        --held h --arms MAPKG|GENEPT: effects, single-gene and programme rows, with the
               STRING-kNN, CED and BASE comparators gated against det4 and P1-6 (G4)
    summarize  --arms MAPKG|GENEPT: the preregistered contrasts
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pickle
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HELD = ("RPE1", "HepG2", "Jurkat")
CONTEXTS = ("K562", "RPE1", "HepG2", "Jurkat")
KS = (1, 5, 10, 20, 50, 100, 200)
FOLDS = 5
ROW_TOLERANCE = 1e-12
PROGRAMME_SCALE = 1.0
SECONDARY_K = 20
G2_CONTEXT = "HepG2"
GENEPT_DIM = 1536
ARM_GROUPS = {"MAPKG": ("MAPKG_KNN",), "GENEPT": ("GENEPT_KNN", "GENEPT_RIDGE")}


# ----------------------------------------------------------------------------- features

def unit_block(values: np.ndarray, flag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float32 unit rows and presence (flag and nonzero norm), as ``string_knn.string_unit``."""
    x = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1)
    present = np.asarray(flag, dtype=bool) & (norm > 0)
    return x / np.maximum(norm[:, None], 1e-30), present


def string_extract(pack) -> tuple[np.ndarray, np.ndarray]:
    from ..knowledge_baselines_v1 import string_knn as sk

    return sk.string_unit(pack.features)


def mapkg_extract(pack) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(pack.features)
    if features.ndim != 2 or features.shape[1] != 1538:
        raise ValueError(f"unexpected static feature width: {features.shape}")
    return unit_block(features[:, 512:1536], features[:, -1] > 0.5)


def genept_lookup(ids: np.ndarray, table: dict) -> tuple[np.ndarray, np.ndarray]:
    """GenePT rows for ``ids``: the exact symbol, else the one key equal to it ignoring case.

    GenePT's table also holds non-human symbols (``Alb`` beside ``ALB``), so a case-insensitive
    match can be ambiguous. An ambiguous symbol without an exact key is absent, never resolved by
    picking one (deviation D1 to the preregistration, recorded before any arm was scored).
    Missing symbols get a zero row and are absent; there is no alias resolution.
    """
    keys = np.asarray(table["ids"], dtype=str).tolist()
    exact = {name: row for row, name in enumerate(keys)}
    folded: dict[str, list] = {}
    for row, name in enumerate(keys):
        folded.setdefault(name.upper(), []).append(row)
    values = np.asarray(table["values"], dtype=np.float32)
    out = np.zeros((len(ids), values.shape[1]), dtype=np.float32)
    found = np.zeros(len(ids), dtype=bool)
    for position, name in enumerate(np.asarray(ids, dtype=str).tolist()):
        row = exact.get(name)
        if row is None:
            rows = folded.get(name.upper(), [])
            row = rows[0] if len(rows) == 1 else None
        if row is not None:
            out[position] = values[row]
            found[position] = True
    return out, found


def genept_match_kinds(ids: np.ndarray, table: dict) -> dict:
    """How each symbol was matched: exact, unique case-folded, ambiguous (absent) or missing."""
    keys = set(np.asarray(table["ids"], dtype=str).tolist())
    folded: dict[str, int] = {}
    for name in keys:
        folded[name.upper()] = folded.get(name.upper(), 0) + 1
    counts = {"exact": 0, "case_folded_unique": 0, "ambiguous_absent": 0, "missing": 0}
    for name in np.asarray(ids, dtype=str).tolist():
        if name in keys:
            counts["exact"] += 1
        elif folded.get(name.upper(), 0) == 1:
            counts["case_folded_unique"] += 1
        elif folded.get(name.upper(), 0) > 1:
            counts["ambiguous_absent"] += 1
        else:
            counts["missing"] += 1
    return counts


def genept_extractor(table: dict):
    def extract(pack):
        raw, found = genept_lookup(pack.ids, table)
        return unit_block(raw, found)
    return extract


def feature_atlas(packs: dict, training: tuple, extract) -> dict:
    """``string_knn.atlas`` with the STRING block replaced by ``extract(pack)`` (gate G1)."""
    from ..four_context_v1 import evaluate as ev

    genes: dict[str, list] = {}
    for name in training:
        pack = packs[name]
        x, present = extract(pack)
        for row in np.flatnonzero(pack.fit_mask & present):
            gene = str(pack.ids[row])
            response = ev.consensus(pack.responses[:, row])
            if gene in genes:
                old_x, total, total_unit, count = genes[gene]
                if not np.allclose(old_x, x[row], atol=1e-5, rtol=1e-5):
                    raise ValueError(f"static feature differs across contexts: {gene}")
                total += response
                total_unit += response / max(np.linalg.norm(response), 1e-30)
                genes[gene][3] = count + 1
            else:
                genes[gene] = [x[row].copy(), response, response / max(np.linalg.norm(response), 1e-30), 1]
    ids = np.asarray(sorted(genes), dtype=str)
    return {"ids": ids,
            "x": np.stack([genes[g][0] for g in ids]).astype(np.float32),
            "response_raw": np.stack([genes[g][1] / genes[g][3] for g in ids]).astype(np.float32),
            "response_unit": np.stack([genes[g][2] / genes[g][3] for g in ids]).astype(np.float32),
            "context_counts": np.asarray([genes[g][3] for g in ids], dtype=np.int16)}


def masked_knn(x, present, full: dict, folds: np.ndarray, eligible: np.ndarray, ids: np.ndarray, k: int):
    """``knn_curve``'s det4 masked effect at k."""
    from ..knowledge_baselines_v1 import string_knn as sk
    from . import knn_det

    effect = knn_det.predict_det(x, present, full, k, "raw")
    for fold in range(FOLDS):
        target = eligible & (folds == fold)
        masked = set(ids[target].tolist())
        train = sk.subset_atlas(full, masked)
        if masked & set(train["ids"].tolist()):
            raise AssertionError("a masked response survived in the kNN atlas")
        effect[target] = knn_det.predict_det(x[target], present[target], train, k, "raw")
    return effect


def exposure_mask(eligible: np.ndarray, present: np.ndarray, ids: np.ndarray, training_ids) -> np.ndarray:
    """Candidates to mask for an arm: the C-018 eligible set, plus every candidate the arm's features cover
    whose identity has a fit row (a measured response) in a training context (deviation D2).

    C-018 masks every candidate whose own response its pool holds; with STRING or MAP-KG features that set
    is the eligible set. GenePT covers genes without either, whose own responses would otherwise sit
    unmasked in the GenePT atlas and ridge pool and enter the fusion's per-query z-score. Grading stays on
    ``eligible``.
    """
    inside = np.isin(np.asarray(ids, dtype=str), np.asarray(sorted(set(training_ids)), dtype=str))
    return np.asarray(eligible, dtype=bool) | (np.asarray(present, dtype=bool) & inside)


def fit_identities(packs: dict, training: tuple) -> set:
    """Identities with a fit row whose features are present, in any training context."""
    return {str(name) for t in training
            for name in np.asarray(packs[t].ids, dtype=str)[np.asarray(packs[t].fit_mask, dtype=bool)
                                                            & np.asarray(packs[t].present, dtype=bool)]}


def with_features(pack, features: np.ndarray, present: np.ndarray):
    """The same pack with only its static features and presence replaced."""
    return dataclasses.replace(pack, features=np.asarray(features), present=np.asarray(present, dtype=bool))


def masked_ridge(hn_packs: dict, held: str, eligible: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """The C-018 masked unit-target CED effect for ``held``, on whatever features the packs carry."""
    from ..four_context_v1 import harness as hn
    from ..open_vocab_generalization_v1 import masking as mk
    from . import effect_v2 as v2

    pack = hn_packs[held]
    ids = np.asarray(pack.ids, dtype=str)
    training = tuple(name for name in CONTEXTS if name != held)
    seen = v2.fit_unit(hn.training_pool(hn_packs, training), training).effect(pack.features, pack.present)
    by_fold = []
    for fold in range(FOLDS):
        inside = eligible & (folds == fold)
        pool = mk.masked_training_pool(hn_packs, training, np.take(ids, np.flatnonzero(inside)))
        by_fold.append(v2.fit_unit(pool, training).effect(pack.features, pack.present))
        print(f"{held} ridge fold {fold} fitted", flush=True)
    return mk._crossfit(seen, by_fold, eligible, folds)


# ----------------------------------------------------------------------------- GenePT asset

class SafeUnpickler(pickle.Unpickler):
    """Only dicts, lists, strings, numbers and numpy arrays; any other global is refused."""

    ALLOWED = {("builtins", "dict"), ("builtins", "list"), ("builtins", "str"), ("builtins", "float"),
               ("builtins", "int"), ("_codecs", "encode"), ("numpy", "ndarray"), ("numpy", "dtype"),
               ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def load_safe_pickle(path: Path):
    with Path(path).open("rb") as stream:
        return SafeUnpickler(stream).load()


def genept_table(mapping: dict) -> dict:
    """{symbol: vector} -> ids in their original case, sorted, and a float32 matrix."""
    ids = [str(key) for key in mapping]
    if len(set(ids)) != len(ids):
        raise ValueError("GenePT symbols repeat")
    keys = list(mapping)
    order = np.argsort(np.asarray(ids))
    values = np.stack([np.asarray(mapping[keys[i]], dtype=np.float32).ravel() for i in order])
    if values.shape[1] != GENEPT_DIM or not np.isfinite(values).all():
        raise ValueError(f"unexpected GenePT values: {values.shape}")
    return {"ids": np.asarray(ids)[order], "values": values}


# ----------------------------------------------------------------------------- io helpers

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=float)
        stream.write("\n")


def _runtime() -> dict:
    return {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "numpy": np.__version__}


def _check_prereg(args) -> str:
    recorded = Path(args.prereg_sha256).read_text().split()[0]
    observed = _sha256(Path(args.prereg))
    if observed != recorded:
        raise AssertionError("the preregistration differs from its recorded hash")
    return observed


def _load_genept(args) -> tuple[dict, str]:
    recorded = Path(args.genept_sha256).read_text().split()[0]
    observed = _sha256(Path(args.genept))
    if observed != recorded:
        raise AssertionError("the GenePT npz differs from its recorded hash")
    with np.load(args.genept, allow_pickle=False) as store:
        return {"ids": store["ids"].astype(str), "values": store["values"]}, observed


def _c018(args, held: str, ids: np.ndarray):
    from ..open_vocab_generalization_v1 import masking as mk

    with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
        eligible = store["eligible"].astype(bool)
        folds = store["folds"].astype(np.int64)
        ced = store["unit_cross"]
    if not np.array_equal(folds, mk.fold_assignment(ids)):
        raise AssertionError(f"{held}: C-018 folds are not the published masking folds")
    return eligible, folds, ced


# ----------------------------------------------------------------------------- stages

def stage_convert(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    table = genept_table(load_safe_pickle(Path(args.pickle)))
    with output.open("xb") as stream:
        np.savez(stream, ids=table["ids"], values=table["values"])
    digest = _sha256(output)
    Path(str(output) + ".sha256").write_text(f"{digest}  {output.name}\nsource {Path(args.pickle).name} "
                                             f"sha256 {_sha256(Path(args.pickle))}\n")
    print(json.dumps({"genes": int(table["ids"].size), "dim": int(table["values"].shape[1]), "sha256": digest}))


def stage_gate(args):
    from ..four_context_v1 import evaluate as ev
    from ..four_context_v1 import harness as hn
    from ..knowledge_baselines_v1 import string_knn as sk
    from . import p0_strict as p0

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "gate.json").exists():
        raise FileExistsError(output / "gate.json")
    gate = {"prereg_sha256": _check_prereg(args)}
    sk_packs = {name: sk.load_pack(Path(args.packs) / f"{name}.npz", name in HELD) for name in CONTEXTS}
    det4_hashes = json.loads((Path(args.det4) / "knn_curve.json").read_text())["effect_sha256"]
    for held in HELD:
        training = tuple(name for name in CONTEXTS if name != held)
        frozen = sk.atlas(sk_packs, training, set())
        built = feature_atlas(sk_packs, training, string_extract)
        gate[f"G1_atlas_equal_{held}"] = all(np.array_equal(built[key], frozen[key]) for key in frozen)
        ids = np.asarray(sk_packs[held].ids, dtype=str)
        eligible, folds, _ = _c018(args, held, ids)
        x, present = string_extract(sk_packs[held])
        gate[f"G1_det4_hashes_{held}"] = all(
            _array_sha256(masked_knn(x, present, built, folds, eligible, ids, k)) == det4_hashes[f"{held}|raw|{k}"]
            for k in KS)
        print(f"G1 {held}: {gate[f'G1_atlas_equal_{held}']}, {gate[f'G1_det4_hashes_{held}']}", flush=True)
    hn_packs = {name: hn.load_pack(name, args.packs) for name in CONTEXTS}
    pack = hn_packs[G2_CONTEXT]
    eligible, folds, ced = _c018(args, G2_CONTEXT, np.asarray(pack.ids, dtype=str))
    effect = masked_ridge(hn_packs, G2_CONTEXT, eligible, folds)
    cos = [ev.effect_cosine(pack.query_responses, effect, v) for v in (0, 1)]
    rows = p0.grade(pack, [ev.fuse(pack.base[v], cos[v]) for v in (0, 1)], eligible)
    with np.load(Path(args.det4) / f"rows_{G2_CONTEXT}.npz", allow_pickle=False) as store:
        gate["G2_ridge_rows_vs_det4_CED"] = float(np.abs(rows - store["CED|FULL"]).max())
    gate["G2_ridge_effect_vs_c018_max_abs"] = float(np.abs(effect - ced).max())
    gate["passes"] = bool(all(v for k, v in gate.items() if k.startswith("G1_"))
                          and gate["G2_ridge_rows_vs_det4_CED"] <= ROW_TOLERANCE)
    gate["runtime"] = _runtime()
    _write_json(output / "gate.json", gate)
    print(json.dumps(gate, indent=1))
    if not gate["passes"]:
        raise AssertionError("knowledge-baseline gates failed")


def stage_run(args):
    from ..four_context_v1 import evaluate as ev
    from ..four_context_v1 import harness as hn
    from ..knowledge_baselines_v1 import string_knn as sk
    from . import knn_det
    from . import p0_strict as p0
    from . import programme_targets as pt

    held, group = args.held, args.arms
    output = Path(args.output_dir)
    gate_record = json.loads((output / "gate.json").read_text())
    prereg = _check_prereg(args)
    if not gate_record["passes"] or gate_record["prereg_sha256"] != prereg:
        raise PermissionError("gates G1 and G2 have not passed under this preregistration")
    target_file = output / f"rows_{group}_{held}.npz"
    if target_file.exists():
        raise FileExistsError(target_file)
    record = {"held": held, "arms": group, "prereg_sha256": prereg}
    table = None
    if group == "GENEPT":
        table, record["genept_sha256"] = _load_genept(args)

    sk_packs = {name: sk.load_pack(Path(args.packs) / f"{name}.npz", name in HELD) for name in CONTEXTS}
    hn_packs = {name: hn.load_pack(name, args.packs) for name in CONTEXTS}
    pack = hn_packs[held]
    ids = np.asarray(pack.ids, dtype=str)
    if not np.array_equal(ids, sk_packs[held].ids):
        raise AssertionError(f"{held}: harness and kNN packs on different candidate axes")
    eligible, folds, ced = _c018(args, held, ids)
    training = tuple(name for name in CONTEXTS if name != held)
    string_full = feature_atlas(sk_packs, training, string_extract)
    xs, ps = string_extract(sk_packs[held])
    record["STRING_masked_beyond_eligible"] = int((exposure_mask(eligible, ps, ids, string_full["ids"]) & ~eligible).sum())

    effects = {}            # name -> (effect, cosine convention)
    for k in KS:
        effects[f"STRING_KNN{k}"] = (masked_knn(xs, ps, string_full, folds, eligible, ids, k), "det")
    effects["CED"] = (ced, "frozen")
    extractors = {"MAPKG_KNN": mapkg_extract}
    if table is not None:
        extractors["GENEPT_KNN"] = genept_extractor(table)
    for arm in ARM_GROUPS[group]:
        if arm.endswith("_KNN"):
            extract = extractors[arm]
            full = feature_atlas(sk_packs, training, extract)
            x, present = extract(sk_packs[held])
            if arm == "GENEPT_KNN":
                record["GENEPT_match_kinds_pool"] = genept_match_kinds(ids, table)
                record["GENEPT_match_kinds_eligible"] = genept_match_kinds(ids[eligible], table)
            masked = exposure_mask(eligible, present, ids, full["ids"])
            record[f"{arm}_coverage"] = {"atlas_genes": int(full["ids"].size), "pool_present": int(present.sum()),
                                         "eligible_present": int((present & eligible).sum()),
                                         "eligible": int(eligible.sum()),
                                         "masked_beyond_eligible": int((masked & ~eligible).sum())}
            for k in KS:
                effects[f"{arm}{k}"] = (masked_knn(x, present, full, folds, masked, ids, k), "det")
        else:       # GENEPT_RIDGE
            extract = genept_extractor(table)
            swapped = {}
            for name, p in hn_packs.items():
                x, present = extract(p)
                swapped[name] = with_features(p, x, present)
            masked = exposure_mask(eligible, swapped[held].present, ids, fit_identities(swapped, training))
            record["GENEPT_RIDGE_coverage"] = {name: int(np.asarray(swapped[name].present).sum()) for name in swapped}
            record["GENEPT_RIDGE_masked_beyond_eligible"] = int((masked & ~eligible).sum())
            effects["GENEPT_RIDGE"] = (masked_ridge(swapped, held, masked, folds), "frozen")

    def cosine(effect, convention, targets, view):
        if convention == "det":
            return knn_det.effect_cosine_det(targets, effect, view)
        return ev.effect_cosine(targets, effect, view)

    p16 = Path(args.p16)
    with np.load(p16 / "targets.npz", allow_pickle=False) as store:
        vectors = np.asarray(store["vectors"], dtype=np.float64)
        set_labels, genes = store["labels"].astype(str), store["genes"].astype(str)
    with np.load(p16 / f"base_{held}.npz", allow_pickle=False) as store:
        if not np.array_equal(store["ids"].astype(str), ids):
            raise AssertionError(f"{held}: programme base on another candidate axis")
        base_p = [store[f"base_{PROGRAMME_SCALE}_{v}"] for v in (0, 1)]
    own = pt.own_columns(ids, genes)
    utility_p = [pt.own_removed_cosine(vectors, pack.responses[1 - v], own) for v in (0, 1)]   # P1-6 exactly
    targets_p = np.stack([vectors, vectors])
    nobody = np.full(vectors.shape[0], -1, dtype=np.int64)

    rows = {"gene|BASE": p0.grade(pack, pack.base, eligible),
            "programme|BASE": pt.grade_views(base_p, utility_p, ids, eligible, nobody)}
    for name, (effect, convention) in effects.items():
        cos = [cosine(effect, convention, pack.query_responses, v) for v in (0, 1)]
        rows[f"gene|{name}|FULL"] = p0.grade(pack, [ev.fuse(pack.base[v], cos[v]) for v in (0, 1)], eligible)
        rows[f"gene|{name}|EFFECT"] = p0.grade(pack, cos, eligible)
        cos_p = [cosine(effect, convention, targets_p, v) for v in (0, 1)]
        rows[f"programme|{name}|FULL"] = pt.grade_views([ev.fuse(base_p[v], cos_p[v]) for v in (0, 1)],
                                                        utility_p, ids, eligible, nobody)
        rows[f"programme|{name}|EFFECT"] = pt.grade_views(cos_p, utility_p, ids, eligible, nobody)
        record.setdefault("effect_sha256", {})[name] = _array_sha256(effect)

    with np.load(Path(args.det4) / f"rows_{held}.npz", allow_pickle=False) as store:
        det4 = {key: store[key] for key in store.files}
    with np.load(p16 / f"rows_{held}.npz", allow_pickle=False) as store:
        p16_rows = {key: store[key] for key in store.files}
    gene_pairs = {"gene|BASE": "BASE", "gene|CED|FULL": "CED|FULL", "gene|CED|EFFECT": "CED|EFFECT",
                  **{f"gene|STRING_KNN{k}|FULL": f"KNN|raw|{k}|FULL" for k in KS},
                  **{f"gene|STRING_KNN{k}|EFFECT": f"KNN|raw|{k}|EFFECT" for k in KS}}
    prog_pairs = {"programme|BASE": f"BASE|s{PROGRAMME_SCALE}", "programme|CED|FULL": f"CED|FULL|s{PROGRAMME_SCALE}",
                  "programme|CED|EFFECT": "CED|EFFECT",
                  **{f"programme|STRING_KNN{k}|FULL": f"KNN|{k}|FULL|s{PROGRAMME_SCALE}" for k in KS},
                  **{f"programme|STRING_KNN{k}|EFFECT": f"KNN|{k}|EFFECT" for k in KS}}
    g4 = {key: float(np.abs(rows[key] - det4[ref]).max()) for key, ref in gene_pairs.items()}
    g4.update({key: float(np.abs(rows[key] - p16_rows[ref]).max()) for key, ref in prog_pairs.items()})
    record["G4_max_abs_error"] = g4
    record["G4_query_order"] = bool(np.array_equal(det4["query_gene"].astype(str), p0.query_labels(pack)))
    record["G4_passes"] = bool(record["G4_query_order"] and max(g4.values()) <= ROW_TOLERANCE)
    if not record["G4_passes"]:
        _write_json(output / f"GATE_FAILED_G4_{group}_{held}.json", record)
        raise AssertionError(f"{held}: comparator rows do not reproduce det4 / P1-6")
    with target_file.open("xb") as stream:
        np.savez(stream, query_gene=p0.query_labels(pack), set=np.concatenate([set_labels, set_labels]), **rows)
    record["medians"] = {key: float(np.median(value)) for key, value in rows.items()}
    record["runtime"] = _runtime()
    _write_json(output / f"run_{group}_{held}.json", record)
    print(held, group, json.dumps({k: round(v, 4) for k, v in record["medians"].items() if "|FULL" in k or "BASE" in k}),
          flush=True)


def stage_summarize(args):
    from ..decision_consistent_effect_v1 import stats as st

    group = args.arms
    output = Path(args.output_dir)
    target = output / f"summary_{group}.json"
    if target.exists():
        raise FileExistsError(target)
    prereg = _check_prereg(args)
    loaded = {}
    for held in HELD:
        with np.load(output / f"rows_{group}_{held}.npz", allow_pickle=False) as store:
            loaded[held] = {key: store[key] for key in store.files}
    cluster = {"gene": np.concatenate([loaded[h]["query_gene"].astype(str) for h in HELD]),
               "programme": np.concatenate([loaded[h]["set"].astype(str) for h in HELD])}
    context = {"gene": np.concatenate([np.full(loaded[h]["query_gene"].size, h) for h in HELD]),
               "programme": np.concatenate([np.full(loaded[h]["set"].size, h) for h in HELD])}

    def pooled(key):
        return np.concatenate([loaded[h][key] for h in HELD])

    def stat(a, b, kind):
        values = pooled(a) - pooled(b)
        r = st.cluster_bootstrap_labels(values, cluster[kind])
        low, high = r["median_ci95"]
        return {"median": r["median"], "median_ci95": r["median_ci95"],
                "reading": "above" if low > 0 else "below" if high < 0 else "tie",
                "by_context_median": {h: float(np.median(values[context[kind] == h])) for h in HELD}}

    contrasts = {}
    for arm in ARM_GROUPS[group]:
        names = [arm] if arm == "GENEPT_RIDGE" else [f"{arm}{k}" for k in KS]
        for name in names:
            contrasts[f"gene|{name} - CED"] = stat(f"gene|{name}|FULL", "gene|CED|FULL", "gene")
            contrasts[f"gene|{name} - BASE"] = stat(f"gene|{name}|FULL", "gene|BASE", "gene")
            partners = KS if arm == "GENEPT_RIDGE" else (int(name[len(arm):]),)
            for k in partners:
                contrasts[f"gene|{name} - STRING_KNN{k}"] = stat(f"gene|{name}|FULL", f"gene|STRING_KNN{k}|FULL", "gene")
            contrasts[f"gene_effect|{name} - CED"] = stat(f"gene|{name}|EFFECT", "gene|CED|EFFECT", "gene")
        secondary = [arm] if arm == "GENEPT_RIDGE" else [f"{arm}{SECONDARY_K}"]
        for name in secondary:
            contrasts[f"programme|{name} - CED"] = stat(f"programme|{name}|FULL", "programme|CED|FULL", "programme")
            contrasts[f"programme|{name} - BASE"] = stat(f"programme|{name}|FULL", "programme|BASE", "programme")
            contrasts[f"programme|{name} - STRING_KNN{SECONDARY_K}"] = stat(
                f"programme|{name}|FULL", f"programme|STRING_KNN{SECONDARY_K}|FULL", "programme")
            contrasts[f"programme_effect|{name} - CED"] = stat(f"programme|{name}|EFFECT", "programme|CED|EFFECT",
                                                               "programme")
    levels = {key: float(np.median(pooled(key))) for key in loaded[HELD[0]] if key.startswith(("gene|", "programme|"))}
    summary = {"status": f"KNOWLEDGE_BASELINES_V1 {group}", "prereg_sha256": prereg, "contrasts": contrasts,
               "levels": levels, "runtime": _runtime()}
    _write_json(target, summary)
    for key, value in contrasts.items():
        low, high = value["median_ci95"]
        print(f"{key}: {value['median']:+.4f} [{low:+.4f}, {high:+.4f}] {value['reading']}",
              {h: round(v, 4) for h, v in value["by_context_median"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("convert", "gate", "run", "summarize"), required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--prereg")
    parser.add_argument("--prereg-sha256")
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--arms", choices=tuple(ARM_GROUPS))
    parser.add_argument("--packs")
    parser.add_argument("--c018")
    parser.add_argument("--det4")
    parser.add_argument("--p16")
    parser.add_argument("--genept")
    parser.add_argument("--genept-sha256")
    parser.add_argument("--pickle")
    parser.add_argument("--output")
    args = parser.parse_args()
    common = ("output_dir", "prereg", "prereg_sha256")
    needs = {"convert": ("pickle", "output"), "gate": common + ("packs", "c018", "det4"),
             "run": common + ("held", "arms", "packs", "c018", "det4", "p16"), "summarize": common + ("arms",)}
    if args.stage == "run" and args.arms == "GENEPT":
        needs["run"] += ("genept", "genept_sha256")
    missing = [n for n in needs[args.stage] if not getattr(args, n)]
    if missing:
        parser.error(f"--stage {args.stage} needs {missing}")
    {"convert": stage_convert, "gate": stage_gate, "run": stage_run, "summarize": stage_summarize}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
