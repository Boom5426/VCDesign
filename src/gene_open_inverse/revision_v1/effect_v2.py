#!/usr/bin/env python3
"""EFFECT_V2: a reliability-weighted, retrieval-augmented effect branch (preregistered).

Preregistration: ``Paper/notes/EFFECT_V2_PREREG_2026-11-13.md`` (preregistered before the run).

The effect branch contains frozen STRING-kNN as a special case (eta = 0, q = 0, LINEAR,
lambda = 0, tau = 0) and extends it with a MAPKG kernel term, neighbour reliability weights,
softmax weights, the CED direction and a candidate reliability factor. BASE, the utility, the
masking and the FULL fusion stay frozen.

Stages:
    inner      --held h: both pseudo-held contexts p of h; the pack of h is never loaded. Gates
               (inner CED = stored target_nested rows, memory = knn_det.predict_det), then every
               stage-1 configuration and the frozen kNN grid, then the staged selection on {p1},
               {p2} and {p1, p2}.
    gate       the cross-selected inner estimate of v2 minus kNN*; decides whether outer runs.
    outer      --held h: refuses unless the gate passed. Equivalence gates against det4 and
               P1-6, then the selected configuration, its ablations, U1 and programme targets.
    summarize  the preregistered contrasts and readings.

Implementation note: for lambda > 0 the cosine cos(q, unit(m) + lambda unit(c)) is formed from
cos(q, m), cos(q, c) and unit(m).unit(c), which is the same quantity up to rounding (test 31).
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
CONTEXTS = ("K562", "RPE1", "HepG2", "Jurkat")
FROZEN_KS = (1, 5, 10, 20, 50, 100, 200)
US_KS = (1, 5, 20, 200)  # the k values UTILITY_SENSITIVITY_V1 saved
GATE_KS = (5, 20, 50)
GRID_K = (5, 10, 20, 50)
GRID_WEIGHTS = ("LINEAR", 0.05, 0.1)
GRID_ETA = (0.0, 0.5)
GRID_Q = (0, 1)
GRID_LAMBDA = (0.0, 0.25, 0.5, 1.0)
GRID_TAU = (0.0, 0.5, 1.0)
FOLDS = 5
PRECISION = 9            # knn_det.PRECISION, asserted in test 30
ROW_TOLERANCE = 1e-12
MIN_POSITIVE_SETS = 4
CONFIG_CHUNK = 8
PROGRAMME_SCALE = 1.0
MAPKG_SLICE = slice(512, 1536)


# ----------------------------------------------------------------------------- configurations

def knn_equivalent(K: int) -> tuple:
    return (int(K), "LINEAR", 0.0, 0)


def memory_configs() -> list[tuple]:
    """Stage-1 memory grid, (K, weights, eta, q); the kNN-equivalent points come first."""
    out = [knn_equivalent(K) for K in GRID_K]
    for eta in GRID_ETA:
        for q in GRID_Q:
            for weights in GRID_WEIGHTS:
                for K in GRID_K:
                    if (weights, eta, q) != ("LINEAR", 0.0, 0):
                        out.append((K, weights, eta, q))
    return out


def config_key(memory: tuple, lam: float = 0.0, tau: float = 0.0) -> str:
    K, weights, eta, q = memory
    return f"K{K}|W{weights}|eta{float(eta)}|q{int(q)}|lam{float(lam)}|tau{float(tau)}"


def parse_memory(values) -> tuple:
    K, weights, eta, q = values
    return (int(K), "LINEAR" if weights == "LINEAR" else float(weights), float(eta), int(q))


def knn_key(k: int) -> str:
    return f"KNN{k}"


def chunks(items: list, size: int) -> list[list]:
    return [items[start:start + size] for start in range(0, len(items), size)]


# ----------------------------------------------------------------------------- pure functions

def unit_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-30)


def mapkg_unit(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MAPKG block of the static features (``string_knn`` layout), unit rows, with presence."""
    features = np.asarray(features)
    if features.ndim != 2 or features.shape[1] != 1538:
        raise ValueError(f"unexpected static feature width: {features.shape}")
    y = np.asarray(features[:, MAPKG_SLICE], dtype=np.float64)
    norm = np.linalg.norm(y, axis=1)
    present = np.asarray(features[:, -1] > 0.5, dtype=bool) & (norm > 0)
    return y / np.maximum(norm[:, None], 1e-30), present


def atlas_with_reliability(packs: dict, training: tuple, excluded: set) -> dict:
    """The frozen ``string_knn.atlas`` plus each gene's reliability and MAPKG vector.

    Reads ``packs[name]`` for ``name`` in ``training`` only. rel_g is the mean over training
    contexts of max(0, cos(view 0, view 1)) on exactly the rows the frozen atlas averages.
    The frozen arrays are returned unchanged.
    """
    from ..knowledge_baselines_v1 import string_knn as sk

    frozen = sk.atlas(packs, training, excluded)
    reliability: dict[str, list] = {}
    mapkg: dict[str, tuple] = {}
    for name in training:
        pack = packs[name]
        _, present = sk.string_unit(pack.features)
        y, y_present = mapkg_unit(pack.features)
        for row in np.flatnonzero(pack.fit_mask & present):
            gene = str(pack.ids[row])
            if gene in excluded:
                continue
            a = np.asarray(pack.responses[0, row], dtype=np.float64)
            b = np.asarray(pack.responses[1, row], dtype=np.float64)
            denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
            value = float(a @ b) / denominator if denominator > 0 else 0.0
            reliability.setdefault(gene, []).append(max(value, 0.0))
            if gene in mapkg:
                old_y, old_present = mapkg[gene]
                if old_present != bool(y_present[row]) or (
                        old_present and not np.allclose(old_y, y[row], atol=1e-5, rtol=1e-5)):
                    raise ValueError(f"MAPKG feature differs across contexts: {gene}")
            else:
                mapkg[gene] = (y[row].copy(), bool(y_present[row]))
    ids = frozen["ids"]
    if sorted(reliability) != ids.tolist():
        raise AssertionError("reliability rows are not the frozen atlas rows")
    return {**frozen,
            "rel": np.asarray([np.mean(reliability[g]) for g in ids], dtype=np.float64),
            "y": np.stack([mapkg[g][0] for g in ids]),
            "y_present": np.asarray([mapkg[g][1] for g in ids], dtype=bool)}


def predict_memory(x: np.ndarray, present: np.ndarray, y: np.ndarray, y_present: np.ndarray,
                   train: dict, configs: list[tuple], batch: int = 16) -> dict:
    """Memory effects for several (K, weights, eta, q), in ``knn_det.predict_det``'s batches.

    With eta = 0, q = 0 and LINEAR weights this is ``knn_det.predict_det(..., "raw")`` bit for
    bit: the same float64 similarities in the same row batches, rounded the same way, the same
    neighbour order and the same explicit weighted sum (test 30).
    """
    from . import knn_det

    response = np.asarray(train["response_raw"], dtype=np.float64)
    atlas_x = np.asarray(train["x"], dtype=np.float64)
    atlas_y = np.asarray(train["y"], dtype=np.float64)
    atlas_yp = np.asarray(train["y_present"], dtype=bool)
    rel = np.asarray(train["rel"], dtype=np.float64)
    out = {c: np.zeros((x.shape[0], response.shape[1]), dtype=np.float64) for c in configs}
    legal = np.flatnonzero(present)
    if not legal.size or not train["ids"].size:
        return out
    etas = sorted({c[2] for c in configs})
    for start in range(0, legal.size, batch):
        rows = legal[start:start + batch]
        product = np.asarray(x[rows], dtype=np.float64) @ atlas_x.T
        for eta in etas:
            if eta == 0.0:
                sims = np.round(product, PRECISION)
            else:
                both = y_present[rows][:, None] & atlas_yp[None, :]
                extra = (np.asarray(y[rows], dtype=np.float64) @ atlas_y.T) * both
                sims = np.round(product + eta * extra, PRECISION)
            kmax = min(max(c[0] for c in configs if c[2] == eta), atlas_x.shape[0])
            order = knn_det.neighbours(sims, kmax)
            for config in configs:
                K, weights, c_eta, q = config
                if c_eta != eta:
                    continue
                top = order[:, :min(K, atlas_x.shape[0])]
                s = np.take_along_axis(sims, top, axis=1)
                if weights == "LINEAR":
                    w = np.maximum(s, 0.0)
                else:
                    w = np.exp((s - s.max(axis=1, keepdims=True)) / float(weights))
                if q:
                    w = w * rel[top] ** q
                denom = w.sum(axis=1)
                good = denom > 0
                if good.any():
                    stacked = response[top[good]] * w[good][:, :, None]
                    out[config][rows[good]] = stacked.sum(axis=1) / denom[good, None]
    return out


def masked_memory(x, present, y, y_present, full: dict, folds: np.ndarray, eligible: np.ndarray,
                  ids: np.ndarray, configs: list[tuple]) -> dict:
    """``knn_curve``'s masking: every candidate from the full atlas, then each fold's eligible
    candidates from the atlas without that fold's identities (every atlas field subset alike)."""
    from ..knowledge_baselines_v1 import string_knn as sk

    effects = predict_memory(x, present, y, y_present, full, configs)
    for fold in range(FOLDS):
        target = eligible & (folds == fold)
        masked = set(ids[target].tolist())
        train = sk.subset_atlas(full, masked)
        if masked & set(train["ids"].tolist()):
            raise AssertionError("a masked response survived in the memory atlas")
        part = predict_memory(x[target], present[target], y[target], y_present[target], train, configs)
        for config in configs:
            effects[config][target] = part[config]
    return effects


def distinct_cosine(queries: np.ndarray, effect: np.ndarray) -> np.ndarray:
    """``knn_det.effect_cosine_det`` for one query matrix: BLAS-free, shared effects tie exactly."""
    from . import knn_det

    return knn_det.effect_cosine_det((np.asarray(queries, dtype=np.float64),), effect, 0)


def summaries(queries_by_view: list, memory: np.ndarray, ced: np.ndarray) -> dict:
    """What every (lambda, tau) needs from one memory effect: both cosines, m.c and ||m||."""
    m_has = np.linalg.norm(memory, axis=1) > 0
    c_has = np.linalg.norm(ced, axis=1) > 0
    return {"cos_m": [distinct_cosine(q, memory) for q in queries_by_view],
            "m_dot_c": np.sum(unit_rows(memory) * unit_rows(ced), axis=1), "m_has": m_has, "c_has": c_has,
            "norm": np.linalg.norm(memory, axis=1)}


def combined_cosine(cos_m: np.ndarray, cos_c: np.ndarray, m_dot_c: np.ndarray, m_has: np.ndarray,
                    c_has: np.ndarray, lam: float) -> np.ndarray:
    """cos(q, unit(m) + lam unit(c)) from cos(q, m), cos(q, c) and unit(m).unit(c)."""
    if lam == 0.0:
        return cos_m
    numerator = cos_m * m_has[None, :] + lam * cos_c * c_has[None, :]
    norm_sq = m_has.astype(float) + lam * lam * c_has.astype(float) + 2.0 * lam * m_dot_c * (m_has & c_has)
    out = np.zeros_like(numerator)
    good = norm_sq > 1e-24
    out[:, good] = numerator[:, good] / np.sqrt(norm_sq[good])[None, :]
    return out


def candidate_reliability(norm: np.ndarray, tau_multiple: float) -> np.ndarray:
    """rho_c = n_c / sqrt(n_c^2 + tau^2), tau = multiple x median n_c over the scored pool."""
    norm = np.asarray(norm, dtype=np.float64)
    if tau_multiple == 0.0:
        return np.ones_like(norm)
    tau = tau_multiple * float(np.median(norm)) if norm.size else 0.0
    if not tau > 0:
        raise ValueError("median memory norm is zero: rho is undefined for tau > 0")
    return norm / np.sqrt(norm * norm + tau * tau)


def effect_scores(summary: dict, cos_c: list, lam: float, tau: float) -> list:
    rho = candidate_reliability(summary["norm"], tau)
    return [combined_cosine(summary["cos_m"][v], cos_c[v], summary["m_dot_c"], summary["m_has"],
                            summary["c_has"], lam) * rho[None, :] for v in range(len(cos_c))]


def select_first_best(candidates: list, value):
    """The first candidate with the largest value (ties go to the earlier, simpler one)."""
    best, best_value = None, -np.inf
    for candidate in candidates:
        v = value(candidate)
        if v > best_value:
            best, best_value = candidate, v
    return best


def inner_contexts(held: str) -> tuple:
    return tuple(name for name in HELD if name != held)


def inner_training(held: str, pseudo: str) -> tuple:
    return tuple(name for name in CONTEXTS if name not in (held, pseudo))


def load_without(loader, names, held: str) -> dict:
    """Load every named pack except ``held``; the held pack is never requested."""
    return {name: loader(name) for name in names if name != held}


def fused_rows(pack, eligible: np.ndarray, effect_cos: list) -> np.ndarray:
    """BU@20 rows of BASE + effect under the frozen FULL fusion."""
    from ..four_context_v1 import evaluate as ev
    from . import p0_strict as p0

    return p0.grade(pack, [ev.fuse(pack.base[v], effect_cos[v]) for v in (0, 1)], eligible)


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


def _fail(output: Path, name: str, gate: dict, message: str):
    _write_json(output / f"GATE_FAILED_{name}.json", gate)
    raise AssertionError(f"{message}: {gate}")


def fit_unit(pool: dict, training: tuple):
    """The unit-target arm of ``arms.fit_both`` (the same ``predictors.fit`` call), fitted alone."""
    from ..decision_consistent_effect_v1 import arms
    from ..four_context_v1 import predictors as pd

    unit_pool = arms.unit_target_pool(pool)
    return pd.fit(unit_pool["features"], unit_pool["responses"], unit_pool["present"], unit_pool["keys"], training)


def inner_ced(hn_packs: dict, training: tuple, pseudo: str):
    """``target_nested.masked_rows``'s masked unit CED for ``pseudo``, with its eligible set and folds."""
    from ..four_context_v1 import harness as hn
    from ..open_vocab_generalization_v1 import masking as mk
    from . import grouped_fit as gf

    pack = hn_packs[pseudo]
    ids = np.asarray(pack.ids, dtype=str)
    full = hn.training_pool(hn_packs, training)
    eligible = np.isin(ids, np.unique(gf.row_identities(full["keys"]))) & np.asarray(pack.present, dtype=bool)
    folds = mk.fold_assignment(ids)
    seen = fit_unit(full, training).effect(pack.features, pack.present)
    by_fold = []
    for fold in range(FOLDS):
        inside = eligible & (folds == fold)
        pool = mk.masked_training_pool(hn_packs, training, np.take(ids, np.flatnonzero(inside)))
        by_fold.append(fit_unit(pool, training).effect(pack.features, pack.present))
        print(f"{pseudo} CED fold {fold} fitted", flush=True)
    return mk._crossfit(seen, by_fold, eligible, folds), eligible, folds


def masked_reference(x, present, full, folds, eligible, ids, k):
    """``knn_curve``'s det4 effect at k, from ``knn_det.predict_det`` itself."""
    from ..knowledge_baselines_v1 import string_knn as sk
    from . import knn_det

    effect = knn_det.predict_det(x, present, full, k, "raw")
    for fold in range(FOLDS):
        target = eligible & (folds == fold)
        effect[target] = knn_det.predict_det(x[target], present[target],
                                             sk.subset_atlas(full, set(ids[target].tolist())), k, "raw")
    return effect


def atlas_gate(full: dict, packs: dict, training: tuple) -> bool:
    from ..knowledge_baselines_v1 import string_knn as sk

    frozen = sk.atlas(packs, training, set())
    return all(np.array_equal(full[key], frozen[key]) for key in frozen)


# ----------------------------------------------------------------------------- stages

def stage_inner(args):
    from ..four_context_v1 import evaluate as ev
    from ..four_context_v1 import harness as hn
    from ..knowledge_baselines_v1 import string_knn as sk
    from . import p0_strict as p0

    held = args.held
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name in (f"rows_inner_{held}.npz", f"selection_{held}.json"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    prereg = _check_prereg(args)
    # The held context's pack is never loaded, so nothing below can read it.
    hn_packs = load_without(lambda n: hn.load_pack(n, args.packs), CONTEXTS, held)
    sk_packs = load_without(lambda n: sk.load_pack(Path(args.packs) / f"{n}.npz", n in HELD), CONTEXTS, held)
    configs = memory_configs()
    rows, labels, records, cache = {}, {}, {}, {}
    for pseudo in inner_contexts(held):
        training = inner_training(held, pseudo)
        pack = hn_packs[pseudo]
        ids = np.asarray(pack.ids, dtype=str)
        if not np.array_equal(ids, sk_packs[pseudo].ids):
            raise AssertionError(f"{pseudo}: harness and kNN packs on different candidate axes")
        ced, eligible, folds = inner_ced(hn_packs, training, pseudo)
        ced_cos_frozen = [ev.effect_cosine(pack.query_responses, ced, v) for v in (0, 1)]
        ced_rows = fused_rows(pack, eligible, ced_cos_frozen)
        base_rows = p0.grade(pack, pack.base, eligible)
        with np.load(Path(args.nested) / f"rows_{held}_{pseudo}.npz", allow_pickle=False) as store:
            gate = {"ced_rows_max_abs_error": float(np.abs(ced_rows - store["FULL|unit"]).max()),
                    "base_rows_max_abs_error": float(np.abs(base_rows - store["BASE"]).max()),
                    "query_order_matches": bool(np.array_equal(store["query_gene"].astype(str),
                                                               p0.query_labels(pack)))}
        full = atlas_with_reliability(sk_packs, training, set())
        gate["atlas_equals_frozen"] = atlas_gate(full, sk_packs, training)
        x, x_present = sk.string_unit(sk_packs[pseudo].features)
        y, y_present = mapkg_unit(sk_packs[pseudo].features)
        frozen_effects = masked_memory(x, x_present, y, y_present, full, folds, eligible, ids,
                                       [knn_equivalent(k) for k in FROZEN_KS])
        for k in GATE_KS:
            reference = masked_reference(x, x_present, full, folds, eligible, ids, k)
            gate[f"memory_equals_predict_det_k{k}"] = bool(np.array_equal(frozen_effects[knn_equivalent(k)],
                                                                          reference))
        if not (gate["ced_rows_max_abs_error"] <= ROW_TOLERANCE and gate["base_rows_max_abs_error"] <= ROW_TOLERANCE
                and gate["query_order_matches"] and gate["atlas_equals_frozen"]
                and all(gate[f"memory_equals_predict_det_k{k}"] for k in GATE_KS)):
            _fail(output, f"inner_{held}_{pseudo}", gate, f"{held}/{pseudo}: inner gates failed")

        queries = [np.asarray(pack.query_responses[v], dtype=np.float64) for v in (0, 1)]
        cos_c = [distinct_cosine(queries[v], ced) for v in (0, 1)]
        block = {"BASE": base_rows, "CED": ced_rows}
        for k in FROZEN_KS:
            effect = frozen_effects[knn_equivalent(k)]
            block[knn_key(k)] = fused_rows(pack, eligible, [distinct_cosine(queries[v], effect) for v in (0, 1)])
        del frozen_effects
        summary = {}
        for part in chunks(configs, CONFIG_CHUNK):
            effects = masked_memory(x, x_present, y, y_present, full, folds, eligible, ids, part)
            for config in part:
                summary[config] = summaries(queries, effects.pop(config), ced)
                block[config_key(config)] = fused_rows(pack, eligible,
                                                       effect_scores(summary[config], cos_c, 0.0, 0.0))
            print(f"{held}/{pseudo}: {len(summary)}/{len(configs)} memory configurations graded", flush=True)
        gate["knn_equivalent_rows_vs_knn_rows"] = max(
            float(np.abs(block[config_key(knn_equivalent(K))] - block[knn_key(K)]).max()) for K in GRID_K)
        if gate["knn_equivalent_rows_vs_knn_rows"] != 0.0:
            _fail(output, f"inner_{held}_{pseudo}", gate, f"{held}/{pseudo}: kNN-equivalent rows differ")
        rows[pseudo] = block
        labels[pseudo] = p0.query_labels(pack)
        cache[pseudo] = {"summary": summary, "cos_c": cos_c, "pack": pack, "eligible": eligible}
        records[pseudo] = {"training": list(training), "eligible": int(eligible.sum()), "pool": int(ids.size),
                           "queries": int(np.asarray(pack.self_positions).size), "gate": gate,
                           "atlas_genes": int(full["ids"].size),
                           "atlas_rel_median": float(np.median(full["rel"])),
                           "atlas_mapkg_present": int(full["y_present"].sum())}

    def graded(pseudo, config, lam, tau):
        key = config_key(config, lam, tau)
        if key not in rows[pseudo]:
            c = cache[pseudo]
            rows[pseudo][key] = fused_rows(c["pack"], c["eligible"],
                                           effect_scores(c["summary"][config], c["cos_c"], lam, tau))
        return rows[pseudo][key]

    def pooled(sets, fetch):
        return float(np.median(np.concatenate([fetch(s) for s in sets])))

    p1, p2 = inner_contexts(held)
    selections = {}
    for name, sets in (("on_" + p2, (p2,)), ("on_" + p1, (p1,)), ("on_both", (p1, p2))):
        stage1 = select_first_best(configs, lambda c: pooled(sets, lambda s: rows[s][config_key(c)]))
        stage2_values = {lam: pooled(sets, lambda s: graded(s, stage1, lam, 0.0)) for lam in GRID_LAMBDA}
        stage2 = select_first_best(list(GRID_LAMBDA), stage2_values.get)
        stage3_values = {tau: pooled(sets, lambda s: graded(s, stage1, stage2, tau)) for tau in GRID_TAU}
        stage3 = select_first_best(list(GRID_TAU), stage3_values.get)
        knn_values = {k: pooled(sets, lambda s: rows[s][knn_key(k)]) for k in FROZEN_KS}
        knn_star = select_first_best(list(FROZEN_KS), knn_values.get)
        for s in (p1, p2):          # the selected configuration graded on both pseudo contexts
            graded(s, stage1, stage2, stage3)
        selections[name] = {"sets": list(sets), "memory": list(stage1), "lambda": stage2, "tau": stage3,
                            "key": config_key(stage1, stage2, stage3), "knn_star": knn_star,
                            "stage2_medians": {str(k): v for k, v in stage2_values.items()},
                            "stage3_medians": {str(k): v for k, v in stage3_values.items()},
                            "knn_medians": {str(k): v for k, v in knn_values.items()}}
    with (output / f"rows_inner_{held}.npz").open("xb") as stream:
        np.savez(stream, **{f"{p}|{k}": v for p in rows for k, v in rows[p].items()},
                 **{f"{p}|query_gene": labels[p] for p in labels})
    _write_json(output / f"selection_{held}.json",
                {"held": held, "prereg_sha256": prereg, "inner": records, "selections": selections,
                 "stage1_medians": {p: {config_key(c): float(np.median(rows[p][config_key(c)])) for c in configs}
                                    for p in rows},
                 "packs_loaded": sorted(hn_packs), "runtime": _runtime()})
    print(json.dumps({k: {f: v[f] for f in ("key", "knn_star")} for k, v in selections.items()}, indent=1),
          flush=True)


def gate_from_files(output: Path) -> dict:
    """The cross-selected inner gate, computed from the selection and inner row files alone."""
    from ..decision_consistent_effect_v1 import stats as st

    differences, labels, per_set = [], [], {}
    for held in HELD:
        selection = json.loads((output / f"selection_{held}.json").read_text())["selections"]
        with np.load(output / f"rows_inner_{held}.npz", allow_pickle=False) as store:
            rows = {key: store[key] for key in store.files}
        p1, p2 = inner_contexts(held)
        for target, chosen_on in ((p1, "on_" + p2), (p2, "on_" + p1)):
            pick = selection[chosen_on]
            value = rows[f"{target}|{pick['key']}"] - rows[f"{target}|{knn_key(pick['knn_star'])}"]
            differences.append(value)
            labels.append(np.char.add(f"{target}|", rows[f"{target}|query_gene"].astype(str)))
            per_set[f"{held}/{target}"] = {"selected_on": chosen_on, "v2": pick["key"], "knn_star": pick["knn_star"],
                                           "median_v2_minus_knn_star": float(np.median(value)),
                                           "rows": int(value.size)}
    pooled = st.cluster_bootstrap_labels(np.concatenate(differences), np.concatenate(labels))
    positive = sum(1 for v in per_set.values() if v["median_v2_minus_knn_star"] > 0)
    passes = bool(pooled["median"] > 0 and pooled["median_ci95"][0] > 0 and positive >= MIN_POSITIVE_SETS)
    return {"pooled": pooled, "per_set": per_set, "positive_sets": positive, "passes": passes}


def inner_file_hashes(output: Path) -> dict:
    names = ["inner_gate.json"] + [f"selection_{h}.json" for h in HELD] + [f"rows_inner_{h}.npz" for h in HELD]
    return {name: _sha256(output / name) for name in names}


def verify_gate(output: Path, prereg: str) -> dict:
    """Open the outer contexts only for a passed gate that the current inner files reproduce.

    A stale, edited or foreign ``inner_gate.json`` (another prereg, other selection or row files)
    is refused, so the gate stays the control the prereg relies on.
    """
    record = json.loads((output / "inner_gate.json").read_text())
    if not record.get("passes"):
        raise PermissionError("the inner gate did not pass; the outer contexts stay unread")
    if record.get("prereg_sha256") != prereg:
        raise PermissionError("the inner gate was recorded under another preregistration")
    again = gate_from_files(output)
    same = (again["passes"] and again["positive_sets"] == record["positive_sets"]
            and again["per_set"] == record["per_set"]
            and again["pooled"]["median"] == record["pooled"]["median"]
            and list(again["pooled"]["median_ci95"]) == list(record["pooled"]["median_ci95"]))
    if not same:
        raise PermissionError("the inner gate record is not reproduced by the current inner files")
    return inner_file_hashes(output)


def module_hashes() -> dict:
    """sha256 of every gene_open_inverse module loaded in this process."""
    import sys

    out = {}
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if name.startswith("gene_open_inverse") and path:
            out[name] = _sha256(Path(path))
    return out


def stage_gate(args):
    output = Path(args.output_dir)
    if (output / "inner_gate.json").exists():
        raise FileExistsError(output / "inner_gate.json")
    prereg = _check_prereg(args)
    gate = gate_from_files(output)
    record = {"prereg_sha256": prereg, **gate,
              "rule": "pooled median > 0 and CI lower > 0 (clusters p|query gene), positive in >= 4 of 6 sets",
              "runtime": _runtime()}
    _write_json(output / "inner_gate.json", record)
    print(json.dumps({k: record[k] for k in ("per_set", "positive_sets", "passes")}, indent=1))
    print("pooled v2 - kNN*:", gate["pooled"]["median"], gate["pooled"]["median_ci95"])


def stage_outer(args):
    from ..four_context_v1 import evaluate as ev
    from ..four_context_v1 import harness as hn
    from ..open_vocab_generalization_v1 import masking as mk
    from ..knowledge_baselines_v1 import string_knn as sk
    from . import p0_strict as p0
    from . import programme_targets as pt
    from . import utility_sensitivity as us

    held = args.held
    output = Path(args.output_dir)
    if not json.loads((output / "inner_gate.json").read_text())["passes"]:
        raise PermissionError("the inner gate did not pass; the outer contexts stay unread")
    target_file = output / f"rows_outer_{held}.npz"
    if target_file.exists():
        raise FileExistsError(target_file)
    prereg = _check_prereg(args)
    inner_hashes = verify_gate(output, prereg)
    pick = json.loads((output / f"selection_{held}.json").read_text())["selections"]["on_both"]
    memory = parse_memory(pick["memory"])
    lam, tau = float(pick["lambda"]), float(pick["tau"])
    if config_key(memory, lam, tau) != pick["key"]:
        raise AssertionError("the selection record does not round-trip")

    pack = hn.load_pack(held, args.packs)
    ids = np.asarray(pack.ids, dtype=str)
    with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
        eligible = store["eligible"].astype(bool)
        folds = store["folds"].astype(np.int64)
        ced = store["unit_cross"]
    if not np.array_equal(folds, mk.fold_assignment(ids)):
        raise AssertionError(f"{held}: C-018 folds are not the published masking folds")
    training = tuple(name for name in CONTEXTS if name != held)
    sk_packs = {name: sk.load_pack(Path(args.packs) / f"{name}.npz", name in HELD) for name in CONTEXTS}
    if not np.array_equal(ids, sk_packs[held].ids):
        raise AssertionError(f"{held}: harness and kNN packs on different candidate axes")
    full = atlas_with_reliability(sk_packs, training, set())
    x, x_present = sk.string_unit(sk_packs[held].features)
    y, y_present = mapkg_unit(sk_packs[held].features)
    ablations = {"selected": (memory, lam, tau),
                 "eta0": ((memory[0], memory[1], 0.0, memory[3]), lam, tau),
                 "q0": ((memory[0], memory[1], memory[2], 0), lam, tau),
                 "linear": ((memory[0], "LINEAR", memory[2], memory[3]), lam, tau),
                 "lambda0": (memory, 0.0, tau), "tau0": (memory, lam, 0.0)}
    configs = list(dict.fromkeys([knn_equivalent(k) for k in FROZEN_KS] + [s[0] for s in ablations.values()]))
    effects = masked_memory(x, x_present, y, y_present, full, folds, eligible, ids, configs)

    det4_hashes = json.loads((Path(args.det4) / "knn_curve.json").read_text())["effect_sha256"]
    gates = {"prereg_sha256": prereg, "atlas_equals_frozen": atlas_gate(full, sk_packs, training),
             "knn_effect_hash_matches_det4": {str(k): _array_sha256(effects[knn_equivalent(k)])
                                              == det4_hashes[f"{held}|raw|{k}"] for k in FROZEN_KS}}

    responses = [np.asarray(pack.responses[v], dtype=np.float64) for v in (0, 1)]
    self_positions = np.asarray(pack.self_positions, dtype=np.int64)
    atlas_responses = np.asarray(full["response_raw"], dtype=np.float64)   # = us.training_atlas(held)
    axis = us.common_axis(atlas_responses)
    gene_u = [us.gene_utilities(responses[1 - v][self_positions], responses[1 - v], axis, atlas_responses)
              for v in (0, 1)]
    gates["gene_U0_vs_pack_utility"] = max(float(np.abs(gene_u[v]["U0"] - pack.utility[v]).max()) for v in (0, 1))
    utilities = {"U0": [pack.utility[0], pack.utility[1]], "U1": [gene_u[v]["U1"] for v in (0, 1)]}
    queries = [np.asarray(pack.query_responses[v], dtype=np.float64) for v in (0, 1)]

    p16 = Path(args.p16)
    with np.load(p16 / "targets.npz", allow_pickle=False) as store:
        vectors = np.asarray(store["vectors"], dtype=np.float64)
        set_labels, signs = store["labels"].astype(str), store["signs"]
        genes = store["genes"].astype(str)
    with np.load(p16 / f"base_{held}.npz", allow_pickle=False) as store:
        if not np.array_equal(store["ids"].astype(str), ids):
            raise AssertionError(f"{held}: programme base on another candidate axis")
        base_p = [store[f"base_{PROGRAMME_SCALE}_{v}"] for v in (0, 1)]
    own = pt.own_columns(ids, genes)
    atlas_own = pt.own_columns(np.asarray(full["ids"], dtype=str), genes)
    utility_p = [us.programme_utilities(vectors, responses[1 - v], own, axis, atlas_responses, atlas_own)["U0"]
                 for v in (0, 1)]
    nobody = np.full(vectors.shape[0], -1, dtype=np.int64)
    targets_p = np.stack([vectors, vectors])

    def gene_rows(scores):
        return {u: pt.grade_views(scores, utility, ids, eligible, self_positions) for u, utility in utilities.items()}

    def programme_rows(scores):
        return pt.grade_views(scores, utility_p, ids, eligible, nobody)

    rows = {}
    ced_cos = [ev.effect_cosine(pack.query_responses, ced, v) for v in (0, 1)]
    ced_cos_p = [ev.effect_cosine(targets_p, ced, v) for v in (0, 1)]
    comparators = {"BASE": ([pack.base[v] for v in (0, 1)], base_p),
                   "CED": ([ev.fuse(pack.base[v], ced_cos[v]) for v in (0, 1)],
                           [ev.fuse(base_p[v], ced_cos_p[v]) for v in (0, 1)])}
    for k in FROZEN_KS:
        effect = effects[knn_equivalent(k)]
        cos_gene = [distinct_cosine(queries[v], effect) for v in (0, 1)]
        cos_prog = distinct_cosine(vectors, effect)
        comparators[knn_key(k)] = ([ev.fuse(pack.base[v], cos_gene[v]) for v in (0, 1)],
                                   [ev.fuse(base_p[v], cos_prog) for v in (0, 1)])
    for name, (gene_scores, programme_scores) in comparators.items():
        for u, value in gene_rows(gene_scores).items():
            rows[f"gene|{u}|{name}"] = value
        rows[f"programme|U0|{name}"] = programme_rows(programme_scores)

    with np.load(Path(args.det4) / f"rows_{held}.npz", allow_pickle=False) as store:
        det4 = {key: store[key] for key in store.files}
    with np.load(p16 / f"rows_{held}.npz", allow_pickle=False) as store:
        p16_rows = {key: store[key] for key in store.files}
    frozen_gene = {"BASE": "BASE", "CED": "CED|FULL", **{knn_key(k): f"KNN|raw|{k}|FULL" for k in FROZEN_KS}}
    frozen_prog = {"BASE": f"BASE|s{PROGRAMME_SCALE}", "CED": f"CED|FULL|s{PROGRAMME_SCALE}",
                   **{knn_key(k): f"KNN|{k}|FULL|s{PROGRAMME_SCALE}" for k in FROZEN_KS}}
    gates["gene_rows_vs_det4"] = {n: float(np.abs(rows[f"gene|U0|{n}"] - det4[key]).max())
                                  for n, key in frozen_gene.items()}
    gates["programme_rows_vs_p16"] = {n: float(np.abs(rows[f"programme|U0|{n}"] - p16_rows[key]).max())
                                      for n, key in frozen_prog.items()}
    gates["query_order_matches_det4"] = bool(np.array_equal(det4["query_gene"].astype(str), p0.query_labels(pack)))
    with np.load(Path(args.us) / f"rows_gene_{held}.npz", allow_pickle=False) as store:
        saved_u1 = {key: store[key] for key in store.files if key.startswith("U1|")}
    frozen_u1 = {"BASE": "U1|BASE", "CED": "U1|CED|FULL",
                 **{knn_key(k): f"U1|KNN{k}|FULL" for k in US_KS}}
    gates["gene_U1_rows_vs_utility_sensitivity"] = {n: float(np.abs(rows[f"gene|U1|{n}"] - saved_u1[key]).max())
                                                    for n, key in frozen_u1.items()}
    gates["passes"] = bool(gates["atlas_equals_frozen"] and all(gates["knn_effect_hash_matches_det4"].values())
                           and gates["query_order_matches_det4"]
                           and gates["gene_U0_vs_pack_utility"] <= ROW_TOLERANCE
                           and max(gates["gene_rows_vs_det4"].values()) <= ROW_TOLERANCE
                           and max(gates["programme_rows_vs_p16"].values()) <= ROW_TOLERANCE
                           and max(gates["gene_U1_rows_vs_utility_sensitivity"].values()) <= ROW_TOLERANCE)
    if not gates["passes"]:
        _fail(output, f"outer_{held}", gates, f"{held}: outer equivalence gates failed")

    cos_c = [distinct_cosine(queries[v], ced) for v in (0, 1)]
    cos_c_p = [distinct_cosine(vectors, ced)] * 2
    for name, (config, a_lam, a_tau) in ablations.items():
        scores = effect_scores(summaries(queries, effects[config], ced), cos_c, a_lam, a_tau)
        for u, value in gene_rows([ev.fuse(pack.base[v], scores[v]) for v in (0, 1)]).items():
            rows[f"gene|{u}|{name}"] = value
        scores_p = effect_scores(summaries([vectors, vectors], effects[config], ced), cos_c_p, a_lam, a_tau)
        rows[f"programme|U0|{name}"] = programme_rows([ev.fuse(base_p[v], scores_p[v]) for v in (0, 1)])
    with target_file.open("xb") as stream:
        np.savez(stream, query_gene=p0.query_labels(pack), set=np.concatenate([set_labels, set_labels]),
                 sign=np.concatenate([signs, signs]), **rows)
    _write_json(output / f"outer_{held}.json",
                {"held": held, "selected": pick,
                 "ablations": {k: [list(v[0]), v[1], v[2]] for k, v in ablations.items()},
                 "gates": gates, "inner_file_sha256": inner_hashes, "module_sha256": module_hashes(),
                 "medians": {k: float(np.median(v)) for k, v in rows.items()}, "runtime": _runtime()})
    print(held, json.dumps({k: round(float(np.median(v)), 4) for k, v in rows.items()}), flush=True)


def stage_summarize(args):
    from ..decision_consistent_effect_v1 import stats as st

    output = Path(args.output_dir)
    if (output / "summary.json").exists():
        raise FileExistsError(output / "summary.json")
    prereg = _check_prereg(args)
    loaded = {}
    for held in HELD:
        with np.load(output / f"rows_outer_{held}.npz", allow_pickle=False) as store:
            loaded[held] = {key: store[key] for key in store.files}
    cluster = {"gene": np.concatenate([loaded[h]["query_gene"].astype(str) for h in HELD]),
               "programme": np.concatenate([loaded[h]["set"].astype(str) for h in HELD])}
    context = {"gene": np.concatenate([np.full(loaded[h]["query_gene"].size, h) for h in HELD]),
               "programme": np.concatenate([np.full(loaded[h]["set"].size, h) for h in HELD])}

    def pooled(key):
        return np.concatenate([loaded[h][key] for h in HELD])

    def stat(values, kind):
        r = st.cluster_bootstrap_labels(values, cluster[kind])
        return {"median": r["median"], "median_ci95": r["median_ci95"],
                "by_context_median": {h: float(np.median(values[context[kind] == h])) for h in HELD}}

    contrasts = {}
    for kind, utilities in (("gene", ("U0", "U1")), ("programme", ("U0",))):
        for u in utilities:
            v2 = pooled(f"{kind}|{u}|selected")
            for k in FROZEN_KS:
                contrasts[f"{kind}|{u}|v2 - KNN{k}"] = stat(v2 - pooled(f"{kind}|{u}|{knn_key(k)}"), kind)
            contrasts[f"{kind}|{u}|v2 - CED"] = stat(v2 - pooled(f"{kind}|{u}|CED"), kind)
            contrasts[f"{kind}|{u}|v2 - BASE"] = stat(v2 - pooled(f"{kind}|{u}|BASE"), kind)
            for ablation in ("eta0", "q0", "linear", "lambda0", "tau0"):
                contrasts[f"{kind}|{u}|v2 - v2[{ablation}]"] = stat(v2 - pooled(f"{kind}|{u}|{ablation}"), kind)
    levels = {key: float(np.median(pooled(key))) for key in loaded[HELD[0]]
              if key.startswith(("gene|", "programme|"))}
    lows = {k: contrasts[f"gene|U0|v2 - KNN{k}"]["median_ci95"][0] for k in FROZEN_KS}
    knn_star = {h: json.loads((output / f"selection_{h}.json").read_text())["selections"]["on_both"]["knn_star"]
                for h in HELD}
    nested = np.concatenate([loaded[h]["gene|U0|selected"] - loaded[h][f"gene|U0|{knn_key(knn_star[h])}"]
                             for h in HELD])
    nested_stat = stat(nested, "gene")
    if min(lows.values()) > 0:
        reading = "V1: beats STRING-kNN at every neighbourhood size on single-gene targets"
    elif nested_stat["median_ci95"][0] > 0:
        reading = "V2: beats the inner-selected kNN* only; report the curve with its weakest point"
    else:
        reading = "V3: C2 wording stays; v2 is a development negative"
    summary = {"status": "EFFECT_V2 outer evaluation", "prereg_sha256": prereg, "reading": reading,
               "ci_lower_by_k": lows, "nested_v2_minus_knn_star": nested_stat, "knn_star_by_context": knn_star,
               "contrasts": contrasts, "levels": levels, "runtime": _runtime()}
    _write_json(output / "summary.json", summary)
    print(reading)
    for key, value in contrasts.items():
        low, high = value["median_ci95"]
        print(f"{key}: {value['median']:+.4f} [{low:+.4f}, {high:+.4f}]",
              {h: round(v, 4) for h, v in value["by_context_median"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("inner", "gate", "outer", "summarize"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prereg", required=True)
    parser.add_argument("--prereg-sha256", required=True)
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--packs")
    parser.add_argument("--nested")
    parser.add_argument("--c018")
    parser.add_argument("--det4")
    parser.add_argument("--p16")
    parser.add_argument("--us", help="UTILITY_SENSITIVITY_V1 run directory (U1 comparator gate)")
    args = parser.parse_args()
    needs = {"inner": ("held", "packs", "nested"), "outer": ("held", "packs", "c018", "det4", "p16", "us")}
    missing = [n for n in needs.get(args.stage, ()) if not getattr(args, n)]
    if missing:
        parser.error(f"--stage {args.stage} needs {missing}")
    {"inner": stage_inner, "gate": stage_gate, "outer": stage_outer, "summarize": stage_summarize}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
