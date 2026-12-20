#!/usr/bin/env python3
"""P1-6: programme targets that no library member produces.

Preregistration: ``Paper/notes/P1-6_PROGRAMME_TARGETS_PREREG_2026-11-11.md`` (preregistered before the run).

Stages, in order:
    registry   Hallmark sets on G_4, the K562-only inclusion rule. Reads the K562 pack and only
               the identity lists of the held-context packs.
    base       the locked base scorer on programme goals; gate G1 first (real queries must
               reproduce the cached base scores).
    run        per held context: CED, kNN, MEASURED and MEMBER arms, fusion and BU@20 grading;
               gates G2 (grade path), G3 (effects) and G4 (utility path) first.
    summarize  the preregistered contrasts, query clusters = Hallmark sets.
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
ANCHOR = "K562"
GMT_SHA256 = "f22066af72e215ccb7b89d88e492c07e1eef17534c2ca7b0f9902cfecbbdd8e9"
MIN_COVERED = 15            # VCDesign-RSI goal_registry.yaml, frozen 2026-10-29
MIN_SPLIT_HALF = 0.3        # same source
GENERIC_MAX = 0.7           # same source
MIN_INCLUDED_SETS = 10      # outcome R0 of the preregistration
SCALES = (0.5, 1.0, 2.0)    # multiples of the median query-response norm; 1.0 is primary
KS = (1, 5, 10, 20, 50, 100, 200)
PRIMARY_K = 20
SIGNS = (1, -1)
BASE_TOLERANCE = 1e-4       # base_seeds.REPRODUCTION_TOLERANCE
UTILITY_TOLERANCE = 1e-12


# ----------------------------------------------------------------------------- pure functions

def parse_gmt(path: Path) -> dict[str, list[str]]:
    """Plain GMT: name, description, then gene symbols, tab separated."""
    sets: dict[str, list[str]] = {}
    for line in Path(path).read_text().splitlines():
        fields = line.rstrip("\n").split("\t")
        if len(fields) < 3 or not fields[0]:
            continue
        if fields[0] in sets:
            raise ValueError(f"duplicate gene set {fields[0]}")
        sets[fields[0]] = [g for g in fields[2:] if g]
    return sets


def own_columns(ids: np.ndarray, genes: np.ndarray) -> np.ndarray:
    """Position of each candidate's own gene on the readout axis, or -1."""
    index = {name: position for position, name in enumerate(np.asarray(genes, dtype=str).tolist())}
    return np.asarray([index.get(name, -1) for name in np.asarray(ids, dtype=str).tolist()], dtype=np.int64)


def programme_vector(members, genes: np.ndarray) -> np.ndarray:
    """Equal-weight unit vector on the covered genes of one set."""
    covered = np.isin(np.asarray(genes, dtype=str), np.asarray(list(members), dtype=str))
    vector = covered.astype(np.float64)
    count = int(covered.sum())
    return vector / np.sqrt(count) if count else vector


def own_removed_cosine(targets: np.ndarray, responses: np.ndarray, own: np.ndarray) -> np.ndarray:
    """cos(t without c's own gene, r_c without c's own gene), [targets, candidates].

    A candidate with own = -1 has nothing removed. Zero where either reduced vector is zero.
    """
    targets = np.asarray(targets, dtype=np.float64)
    responses = np.asarray(responses, dtype=np.float64)
    own = np.asarray(own, dtype=np.int64)
    dot = targets @ responses.T
    target_sq = np.broadcast_to(np.sum(targets * targets, axis=1)[:, None], dot.shape).copy()
    response_sq = np.broadcast_to(np.sum(responses * responses, axis=1)[None, :], dot.shape).copy()
    has = np.flatnonzero(own >= 0)
    if has.size:
        t_own = targets[:, own[has]]                                   # [T, has]
        r_own = responses[has, own[has]]                               # [has]
        dot[:, has] -= t_own * r_own[None, :]
        target_sq[:, has] -= t_own * t_own
        response_sq[:, has] -= (r_own * r_own)[None, :]
    denominator = np.sqrt(np.maximum(target_sq, 0.0) * np.maximum(response_sq, 0.0))
    out = np.zeros_like(dot)
    good = denominator > 0
    out[good] = dot[good] / denominator[good]
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import rankdata
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denominator = np.sqrt(np.sum(ra * ra) * np.sum(rb * rb))
    return float(np.sum(ra * rb) / denominator) if denominator > 0 else float("nan")


def inclusion_statistics(vector: np.ndarray, responses: np.ndarray, own: np.ndarray) -> dict:
    """Split-half reliability and generic share of one programme over one candidate set.

    ``responses`` is [2, candidates, genes]. U_v uses the half 1 - v, as the graded utility does;
    the common axis of view v is the mean response of these candidates in that same half.
    """
    utility = [own_removed_cosine(vector[None], responses[1 - v], own)[0] for v in (0, 1)]
    common = [own_removed_cosine(responses[1 - v].mean(axis=0)[None], responses[1 - v], own)[0] for v in (0, 1)]
    generic = [abs(spearman(utility[v], common[v])) for v in (0, 1)]
    return {"split_half_spearman": spearman(utility[0], utility[1]),
            "generic_abs_spearman": float(np.mean(generic)), "generic_by_view": generic}


def build_registry(sets: dict, genes: np.ndarray, k562_ids: np.ndarray, k562_responses: np.ndarray,
                   library: set) -> dict:
    """The preregistered K562-only inclusion rule; nothing from a held context but its id list."""
    genes = np.asarray(genes, dtype=str)
    k562_ids = np.asarray(k562_ids, dtype=str)
    own = own_columns(k562_ids, genes)
    in_library = np.isin(k562_ids, np.asarray(sorted(library), dtype=str))
    entries = {}
    for name in sorted(sets):
        vector = programme_vector(sets[name], genes)
        covered = int(np.count_nonzero(vector))
        entry = {"set_size": len(sets[name]), "covered": covered}
        if covered >= MIN_COVERED:
            entry["primary"] = inclusion_statistics(vector, k562_responses[:, in_library], own[in_library])
            entry["descriptive_all_k562"] = inclusion_statistics(vector, k562_responses, own)
            entry["included"] = bool(entry["primary"]["split_half_spearman"] >= MIN_SPLIT_HALF
                                     and entry["primary"]["generic_abs_spearman"] < GENERIC_MAX)
        else:
            entry["included"] = False
        entries[name] = entry
    included = [name for name in sorted(entries) if entries[name]["included"]]
    return {"sets": entries, "included": included, "k562_candidates_primary": int(in_library.sum()),
            "k562_candidates_all": int(k562_ids.size),
            "rule": {"min_covered": MIN_COVERED, "min_split_half_spearman": MIN_SPLIT_HALF,
                     "generic_max_abs_spearman": GENERIC_MAX, "source": "VCDesign-RSI goal_registry.yaml"}}


def target_matrix(sets: dict, names: list, genes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both signs of every named set, in the order (set 1 +, set 1 -, set 2 +, ...)."""
    vectors, labels, signs = [], [], []
    for name in names:
        vector = programme_vector(sets[name], genes)
        for sign in SIGNS:
            vectors.append(sign * vector)
            labels.append(name)
            signs.append(sign)
    return np.asarray(vectors), np.asarray(labels, dtype=str), np.asarray(signs, dtype=np.int64)


def membership(sets: dict, labels: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """MEMBER heuristic: 1 if the candidate's gene is in the target's set (full set, not only G_4)."""
    ids = np.asarray(ids, dtype=str)
    return np.stack([np.isin(ids, np.asarray(sets[name], dtype=str)).astype(np.float64) for name in labels])


def grade_views(scores: list, utility: list, ids: np.ndarray, eligible: np.ndarray,
                self_positions: np.ndarray) -> np.ndarray:
    """``p0_strict.grade`` with the utility passed in: BU@20 per row, both views concatenated."""
    from ..evaluation_contract_v1 import metrics as mt

    columns = np.flatnonzero(eligible)
    remap = {int(position): index for index, position in enumerate(columns.tolist())}
    inside = np.asarray([remap.get(int(value), -1) for value in self_positions], dtype=np.int64)
    stratum_ids = np.take(np.asarray(ids, dtype=str), columns)
    per_view = []
    for view in (0, 1):
        block = mt.row_metrics(np.asarray(scores[view])[:, columns], np.asarray(utility[view])[:, columns],
                               stratum_ids, inside)
        per_view.append(block["BU@20"])
    return np.concatenate(per_view)


# ----------------------------------------------------------------------------- io helpers

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=float)
        stream.write("\n")


def library_ids(packs_dir: Path, names) -> set:
    """Identity lists only. No response, base score or utility of these packs is read."""
    out = set()
    for name in names:
        with np.load(Path(packs_dir) / f"{name}.npz", allow_pickle=False) as store:
            out |= set(store["ids"].astype(str).tolist())
    return out


def _runtime() -> dict:
    return {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "numpy": np.__version__}


# ----------------------------------------------------------------------------- stages

def stage_registry(args):
    from ..four_context_v1 import harness as hn

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "registry.json").exists():
        raise FileExistsError(output / "registry.json")
    observed = _sha256(Path(args.gmt))
    if observed != GMT_SHA256:
        raise AssertionError(f"Hallmark GMT hash {observed} is not the preregistered file")
    if args.prereg_sha256:
        recorded = Path(args.prereg_sha256).read_text().split()[0]
        if _sha256(Path(args.prereg)) != recorded:
            raise AssertionError("the preregistration differs from its recorded hash")
    sets = parse_gmt(Path(args.gmt))
    genes = np.asarray([str(v) for v in np.load(args.genes, allow_pickle=True)])
    k562 = hn.load_pack(ANCHOR, args.packs)
    registry = build_registry(sets, genes, k562.ids, k562.responses, library_ids(Path(args.packs), HELD))
    vectors, labels, signs = target_matrix(sets, registry["included"], genes)
    with (output / "targets.npz").open("xb") as stream:
        np.savez(stream, vectors=vectors, labels=labels, signs=signs, genes=genes)
    registry.update({"gmt": str(args.gmt), "gmt_sha256": observed, "genes": int(genes.size),
                     "targets": int(labels.size), "sets_total": len(sets),
                     "outcome_R0_fewer_than_min_sets": len(registry["included"]) < MIN_INCLUDED_SETS,
                     "runtime": _runtime()})
    _write_json(output / "registry.json", registry)
    print(json.dumps({"included": registry["included"], "n_included": len(registry["included"]),
                      "R0": registry["outcome_R0_fewer_than_min_sets"]}, indent=1))


def base_scores(model, assets, ids, sources: np.ndarray, goals: np.ndarray, bridge: dict, device,
                batch: int = 64) -> np.ndarray:
    """``harness.pack_context``'s scoring loop with arbitrary source and goal rows."""
    import torch

    from ..candidate_effect_distillation_v1 import contract as ced
    from ..external_context_v1.transfer import external_capabilities
    from ..four_context_v1 import harness as hn

    capabilities, present_by_name, _ = external_capabilities(assets, np.asarray(ids, dtype=str))
    descriptors = {name: torch.from_numpy(capabilities[name]).to(device) for name in ced.PRIMARY_MODALITIES}
    masks = {name: torch.from_numpy(present_by_name[name]).to(device) for name in ced.PRIMARY_MODALITIES}
    with torch.no_grad():
        encoding = model.encode_candidates(descriptors, masks)
        source = torch.from_numpy(hn.embed(sources, bridge)).to(device)
        goal = torch.from_numpy(hn.embed(goals, bridge)).to(device)
        rows = []
        for start in range(0, source.shape[0], batch):
            stop = start + batch
            rows.append(model.score_embeddings(model.encode_query(source[start:stop], goal[start:stop]),
                                               encoding).float().cpu())
    return torch.cat(rows).numpy().astype(np.float64)


def stage_base(args):
    import torch

    from ..final_clean_model_v1.model import CleanAttributionModel
    from ..final_clean_model_v1.scoring import strict_legal_dims
    from ..four_context_v1 import harness as hn
    from ..model.decision_alignment_v1.assets import AuditConfig
    from ..model.global_objective_knowledge_attribution_v1.assets import GlobalAttributionAssets

    output = Path(args.output_dir)
    if (output / "base.json").exists():
        raise FileExistsError(output / "base.json")
    device = torch.device(args.device)
    config = AuditConfig.load(Path(args.config))
    assets = GlobalAttributionAssets(modalities=("STRING", "MAPKG", "TEXT"), **config.asset_arguments())
    genes = np.asarray([str(v) for v in np.load(args.genes, allow_pickle=True)])
    bridge = hn.anchor_bridge(genes, np.asarray([str(v) for v in np.load(args.anchor_genes, allow_pickle=True)]))
    model = CleanAttributionModel(strict_legal_dims(assets)).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False)["model_state"],
                          strict=True)
    model.eval()
    with np.load(output / "targets.npz", allow_pickle=False) as store:
        vectors = store["vectors"]
        if not np.array_equal(store["genes"].astype(str), genes):
            raise AssertionError("targets were built on another gene axis")
    record = {"checkpoint": str(args.checkpoint), "contexts": {}, "scales": list(SCALES)}
    for held in HELD:
        pack = hn.load_pack(held, args.packs)
        positions = np.asarray(pack.self_positions)
        # G1: the real queries through this path must give the cached base scores.
        errors = []
        for view in (0, 1):
            real = base_scores(model, assets, pack.ids, pack.sources[view][positions],
                               (pack.sources[view] + pack.responses[view])[positions], bridge, device)
            errors.append(float(np.abs(real - pack.base[view]).max()))
        entry = {"G1_max_abs_error": max(errors), "G1_passes": max(errors) <= BASE_TOLERANCE}
        if not entry["G1_passes"]:
            _write_json(output / f"G1_FAILED_{held}.json", entry)
            raise AssertionError(f"{held}: base path does not reproduce the cached base scores: {entry}")
        arrays = {}
        for view in (0, 1):
            source = np.asarray(pack.sources[view], dtype=np.float64).mean(axis=0)
            norm = float(np.median(np.linalg.norm(np.asarray(pack.query_responses[view], dtype=np.float64), axis=1)))
            entry[f"median_query_norm_view{view}"] = norm
            sources = np.repeat(source[None], vectors.shape[0], axis=0)
            for scale in SCALES:
                arrays[f"base_{scale}_{view}"] = base_scores(model, assets, pack.ids, sources,
                                                             sources + scale * norm * vectors, bridge, device)
        with (output / f"base_{held}.npz").open("xb") as stream:
            np.savez(stream, ids=pack.ids, **arrays)
        record["contexts"][held] = entry
        print(held, entry, flush=True)
    record["runtime"] = _runtime()
    _write_json(output / "base.json", record)


def knn_effects(packs_dir: Path, held: str, eligible: np.ndarray, folds: np.ndarray) -> dict:
    """det4 STRING-kNN raw effects at every k, masked exactly as ``knn_curve`` masks them."""
    from ..four_context_v1 import contract as fc
    from ..knowledge_baselines_v1 import string_knn as sk
    from . import knn_det

    packs = {name: sk.load_pack(Path(packs_dir) / f"{name}.npz", name in HELD) for name in fc.CONTEXTS}
    pack = packs[held]
    ids = np.asarray(pack.ids, dtype=str)
    training = tuple(name for name in fc.CONTEXTS if name != held)
    full = sk.atlas(packs, training, set())
    x, present = sk.string_unit(pack.features)
    trains = []
    for fold in range(5):
        target = eligible & (folds == fold)
        train = sk.subset_atlas(full, set(ids[target].tolist()))
        if set(ids[target].tolist()) & set(train["ids"].tolist()):
            raise AssertionError("a masked response survived in the kNN atlas")
        trains.append((target, train))
    out = {}
    for k in KS:
        effect = knn_det.predict_det(x, present, full, k, "raw")
        for target, train in trains:
            effect[target] = knn_det.predict_det(x[target], present[target], train, k, "raw")
        out[k] = effect
    return out


def stage_run(args):
    from ..four_context_v1 import evaluate as ev
    from ..four_context_v1 import harness as hn
    from ..open_vocab_generalization_v1 import masking as mk
    from . import knn_det
    from . import p0_strict as p0

    held = args.held
    output = Path(args.output_dir)
    target = output / f"rows_{held}.npz"
    if target.exists():
        raise FileExistsError(target)
    gates = {}
    with np.load(output / "targets.npz", allow_pickle=False) as store:
        vectors, labels, signs = store["vectors"], store["labels"].astype(str), store["signs"]
        genes = store["genes"].astype(str)
    sets = parse_gmt(Path(args.gmt))
    pack = hn.load_pack(held, args.packs)
    ids = np.asarray(pack.ids, dtype=str)
    own = own_columns(ids, genes)

    c018 = Path(args.c018) / f"effects_{held}.npz"
    with np.load(c018, allow_pickle=False) as store:
        eligible = store["eligible"].astype(bool)
        folds = store["folds"].astype(np.int64)
        ced_unit = store["unit_cross"]
    if not np.array_equal(folds, mk.fold_assignment(ids)):
        raise AssertionError(f"{held}: C-018 folds are not the published masking folds")
    gates["G3_c018_effects_sha256"] = _sha256(c018)

    # G2: the grade path with the pack's own utility reproduces the P0 BASE rows exactly.
    with np.load(Path(args.p0_rows) / f"rows_{held}.npz", allow_pickle=False) as store:
        p0_base = store["BASE"]
    rebuilt = grade_views(pack.base, pack.utility, ids, eligible, pack.self_positions)
    gates["G2_max_abs_error"] = float(np.abs(rebuilt - p0_base).max())
    # G4: the utility path, own-gene removal off, real query responses as targets.
    no_own = np.full(ids.size, -1, dtype=np.int64)
    errors = []
    for view in (0, 1):
        targets = np.asarray(pack.responses[1 - view])[np.asarray(pack.self_positions)]
        errors.append(float(np.abs(own_removed_cosine(targets, pack.responses[1 - view], no_own)
                                   - pack.utility[view]).max()))
    gates["G4_max_abs_error"] = max(errors)
    # G3: every recomputed kNN effect has the det4 hash.
    det4 = json.loads((Path(args.det4) / "knn_curve.json").read_text())["effect_sha256"]
    knn = knn_effects(Path(args.packs), held, eligible, folds)
    gates["G3_knn_hash_matches"] = {str(k): hashlib.sha256(np.ascontiguousarray(e).tobytes()).hexdigest()
                                    == det4[f"{held}|raw|{k}"] for k, e in knn.items()}
    gates["passes"] = bool(gates["G2_max_abs_error"] == 0.0 and gates["G4_max_abs_error"] <= UTILITY_TOLERANCE
                           and all(gates["G3_knn_hash_matches"].values()))
    if not gates["passes"]:
        _write_json(output / f"GATES_FAILED_{held}.json", gates)
        raise AssertionError(f"{held}: gates failed: {gates}")

    with np.load(output / f"base_{held}.npz", allow_pickle=False) as store:
        if not np.array_equal(store["ids"].astype(str), ids):
            raise AssertionError(f"{held}: base scores are on another candidate axis")
        base = {scale: [store[f"base_{scale}_{v}"] for v in (0, 1)] for scale in SCALES}

    utility = [own_removed_cosine(vectors, pack.responses[1 - v], own) for v in (0, 1)]
    queries = np.stack([vectors, vectors])            # the programme is the same in both views
    nobody = np.full(vectors.shape[0], -1, dtype=np.int64)

    def grade(scores):
        return grade_views(scores, utility, ids, eligible, nobody)

    rows = {}
    for scale in SCALES:
        rows[f"BASE|s{scale}"] = grade(base[scale])
    ced_cos = [ev.effect_cosine(queries, ced_unit, v) for v in (0, 1)]
    knn_cos = {k: [knn_det.effect_cosine_det(queries, e, v) for v in (0, 1)] for k, e in knn.items()}
    rows["CED|EFFECT"] = grade(ced_cos)
    for scale in SCALES:
        b = base[scale]
        rows[f"CED|FULL|s{scale}"] = grade([ev.fuse(b[v], ced_cos[v]) for v in (0, 1)])
        rows[f"KNN|{PRIMARY_K}|FULL|s{scale}"] = grade([ev.fuse(b[v], knn_cos[PRIMARY_K][v]) for v in (0, 1)])
    b = base[1.0]
    rows["CED|EVAL|s1.0"] = grade([p0.fuse_on(b[v], ced_cos[v], eligible) for v in (0, 1)])
    for k in KS:
        rows[f"KNN|{k}|EFFECT"] = grade(knn_cos[k])
        if k != PRIMARY_K:
            rows[f"KNN|{k}|FULL|s1.0"] = grade([ev.fuse(b[v], knn_cos[k][v]) for v in (0, 1)])
    rows[f"KNN|{PRIMARY_K}|EVAL|s1.0"] = grade([p0.fuse_on(b[v], knn_cos[PRIMARY_K][v], eligible) for v in (0, 1)])
    rows["MEASURED"] = grade([own_removed_cosine(vectors, pack.responses[v], own) for v in (0, 1)])
    member = membership(sets, labels, ids)
    rows["MEMBER"] = grade([member, member])

    reachability = {"utility_split_half_spearman_on_E": {}}
    columns = np.flatnonzero(eligible)
    for index in range(0, labels.size, 2):          # the + sign of each set; the statistic ignores sign
        reachability["utility_split_half_spearman_on_E"][labels[index]] = spearman(
            utility[0][index, columns], utility[1][index, columns])
    with target.open("xb") as stream:
        np.savez(stream, set=np.concatenate([labels, labels]), sign=np.concatenate([signs, signs]),
                 view=np.repeat([0, 1], labels.size), **rows)
    record = {"held": held, "gates": gates, "eligible": int(eligible.sum()), "pool": int(ids.size),
              "targets": int(labels.size), "own_gene_on_axis": int((own >= 0).sum()),
              "medians": {k: float(np.median(v)) for k, v in rows.items()},
              "descriptive_held_context_reachability": reachability, "runtime": _runtime()}
    _write_json(output / f"run_{held}.json", record)
    print(held, json.dumps({k: round(v, 4) for k, v in record["medians"].items()}), flush=True)


def stage_summarize(args):
    from ..decision_consistent_effect_v1 import stats as st

    output = Path(args.output_dir)
    if (output / "summary.json").exists():
        raise FileExistsError(output / "summary.json")
    registry = json.loads((output / "registry.json").read_text())
    loaded = {}
    for held in HELD:
        with np.load(output / f"rows_{held}.npz", allow_pickle=False) as store:
            loaded[held] = {key: store[key] for key in store.files}
    labels = np.concatenate([loaded[h]["set"].astype(str) for h in HELD])
    signs = np.concatenate([loaded[h]["sign"] for h in HELD])
    arms = [key for key in loaded[HELD[0]] if key not in ("set", "sign", "view")]
    rows = {arm: np.concatenate([loaded[h][arm] for h in HELD]) for arm in arms}
    context = np.concatenate([np.full(loaded[h]["set"].size, h) for h in HELD])

    def stat(values):
        r = st.cluster_bootstrap_labels(values, labels)
        return {"median": r["median"], "median_ci95": r["median_ci95"], "mean": r["mean"],
                "by_context_median": {h: float(np.median(values[context == h])) for h in HELD},
                "by_sign_median": {str(s): float(np.median(values[signs == s])) for s in SIGNS}}

    k = PRIMARY_K
    contrasts = {
        "PRIMARY: BASE+CED (FULL) - BASE": rows["CED|FULL|s1.0"] - rows["BASE|s1.0"],
        "KEY SECONDARY: BASE+KNN20 (FULL) - BASE+CED (FULL)": rows[f"KNN|{k}|FULL|s1.0"] - rows["CED|FULL|s1.0"],
        "BASE+KNN20 (FULL) - BASE": rows[f"KNN|{k}|FULL|s1.0"] - rows["BASE|s1.0"],
        "MEASURED - BASE": rows["MEASURED"] - rows["BASE|s1.0"],
        "KNN20 alone - CED alone": rows[f"KNN|{k}|EFFECT"] - rows["CED|EFFECT"],
        "CED alone - BASE": rows["CED|EFFECT"] - rows["BASE|s1.0"],
        "MEASURED - CED alone": rows["MEASURED"] - rows["CED|EFFECT"],
        "MEASURED - KNN20 alone": rows["MEASURED"] - rows[f"KNN|{k}|EFFECT"],
        "robustness EVAL: BASE+CED - BASE": rows["CED|EVAL|s1.0"] - rows["BASE|s1.0"],
        "robustness EVAL: BASE+KNN20 - BASE+CED": rows[f"KNN|{k}|EVAL|s1.0"] - rows["CED|EVAL|s1.0"],
    }
    for scale in (0.5, 2.0):
        contrasts[f"robustness s{scale}: BASE+CED - BASE"] = rows[f"CED|FULL|s{scale}"] - rows[f"BASE|s{scale}"]
        contrasts[f"robustness s{scale}: BASE+KNN20 - BASE+CED"] = (rows[f"KNN|{k}|FULL|s{scale}"]
                                                                     - rows[f"CED|FULL|s{scale}"])
    for kk in KS:
        contrasts[f"curve: BASE+KNN{kk} (FULL) - BASE+CED (FULL)"] = (rows[f"KNN|{kk}|FULL|s1.0"]
                                                                       - rows["CED|FULL|s1.0"])
        contrasts[f"curve: KNN{kk} alone - CED alone"] = rows[f"KNN|{kk}|EFFECT"] - rows["CED|EFFECT"]
    results = {name: stat(values) for name, values in contrasts.items()}
    levels = {arm: stat(values) for arm, values in rows.items()}

    def above(name):
        return results[name]["median_ci95"][0] > 0

    n_sets = len(registry["included"])
    outcome = {"n_included_sets": n_sets, "R0_reachability_only": n_sets < MIN_INCLUDED_SETS,
               "R1_resolvable": above("MEASURED - BASE"),
               "R2_primary_above_zero": above("PRIMARY: BASE+CED (FULL) - BASE"),
               "R4_key_secondary_ci": results["KEY SECONDARY: BASE+KNN20 (FULL) - BASE+CED (FULL)"]["median_ci95"],
               "R5_base_no_better_than_random": levels["BASE|s1.0"]["median"] <= 0}
    summary = {"status": "revision_P1-6_programme_targets", "metric": "BU@20 (nRU@20) on E_h",
               "clusters": "Hallmark set (both signs, three contexts, two views)", "rows": int(labels.size),
               "outcome": outcome, "contrasts": results, "levels": levels, "runtime": _runtime()}
    _write_json(output / "summary.json", summary)
    print(json.dumps(outcome, indent=1, default=float))
    for name, value in results.items():
        print(f"{name}: {value['median']:+.4f} [{value['median_ci95'][0]:+.4f}, {value['median_ci95'][1]:+.4f}]",
              {h: round(v, 4) for h, v in value["by_context_median"].items()})
    for arm, value in levels.items():
        print(f"level {arm}: {value['median']:+.4f} [{value['median_ci95'][0]:+.4f}, {value['median_ci95'][1]:+.4f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("registry", "base", "run", "summarize"), required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--packs")
    parser.add_argument("--genes")
    parser.add_argument("--gmt")
    parser.add_argument("--prereg")
    parser.add_argument("--prereg-sha256", dest="prereg_sha256")
    parser.add_argument("--config")
    parser.add_argument("--anchor-genes", dest="anchor_genes")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--c018")
    parser.add_argument("--p0-rows", dest="p0_rows")
    parser.add_argument("--det4")
    args = parser.parse_args()
    {"registry": stage_registry, "base": stage_base, "run": stage_run, "summarize": stage_summarize}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
