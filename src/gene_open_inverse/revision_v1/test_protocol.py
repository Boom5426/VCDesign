#!/usr/bin/env python3
"""Every test names a failure that would otherwise look like a valid revision result.

A grouped fold that still splits one gene across train and held, so the "fixed" CV leaks
exactly as before. A fold basis that silently still sees held rows. A grouped fit whose
final predictor differs from the frozen one even at the same penalty, so a BU change
would be blamed on penalty selection when it came from something else. An EVAL-pool
fusion that still reads columns outside the evaluated set, or that differs from the
frozen fusion when the two pools coincide.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gene_open_inverse.candidate_effect_distillation_v1 import contract as ced   # noqa: E402
from gene_open_inverse.four_context_v1 import evaluate as ev                     # noqa: E402
from gene_open_inverse.four_context_v1 import predictors as pd                   # noqa: E402
from gene_open_inverse.revision_v1 import grouped_fit as gf                      # noqa: E402
from gene_open_inverse.revision_v1 import p0_strict as p0                        # noqa: E402

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition), detail))


def synthetic_pool(identities=120, contexts=("A", "B", "C"), genes=60, features=20, seed=0):
    """Most identities measured in two or three contexts, like the real atlas."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((identities, features))
    mixing = rng.standard_normal((features, genes))
    keys, feats, resp = [], [], []
    for index in range(identities):
        measured = [c for c in contexts if rng.random() < 0.75] or [contexts[0]]
        for context in measured:
            keys.append(f"{context}|G{index:04d}")
            feats.append(latent[index] + 0.1 * rng.standard_normal(features))
            resp.append(latent[index] @ mixing + 0.3 * rng.standard_normal(genes))
    keys = np.asarray(keys)
    return {"features": np.asarray(feats), "responses": np.asarray(resp),
            "present": np.ones(keys.size, dtype=bool), "keys": keys}


def test_grouped_folds_never_split_an_identity():
    pool = synthetic_pool()
    names = gf.row_identities(pool["keys"])
    folds = gf.grouped_folds(names)
    covered = np.sort(np.concatenate(folds))
    check("grouped folds cover every row exactly once",
          np.array_equal(covered, np.arange(names.size)))
    split = sum(np.intersect1d(names[a], names[b]).size
                for i, a in enumerate(folds) for b in folds[i + 1:])
    check("no identity sits in two grouped folds", split == 0, f"{split} split identities")
    frozen = pd.pr.identity_folds(names.size)
    frozen_split = sum(np.intersect1d(names[a], names[b]).size
                       for i, a in enumerate(frozen) for b in frozen[i + 1:])
    check("the frozen row folds do split identities on this pool (the defect is real)",
          frozen_split > 0, f"{frozen_split} split identities")


def test_grouped_folds_ignore_row_order():
    pool = synthetic_pool()
    names = gf.row_identities(pool["keys"])
    order = np.random.default_rng(5).permutation(names.size)
    first = {name: block for block, rows in enumerate(gf.grouped_folds(names))
             for name in names[rows].tolist()}
    second = {name: block for block, rows in enumerate(gf.grouped_folds(names[order]))
              for name in names[order][rows].tolist()}
    check("identity-to-fold map does not depend on row order", first == second)


def test_fold_basis_sees_training_rows_only():
    pool = synthetic_pool()
    names = gf.row_identities(pool["keys"])
    folds = gf.grouped_folds(names)
    seen = []
    original = gf.bs.randomized_basis

    def spy(responses, rank=ced.BASIS_RANK, seed=ced.BASIS_SEED):
        seen.append(np.asarray(responses).copy())
        return original(responses, rank=rank, seed=seed)

    gf.bs.randomized_basis = spy
    try:
        gf.cross_validate_grouped(pool["features"], pool["responses"], pool["keys"],
                                  np.ones(names.size), rank=8)
    finally:
        gf.bs.randomized_basis = original
    check("one basis per fold", len(seen) == len(folds), f"{len(seen)} bases")
    clean = True
    for matrix, held in zip(seen, folds):
        held_rows = {row.tobytes() for row in pool["responses"][held]}
        if any(row.tobytes() in held_rows for row in matrix):
            clean = False
    check("no fold basis contains a held row's response", clean)


def test_same_penalty_gives_identical_predictor():
    pool = synthetic_pool()
    saved = ced.RIDGE_PENALTIES
    single = (1e1,)
    try:
        gf_default = gf.cross_validate_grouped.__defaults__
        gf.cross_validate_grouped.__defaults__ = (gf_default[0], single)
        pd_default = pd._cross_validate.__defaults__
        pd._cross_validate.__defaults__ = (single,)
        frozen = pd.fit(pool["features"], pool["responses"], pool["present"], pool["keys"],
                        ("A", "B", "C"), rank=8)
        grouped = gf.fit_grouped(pool["features"], pool["responses"], pool["present"],
                                 pool["keys"], ("A", "B", "C"), rank=8)
    finally:
        gf.cross_validate_grouped.__defaults__ = gf_default
        pd._cross_validate.__defaults__ = pd_default
        ced.RIDGE_PENALTIES = saved
    check("forced to one penalty, both fits select it",
          frozen.penalty == grouped.penalty == single[0])
    probe = pool["features"][:15]
    present = np.ones(15, dtype=bool)
    difference = np.abs(frozen.effect(probe, present) - grouped.effect(probe, present)).max()
    check("at equal penalty the grouped predictor equals the frozen one", difference == 0.0,
          f"max abs difference {difference:.3e}")


def test_eval_pool_fusion():
    rng = np.random.default_rng(3)
    base = rng.standard_normal((4, 30))
    cosine = rng.standard_normal((4, 30))
    everything = np.ones(30, dtype=bool)
    # Not bitwise: the mean of a fancy-indexed copy can round in the last place (4.4e-16
    # observed). What the evaluation reads is the order, so the order must be identical.
    pooled, frozen = p0.fuse_on(base, cosine, everything), ev.fuse(base, cosine)
    check("EVAL fusion equals the frozen fusion when every column is evaluated",
          np.abs(pooled - frozen).max() <= 1e-12, f"max abs {np.abs(pooled - frozen).max():.1e}")
    check("and ranks every query identically",
          np.array_equal(np.argsort(-pooled, axis=1, kind="stable"),
                         np.argsort(-frozen, axis=1, kind="stable")))
    eligible = np.zeros(30, dtype=bool)
    eligible[:18] = True
    first = p0.fuse_on(base, cosine, eligible)
    altered_base, altered_cosine = base.copy(), cosine.copy()
    altered_base[:, 18:] = 1e6
    altered_cosine[:, 18:] = -1e6
    second = p0.fuse_on(altered_base, altered_cosine, eligible)
    check("EVAL fusion ignores every column outside the evaluated set",
          np.array_equal(first[:, :18], second[:, :18]))
    frozen_first = ev.fuse(base, cosine)[:, :18]
    frozen_second = ev.fuse(altered_base, altered_cosine)[:, :18]
    check("the frozen fusion does read columns outside the evaluated set",
          not np.allclose(frozen_first, frozen_second))


def test_proximity_anchors_come_from_the_pool_by_score():
    """A proximity baseline that took anchors outside the ranked pool, or by anything other
    than the score, would look like a valid Q1 result."""
    from gene_open_inverse.revision_v1 import string_proximity as sp

    rng = np.random.default_rng(3)
    n = 12
    similarity = np.eye(n)
    base = rng.standard_normal((2, n))
    base[0, 0] = 10.0                       # top overall, but outside the pool below
    pool = np.ones(n, dtype=bool)
    pool[0] = False
    out = sp.proximity(base, similarity, pool, 1)
    best = np.flatnonzero(pool)[np.argmax(base[0, pool])]
    check("10_proximity_anchor_inside_pool", out[0, 0] == 0.0 and out[0, best] == 1.0,
          f"anchor column {int(np.argmax(out[0]))}, expected {int(best)}")
    everything = sp.proximity(base, similarity, np.ones(n, dtype=bool), 1)
    check("11_proximity_anchor_is_top_score", everything[0, 0] == 1.0)


def test_complex_accession_parser():
    """Counting CHEBI or complex references as genes would inflate complex sizes."""
    from gene_open_inverse.revision_v1 import complex_strata as cs

    tokens = {"P84022(1)": "P84022", "Q13485-2(1)": "Q13485", "A0A024RBG1(0)": "A0A024RBG1",
              "CHEBI:15422(0)": None, "CPX-1(1)": None, "URS0000123(1)": None}
    parsed = {t: (m.group(1) if (m := cs.ACCESSION.match(t)) else None) for t in tokens}
    check("12_complex_accession_parser", parsed == tokens, str(parsed))


def _knn_atlas(rng, n=300, dim=16, genes=40, duplicates=10):
    x = rng.standard_normal((n, dim))
    x[:duplicates] = x[duplicates:2 * duplicates]          # exact ties, as in the real atlas
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    response = rng.standard_normal((n, genes))
    unit = response / np.linalg.norm(response, axis=1, keepdims=True)
    return {"ids": np.asarray([f"G{i:04d}" for i in range(n)]), "x": x.astype(np.float32),
            "response_raw": response.astype(np.float32), "response_unit": unit.astype(np.float32)}


def test_deterministic_knn_ignores_summation_noise():
    """A kNN whose neighbour set moves with 1e-14 noise is not reproducible across BLAS builds."""
    from gene_open_inverse.revision_v1 import knn_det

    rng = np.random.default_rng(5)
    atlas = _knn_atlas(rng)
    query = np.concatenate([atlas["x"][:20], rng.standard_normal((30, 16)).astype(np.float32)])
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    present = np.ones(query.shape[0], dtype=bool)
    noisy = dict(atlas, x=(atlas["x"].astype(np.float64)
                           * (1 + 1e-14 * rng.standard_normal(atlas["x"].shape))))
    same = all(np.array_equal(knn_det.predict_det(query, present, atlas, k, "raw"),
                              knn_det.predict_det(query, present, noisy, k, "raw"))
               for k in (1, 5, 20))
    check("13_deterministic_knn_bit_stable_under_1e-14_noise", same)


def test_deterministic_knn_is_the_frozen_estimator():
    """Away from ties the fix must change numerics only, never the estimator."""
    from gene_open_inverse.knowledge_baselines_v1 import string_knn as sk
    from gene_open_inverse.revision_v1 import knn_det

    rng = np.random.default_rng(6)
    atlas = _knn_atlas(rng, duplicates=0)
    query = rng.standard_normal((25, 16)).astype(np.float32)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    present = np.ones(query.shape[0], dtype=bool)
    present[3] = False
    worst = max(float(np.abs(knn_det.predict_det(query, present, atlas, k, mode)
                             - sk.predict(query, present, atlas, k, mode)).max())
                for k in (1, 5, 50) for mode in ("raw", "unit"))
    check("14_deterministic_knn_equals_frozen_away_from_ties", worst < 1e-5, f"max abs {worst:.2e}")


def test_identical_effects_tie_exactly():
    """Two candidates with one predicted effect must tie exactly, whatever the BLAS build."""
    from gene_open_inverse.revision_v1 import knn_det

    rng = np.random.default_rng(7)
    effect = rng.standard_normal((50, 30))
    effect[10:20] = effect[0] * (1 + 1e-15 * rng.standard_normal((10, 30)))   # w * r / w rounding
    effect[45] = 0.0
    responses = [rng.standard_normal((8, 30)), rng.standard_normal((8, 30))]
    cos = knn_det.effect_cosine_det(responses, effect, 0)
    check("15_identical_effects_tie_exactly",
          all(np.array_equal(cos[:, 0], cos[:, j]) for j in range(10, 20)) and (cos[:, 45] == 0).all())


def test_community_folds_keep_modules_whole_and_match_sizes():
    """A split community would leave neighbours in the atlas; unequal sizes would confound the
    community contrast with the amount of data removed."""
    from gene_open_inverse.revision_v1 import community_masking as cm

    rng = np.random.default_rng(8)
    universe = np.asarray([f"G{i:05d}" for i in range(2000)])
    community_of = {g: f"C{int(rng.integers(0, 60))}" for g in universe[:1800].tolist()}
    folds = cm.assign_folds(universe, community_of)
    whole = all(len({folds["COMMUNITY"][g] for g in universe.tolist() if community_of.get(g) == c}) == 1
                for c in set(community_of.values()))
    sizes = [np.bincount(list(folds[s].values()), minlength=cm.FOLDS).tolist() for s in cm.SCHEMES]
    covered = all(set(folds[s]) == set(universe.tolist()) for s in cm.SCHEMES)
    check("16_community_folds_whole_and_size_matched", whole and sizes[0] == sizes[1] and covered,
          f"sizes {sizes}")


def test_forward_baseline_is_matched_and_masked():
    """P1-3: the forward model is the base scorer's maps, starts source-blind, scores a
    knowledge-free candidate exactly 0, and trains on exactly the CED rows minus the mask."""
    from types import SimpleNamespace

    import torch

    from gene_open_inverse.final_clean_model_v1.model import CleanAttributionModel
    from gene_open_inverse.revision_v1 import forward_baseline as fb

    def linear_shapes(module):
        return [tuple(m.weight.shape) for m in module.modules() if isinstance(m, torch.nn.Linear)]

    base = CleanAttributionModel(fb.MODALITIES)
    genes = base.source_context_encoder[0].in_features
    model = fb.ForwardResponseModel(genes).eval()
    same_source = linear_shapes(model.source_encoder) == linear_shapes(base.source_context_encoder)
    mirrored = linear_shapes(model.decoder) == [s[::-1] for s in linear_shapes(base.global_delta_encoder)][::-1]
    same_candidate = ([tuple(v.shape) for v in model.candidate_encoder.state_dict().values()]
                      == [tuple(v.shape) for v in base.capability_encoder.state_dict().values()])
    same_film = linear_shapes(model.modulation) == linear_shapes(base.global_context_modulation)
    lifted = torch.randn(3, 512)
    with torch.no_grad():
        blind = torch.equal(model.decode(torch.randn(3, 512), lifted), model.decode(torch.randn(3, 512), lifted))

    rng = np.random.default_rng(13)
    small = fb.ForwardResponseModel(40).eval()
    features = rng.standard_normal((6, 1538)).astype(np.float32)
    features[:, -2:] = 1.0
    features[[1, 4], -2:] = 0.0
    pack = SimpleNamespace(features=features, query_sources=rng.standard_normal((2, 5, 40)),
                           query_responses=rng.standard_normal((2, 5, 40)))
    scores = fb.score(small, (np.zeros(40), np.ones(40)), pack, np.arange(6), torch.device("cpu"))
    zero_rows = all(np.all(block[:, [1, 4]] == 0.0) and np.all(block[:, [0, 2, 3, 5]] != 0.0) for block in scores)

    def fake(name, ids):
        n = len(ids)
        f = rng.standard_normal((n, 1538)).astype(np.float32)
        f[:, -2:] = 1.0
        return SimpleNamespace(ids=np.asarray(ids), fit_mask=np.arange(n) % 7 != 0, features=f,
                               responses=rng.standard_normal((2, n, 40)), sources=rng.standard_normal((2, n, 40)),
                               present=np.ones(n, dtype=bool))
    packs = {"A": fake("A", [f"G{i}" for i in range(30)]), "B": fake("B", [f"G{i}" for i in range(10, 45)])}
    pool = fb.training_rows(packs, ("A", "B"), ["G12", "G20", "G33"])
    removed = not ({"G12", "G20", "G33"} & set(gf.row_identities(pool["keys"]).tolist()))
    aligned = pool["sources"].shape == pool["responses"].shape
    split = fb.validation_mask(pool["keys"])
    names = gf.row_identities(pool["keys"])
    grouped = not (set(names[split].tolist()) & set(names[~split].tolist()))
    check("17_forward_baseline_matched_blind_zero_masked",
          same_source and mirrored and same_candidate and same_film and blind and zero_rows
          and removed and aligned and grouped,
          f"source {same_source} decoder {mirrored} candidate {same_candidate} film {same_film} "
          f"blind {blind} zero {zero_rows} removed {removed} grouped {grouped}")


def test_blas_free_cosine_is_the_frozen_cosine():
    """The BLAS-free cosine must be the frozen effect cosine, zero rows included."""
    from gene_open_inverse.revision_v1 import knn_det

    rng = np.random.default_rng(21)
    responses = rng.standard_normal((2, 7, 50))
    effect = rng.standard_normal((11, 50))
    effect[3] = 0.0
    frozen = ev.effect_cosine(responses, effect, 1)
    mine = knn_det.cosine_det(responses, effect, 1)
    check("18_blas_free_cosine_equals_frozen", np.abs(frozen - mine).max() < 1e-13 and np.all(mine[:, 3] == 0.0),
          f"max abs {np.abs(frozen - mine).max():.2e}")


def test_programme_utility_removes_own_gene():
    """P1-6: a knockdown must not score on a programme through its own transcript, and with
    nothing removed the utility must be the plain cosine."""
    from gene_open_inverse.revision_v1 import programme_targets as pt

    rng = np.random.default_rng(31)
    targets = rng.standard_normal((4, 30))
    responses = rng.standard_normal((9, 30))
    own = np.asarray([0, 5, -1, 29, 7, -1, 12, 3, 3])
    mine = pt.own_removed_cosine(targets, responses, own)
    explicit = np.zeros_like(mine)
    for c in range(9):
        keep = np.ones(30, dtype=bool)
        if own[c] >= 0:
            keep[own[c]] = False
        t, r = targets[:, keep], responses[c, keep]
        explicit[:, c] = (t @ r) / (np.linalg.norm(t, axis=1) * np.linalg.norm(r))
    only_own = np.zeros((1, 30))
    only_own[0, 5] = -3.0
    silent = pt.own_removed_cosine(targets, only_own, np.asarray([5]))
    plain = pt.own_removed_cosine(targets, responses, np.full(9, -1))
    frozen = ev.effect_cosine(np.stack([targets, targets]), responses, 0)
    check("19_programme_utility_removes_own_gene",
          np.abs(mine - explicit).max() < 1e-12 and np.all(silent == 0.0) and np.abs(plain - frozen).max() < 1e-12,
          f"explicit {np.abs(mine - explicit).max():.1e} plain {np.abs(plain - frozen).max():.1e}")


def test_programme_registry_reads_k562_only():
    """P1-6: the inclusion stage loads the K562 pack and nothing from a held context but its id
    list, and the rule keeps a reliable specific programme while dropping a noise set, a small
    set and a set that only follows the mean response."""
    import json
    import tempfile
    from types import SimpleNamespace

    from gene_open_inverse.four_context_v1 import harness as hn
    from gene_open_inverse.revision_v1 import programme_targets as pt

    rng = np.random.default_rng(41)
    genes = np.asarray([f"G{i:03d}" for i in range(120)])
    ids = np.asarray([f"G{i:03d}" for i in range(200, 600)])
    specific = np.zeros(120)
    specific[:20] = 1.0
    mean_axis = np.zeros(120)
    mean_axis[40:60] = 1.0
    driver = np.where(np.arange(ids.size) < 250, rng.standard_normal(ids.size) * 4.0, 0.0)
    strength = rng.uniform(1.0, 3.0, ids.size)
    responses = np.stack([driver[:, None] * specific + strength[:, None] * mean_axis
                          + rng.standard_normal((ids.size, 120)) for _ in (0, 1)])
    gmt = "\n".join(["SPECIFIC\tna\t" + "\t".join(genes[:20]), "NOISE\tna\t" + "\t".join(genes[70:95]),
                     "SMALL\tna\t" + "\t".join(genes[100:110]), "MEANLIKE\tna\t" + "\t".join(genes[40:60])])
    loaded = []
    original_load, original_hash = hn.load_pack, pt.GMT_SHA256
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "h.gmt").write_text(gmt + "\n")
        np.save(root / "G_4.npy", genes)
        q = np.arange(5)
        np.savez(root / "K562.npz", ids=ids, pool_rows=np.arange(ids.size), query_rows=q, self_positions=q,
                 responses=responses, sources=responses, query_responses=responses[:, q],
                 query_sources=responses[:, q], features=np.zeros((ids.size, 3)),
                 present=np.ones(ids.size, dtype=bool), fit_mask=np.ones(ids.size, dtype=bool),
                 base_0=np.zeros((5, ids.size)), base_1=np.zeros((5, ids.size)),
                 utility_0=np.zeros((5, ids.size)), utility_1=np.zeros((5, ids.size)))
        (root / "K562_verification.json").write_text("{}")
        for name in pt.HELD:          # identity lists only: any other read would fail
            np.savez(root / f"{name}.npz", ids=ids)

        def guarded(name, directory_):
            loaded.append(name)
            return original_load(name, directory_)
        try:
            hn.load_pack = guarded
            pt.GMT_SHA256 = pt._sha256(root / "h.gmt")
            pt.stage_registry(SimpleNamespace(output_dir=str(root / "out"), gmt=str(root / "h.gmt"),
                                              genes=str(root / "G_4.npy"), packs=str(root), prereg=None,
                                              prereg_sha256=None))
        finally:
            hn.load_pack, pt.GMT_SHA256 = original_load, original_hash
        registry = json.loads((root / "out" / "registry.json").read_text())
    check("20_programme_registry_reads_k562_only",
          loaded == ["K562"] and registry["included"] == ["SPECIFIC"]
          and registry["sets"]["SMALL"]["covered"] == 10 and not registry["sets"]["MEANLIKE"]["included"],
          f"loaded {loaded} included {registry['included']} "
          f"meanlike generic {registry['sets']['MEANLIKE'].get('primary', {}).get('generic_abs_spearman')}")


def test_programme_grading_matches_frozen_and_signs_flip():
    """P1-6: the grade path with the pack's utility is ``p0_strict.grade`` exactly, and flipping a
    programme's sign flips every utility exactly."""
    from types import SimpleNamespace

    from gene_open_inverse.revision_v1 import programme_targets as pt

    rng = np.random.default_rng(51)
    ids = np.asarray([f"C{i:03d}" for i in range(80)])
    pack = SimpleNamespace(ids=ids, self_positions=np.asarray([3, 10, 41, 77, 5]),
                           utility=[rng.standard_normal((5, 80)) for _ in (0, 1)])
    scores = [rng.standard_normal((5, 80)) for _ in (0, 1)]
    eligible = rng.random(80) < 0.7
    eligible[[3, 41]] = True
    frozen = p0.grade(pack, scores, eligible)
    mine = pt.grade_views(scores, pack.utility, ids, eligible, pack.self_positions)
    targets = rng.standard_normal((3, 25))
    responses = rng.standard_normal((40, 25))
    own = rng.integers(-1, 25, 40)
    flipped = pt.own_removed_cosine(-targets, responses, own)
    check("21_programme_grading_frozen_and_sign_antisymmetric",
          np.array_equal(frozen, mine) and np.array_equal(flipped, -pt.own_removed_cosine(targets, responses, own)),
          f"grade max abs {np.abs(frozen - mine).max():.1e}")


def test_centred_forward_target_uses_fit_rows_only():
    """P1-3 amendment 3: the centre is the fit rows' mean unit response; validation rows do not move it."""
    from gene_open_inverse.revision_v1 import forward_centred as fcx

    rng = np.random.default_rng(61)
    pool = {"responses": rng.standard_normal((50, 12)) + 2.0}
    keep = np.arange(3, 50)
    validation = np.zeros(keep.size, dtype=bool)
    validation[::5] = True
    target, centre = fcx.centred_targets(pool, keep, validation)
    moved = {"responses": pool["responses"].copy()}
    moved["responses"][keep[validation]] *= -7.0
    _, centre_moved = fcx.centred_targets(moved, keep, validation)
    check("22_centred_forward_target_fit_rows_only",
          np.abs(target[~validation].mean(axis=0)).max() < 1e-12 and np.array_equal(centre, centre_moved),
          f"fit mean {np.abs(target[~validation].mean(axis=0)).max():.1e}")


def test_redundancy_count_bounds():
    """Read-only analyses: N_eff is p for independent programmes and 1 for identical ones."""
    from gene_open_inverse.revision_v1 import readonly_analyses as ra

    p = 6
    identical = np.ones((p, p))
    together = ra.average_linkage_groups(np.eye(p) * 0.4 + 0.6)     # |r| = 0.6, distance 0.4 < cut
    apart = ra.average_linkage_groups(np.eye(p) * 0.6 + 0.4)        # |r| = 0.4, distance 0.6 > cut
    check("23_participation_ratio_and_groups",
          abs(ra.participation_ratio(np.eye(p)) - p) < 1e-12 and abs(ra.participation_ratio(identical) - 1) < 1e-12
          and np.unique(together).size == 1 and np.unique(apart).size == p,
          f"groups {np.unique(together).size} / {np.unique(apart).size}")


def test_rank_concordance_drops_own_column():
    """Read-only analyses: per-row Spearman over the pool, the query's own column left out."""
    from scipy.stats import spearmanr

    from gene_open_inverse.revision_v1 import readonly_analyses as ra

    rng = np.random.default_rng(71)
    scores, utility = rng.standard_normal((3, 40)), rng.standard_normal((3, 40))
    columns = np.arange(5, 40)
    own = np.asarray([7, -1, 39])
    got = ra.rank_concordance(scores, utility, columns, own)
    want = [spearmanr(scores[r, [c for c in columns if c != own[r]]],
                      utility[r, [c for c in columns if c != own[r]]])[0] for r in range(3)]
    scores_moved = scores.copy()
    scores_moved[0, 7] = 1e6
    check("24_rank_concordance_drops_own_column",
          np.allclose(got, want, atol=1e-12)
          and ra.rank_concordance(scores_moved, utility, columns, own)[0] == got[0],
          f"max error {np.abs(np.asarray(got) - want).max():.1e}")


def test_programme_proximity_leaves_own_gene_out():
    """P1-6B: a member candidate is not scored by its own cosine of 1; non-members use every member."""
    from gene_open_inverse.revision_v1 import programme_proximity as pp

    rng = np.random.default_rng(81)
    raw = rng.standard_normal((6, 8))
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    embeddings = {f"G{i}": unit[i] for i in range(6)}
    ids = np.asarray(["G0", "G5", "GX"])
    x = np.stack([unit[0], unit[5], unit[1]])
    present = np.asarray([True, True, False])
    top, centroid = pp.proximity(x, present, ids, ["G0", "G1", "G2", "missing"], embeddings, top_m=2)
    own_expected = np.mean(np.sort(unit[[1, 2]] @ unit[0])[::-1][:2])
    other_expected = np.mean(np.sort(unit[[0, 1, 2]] @ unit[5])[::-1][:2])
    mean = unit[[1, 2]].sum(axis=0)
    check("25_programme_proximity_own_gene_left_out",
          abs(top[0] - own_expected) < 1e-12 and abs(top[1] - other_expected) < 1e-12 and top[2] == 0.0
          and abs(centroid[0] - mean @ unit[0] / np.linalg.norm(mean)) < 1e-12,
          f"own {top[0]:.3f} other {top[1]:.3f}")


def test_utilities_reduce_to_frozen_forms():
    """UTILITY_SENSITIVITY: U0 must be the frozen utility, and the residual cosines must equal an
    explicit projection; with an axis no vector touches, they must equal the frozen cosines.
    Otherwise a U0-U1 difference could come from the code, not from the shared axis."""
    from gene_open_inverse.revision_v1 import programme_targets as pt
    from gene_open_inverse.revision_v1 import utility_sensitivity as us

    rng = np.random.default_rng(61)
    responses = rng.standard_normal((2, 40, 30))
    responses[:, :, 29] = 0.0
    queries = np.asarray([2, 7, 19, 33])
    axis = us.unit_rows(rng.standard_normal(30)[None])[0]
    atlas = rng.standard_normal((50, 30))
    got = us.gene_utilities(responses[1][queries], responses[1], axis, atlas)
    frozen = ev.cross_view_utility(responses, 0)[queries]
    perp = lambda v: v - np.outer(v @ axis, axis)   # noqa: E731
    explicit = us.unit_rows(perp(responses[1][queries])) @ us.unit_rows(perp(responses[1])).T
    alpha = [us.ols_slope(atlas @ d, atlas @ axis) for d in us.unit_rows(responses[1][queries])]
    explicit_r = got["U2"] - np.asarray(alpha)[:, None] * (responses[1] @ axis)[None, :]
    targets = rng.standard_normal((3, 30))
    own = rng.integers(-1, 30, 40)
    mine = us.own_removed_residual_cosine(targets, responses[0], own, axis)
    loop = np.zeros_like(mine)
    for c in range(40):
        keep = np.ones(30, dtype=bool)
        if own[c] >= 0:
            keep[own[c]] = False
        u = axis[keep] / np.linalg.norm(axis[keep])
        r = responses[0, c, keep] - (responses[0, c, keep] @ u) * u
        for t in range(3):
            v = targets[t, keep] - (targets[t, keep] @ u) * u
            loop[t, c] = (v @ r) / (np.linalg.norm(v) * np.linalg.norm(r))
    silent = np.zeros(30)
    silent[29] = 1.0                                 # no response or target touches gene 29
    t_silent = targets.copy()
    t_silent[:, 29] = 0.0
    untouched = us.own_removed_residual_cosine(t_silent, responses[0], own, silent)
    plain = us.gene_utilities(responses[1][queries], responses[1], silent, atlas)
    check("26_utilities_reduce_to_frozen_forms",
          np.abs(got["U0"] - frozen).max() < 1e-12 and np.abs(got["U1"] - explicit).max() < 1e-12
          and np.abs(got["U2r"] - explicit_r).max() < 1e-12 and np.abs(mine - loop).max() < 1e-12
          and np.abs(untouched - pt.own_removed_cosine(t_silent, responses[0], own)).max() < 1e-12
          and np.abs(plain["U1"] - frozen).max() < 1e-12,
          f"U0 {np.abs(got['U0'] - frozen).max():.1e} residual {np.abs(mine - loop).max():.1e}")


def test_common_axis_reads_training_packs_only():
    """UTILITY_SENSITIVITY: the common axis must be built without the held pack. The held pack
    file is not created at all, so any read of it fails."""
    import tempfile

    from gene_open_inverse.revision_v1 import utility_sensitivity as us

    rng = np.random.default_rng(67)
    held = "RPE1"
    with tempfile.TemporaryDirectory() as directory:
        total, count = {}, {}
        for name in ("K562", "HepG2", "Jurkat"):
            ids = np.asarray([f"G{i:02d}" for i in rng.choice(30, 20, replace=False)])
            features = np.zeros((20, 1538), dtype=np.float32)
            features[:, :512] = rng.standard_normal((20, 512))
            features[:, -2] = 1.0
            responses = rng.standard_normal((2, 20, 12)).astype(np.float32)
            fit_mask = rng.random(20) < 0.8
            np.savez(Path(directory) / f"{name}.npz", ids=ids, fit_mask=fit_mask, features=features,
                     responses=responses)
            for row in np.flatnonzero(fit_mask):
                gene = str(ids[row])
                total[gene] = total.get(gene, 0.0) + 0.5 * (responses[0, row] + responses[1, row])
                count[gene] = count.get(gene, 0) + 1
        # one STRING vector per gene across packs, as the frozen atlas requires
        shared = {}
        for name in ("K562", "HepG2", "Jurkat"):
            with np.load(Path(directory) / f"{name}.npz") as store:
                values = {key: store[key] for key in store.files}
            for row, gene in enumerate(values["ids"].astype(str)):
                shared.setdefault(gene, values["features"][row])
                values["features"][row] = shared[gene]
            np.savez(Path(directory) / f"{name}.npz", **values)
        try:
            atlas = us.training_atlas(Path(directory), held)
            axis = us.common_axis(atlas["response_raw"])
            ok = True
        except FileNotFoundError:
            ok = False
    expected = np.mean([total[g] / count[g] for g in sorted(total)], axis=0)
    expected = expected / np.linalg.norm(expected)
    check("27_common_axis_reads_training_packs_only",
          ok and np.abs(axis - expected).max() < 1e-5 and atlas["ids"].size == len(total),
          f"axis error {np.abs(axis - expected).max():.1e}" if ok else "held pack was read")


def test_programme_score_is_signed_mean_without_own_gene():
    """UTILITY_SENSITIVITY: U2 on programmes is VCDesign-RSI's signed programme score with unit
    weights, the candidate's own gene left out, and it flips sign exactly with the target."""
    from gene_open_inverse.revision_v1 import programme_targets as pt
    from gene_open_inverse.revision_v1 import utility_sensitivity as us

    rng = np.random.default_rng(71)
    genes = np.asarray([f"G{i:02d}" for i in range(30)])
    vector = pt.programme_vector([f"G{i:02d}" for i in (1, 4, 9, 12, 20, 27)], genes)
    targets = np.stack([vector, -vector])
    responses = rng.standard_normal((25, 30))
    own = rng.integers(-1, 30, 25)
    own[:3] = [4, 12, -1]
    got = us.programme_score(targets, responses, own)
    loop = np.zeros_like(got)
    for t in range(2):
        for c in range(25):
            genes_in = [j for j in np.flatnonzero(targets[t] != 0) if j != own[c]]
            loop[t, c] = np.mean(np.sign(targets[t, genes_in]) * responses[c, genes_in])
    check("28_programme_score_signed_mean_without_own_gene",
          np.abs(got - loop).max() < 1e-12 and np.array_equal(got[1], -got[0]),
          f"loop {np.abs(got - loop).max():.1e}")


def test_strength_arms_ignore_the_goal():
    """UTILITY_SENSITIVITY: a strength arm must give every goal the same scores, or it is not the
    goal-independent shortcut control it claims to be; the vectorized slope must equal the scalar one."""
    from gene_open_inverse.revision_v1 import utility_sensitivity as us

    rng = np.random.default_rng(73)
    strength = rng.random(40)
    scores = us.goal_independent(strength, 7)
    ys = rng.standard_normal((50, 4))
    x = rng.standard_normal(50)
    scalar = [us.ols_slope(ys[:, j], x) for j in range(4)]
    check("29_strength_arms_ignore_the_goal",
          scores.shape == (7, 40) and all(np.array_equal(row, strength) for row in scores)
          and np.abs(us.ols_slopes(ys, x) - scalar).max() < 1e-12
          and abs(scalar[0] - np.polyfit(x, ys[:, 0], 1)[0]) < 1e-10,
          f"slope {np.abs(us.ols_slopes(ys, x) - scalar).max():.1e}")


def _v2_atlas(rng, n=300, dim=16, genes=40, duplicates=10, mapkg=24):
    atlas = _knn_atlas(rng, n=n, dim=dim, genes=genes, duplicates=duplicates)
    y = rng.standard_normal((n, mapkg))
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    return dict(atlas, rel=rng.random(n), y=y, y_present=rng.random(n) < 0.7)


def test_v2_memory_reduces_to_predict_det():
    """EFFECT_V2: at eta = 0, q = 0, LINEAR the memory must be det4 kNN bit for bit, masked or not,
    or a v2 'gain' could come from a numerical difference at the kNN point; the extensions must
    reduce exactly where they should (rel = 1, no MAPKG) and the softmax must be a weighted mean."""
    from gene_open_inverse.revision_v1 import effect_v2 as v2
    from gene_open_inverse.revision_v1 import knn_det
    from gene_open_inverse.knowledge_baselines_v1 import string_knn as sk

    rng = np.random.default_rng(79)
    atlas = _v2_atlas(rng)
    x = np.concatenate([atlas["x"][:40], rng.standard_normal((20, 16)).astype(np.float32)])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    present = np.ones(x.shape[0], dtype=bool)
    present[[3, 45]] = False
    y = rng.standard_normal((x.shape[0], 24))
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    y_present = rng.random(x.shape[0]) < 0.7
    ks = (1, 5, 20, 50)
    memory = v2.predict_memory(x, present, y, y_present, atlas, [v2.knn_equivalent(k) for k in ks])
    plain = all(np.array_equal(memory[v2.knn_equivalent(k)], knn_det.predict_det(x, present, atlas, k, "raw"))
                for k in ks)

    ids = np.concatenate([atlas["ids"][:40], np.asarray([f"Q{i:03d}" for i in range(20)])])
    folds = rng.integers(0, 5, x.shape[0])
    eligible = np.arange(x.shape[0]) < 40
    masked = v2.masked_memory(x, present, y, y_present, atlas, folds, eligible, ids, [v2.knn_equivalent(20)])
    reference = knn_det.predict_det(x, present, atlas, 20, "raw")
    for fold in range(5):
        target = eligible & (folds == fold)
        reference[target] = knn_det.predict_det(x[target], present[target],
                                                sk.subset_atlas(atlas, set(ids[target].tolist())), 20, "raw")
    masked_ok = np.array_equal(masked[v2.knn_equivalent(20)], reference)

    ones = dict(atlas, rel=np.ones(atlas["ids"].size))
    no_mapkg = dict(atlas, y_present=np.zeros(atlas["ids"].size, dtype=bool))
    reduce_q = np.array_equal(v2.predict_memory(x, present, y, y_present, ones, [(20, "LINEAR", 0.0, 1)])[
        (20, "LINEAR", 0.0, 1)], memory[v2.knn_equivalent(20)])
    reduce_eta = np.array_equal(v2.predict_memory(x, present, y, y_present, no_mapkg, [(20, "LINEAR", 0.5, 0)])[
        (20, "LINEAR", 0.5, 0)], memory[v2.knn_equivalent(20)])
    flat = v2.predict_memory(x, present, y, y_present, atlas, [(20, 1e9, 0.0, 0)])[(20, 1e9, 0.0, 0)]
    sims = np.round(np.asarray(x, dtype=np.float64) @ np.asarray(atlas["x"], dtype=np.float64).T, v2.PRECISION)
    top = knn_det.neighbours(sims, 20)
    mean = np.asarray(atlas["response_raw"], dtype=np.float64)[top].mean(axis=1)
    soft_ok = np.abs(flat[present] - mean[present]).max() < 1e-6 and not flat[~present].any()
    check("30_v2_memory_reduces_to_predict_det",
          plain and masked_ok and reduce_q and reduce_eta and soft_ok and v2.PRECISION == knn_det.PRECISION,
          f"plain {plain} masked {masked_ok} q {reduce_q} eta {reduce_eta} soft {soft_ok}")


def test_v2_combined_cosine_and_reliability():
    """EFFECT_V2: the lambda shortcut must equal the cosine of unit(m) + lambda unit(c), including
    candidates without a memory or a CED effect, and rho must be 1 at tau = 0 and 0 for no memory."""
    from gene_open_inverse.revision_v1 import effect_v2 as v2

    rng = np.random.default_rng(83)
    queries = rng.standard_normal((9, 30))
    memory = rng.standard_normal((40, 30))
    ced = rng.standard_normal((40, 30))
    memory[[2, 7]] = 0.0
    ced[[7, 11]] = 0.0
    summary = v2.summaries([queries], memory, ced)
    cos_c = [v2.distinct_cosine(queries, ced)]
    worst = 0.0
    for lam in (0.25, 0.5, 1.0):
        direct = v2.distinct_cosine(queries, v2.unit_rows(memory) + lam * v2.unit_rows(ced))
        shortcut = v2.effect_scores(summary, cos_c, lam, 0.0)[0]
        worst = max(worst, float(np.abs(direct - shortcut).max()))
    lam0 = np.array_equal(v2.effect_scores(summary, cos_c, 0.0, 0.0)[0], summary["cos_m"][0])
    rho0 = v2.candidate_reliability(summary["norm"], 0.0)
    rho = v2.candidate_reliability(summary["norm"], 1.0)
    order = np.argsort(summary["norm"])
    rho_ok = ((rho0 == 1.0).all() and rho[2] == 0.0 and rho[7] == 0.0 and (rho < 1).all()
              and (np.diff(rho[order]) >= 0).all()
              and abs(rho[np.argsort(summary["norm"])[20]] - 1 / np.sqrt(2)) < 0.2)
    # 1e-10: both sides round effects to 12 decimals before the cosine, at different points
    check("31_v2_combined_cosine_and_reliability", worst < 1e-10 and lam0 and rho_ok,
          f"lambda shortcut error {worst:.1e}")


class _Exploding:
    """A pack that fails on any read: proves a function never touched it."""

    def __getattr__(self, name):
        raise RuntimeError(f"held pack read: {name}")


def test_v2_inner_never_loads_held_pack():
    """EFFECT_V2: the inner stage must never request the held pack, its inner atlas must exclude both
    the held and the pseudo-held context, and the outer stage must refuse to run before a passed gate."""
    import json
    import tempfile
    from types import SimpleNamespace

    from gene_open_inverse.revision_v1 import effect_v2 as v2

    requested = []
    packs = v2.load_without(lambda name: requested.append(name) or name, v2.CONTEXTS, "HepG2")
    layout = all(set(v2.inner_contexts(h)) == set(v2.HELD) - {h}
                 and all(set(v2.inner_training(h, p)) == set(v2.CONTEXTS) - {h, p} and "K562" in v2.inner_training(h, p)
                         for p in v2.inner_contexts(h)) for h in v2.HELD)
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "inner_gate.json").write_text('{"passes": false}')
        args = SimpleNamespace(held="RPE1", output_dir=directory, packs=str(Path(directory) / "missing"),
                               prereg="missing", prereg_sha256="missing", c018="missing", det4="missing", p16="missing")
        try:
            v2.stage_outer(args)
            refused = False
        except PermissionError:
            refused = True
        # A forged "passes": true under the right prereg, while the inner files say v2 loses.
        prereg = Path(directory) / "prereg.md"
        prereg.write_text("rules\n")
        digest = v2._sha256(prereg)
        (Path(directory) / "prereg.sha256").write_text(f"{digest}  prereg.md\n")
        key = v2.config_key(v2.knn_equivalent(5), 0.5, 0.0)
        for held in v2.HELD:
            p1, p2 = v2.inner_contexts(held)
            pick = {"key": key, "knn_star": 5}
            (Path(directory) / f"selection_{held}.json").write_text(
                json.dumps({"selections": {"on_" + p1: pick, "on_" + p2: pick}}))
            rows = {}
            for p in (p1, p2):
                rows[f"{p}|{key}"] = np.zeros(6)
                rows[f"{p}|KNN5"] = np.ones(6)
                rows[f"{p}|query_gene"] = np.asarray(["A", "A", "B", "B", "C", "C"])
            np.savez(Path(directory) / f"rows_inner_{held}.npz", **rows)
        (Path(directory) / "inner_gate.json").write_text(json.dumps({"passes": True, "prereg_sha256": digest}))
        args.prereg, args.prereg_sha256 = str(prereg), str(Path(directory) / "prereg.sha256")
        try:
            v2.stage_outer(args)
            forged_refused = False
        except PermissionError:
            forged_refused = True
    check("32_v2_inner_never_loads_held_pack",
          "HepG2" not in requested and sorted(packs) == ["Jurkat", "K562", "RPE1"] and layout and refused
          and forged_refused, f"requested {requested}, refused {refused}, forged gate refused {forged_refused}")


def test_v2_reliability_from_training_rows_only():
    """EFFECT_V2: rel_g must come from the frozen atlas rows of the training contexts only (fit_mask,
    STRING present), the frozen atlas arrays must be unchanged, and masking must keep every new
    field aligned with its gene."""
    from types import SimpleNamespace

    from gene_open_inverse.revision_v1 import effect_v2 as v2
    from gene_open_inverse.knowledge_baselines_v1 import string_knn as sk

    rng = np.random.default_rng(89)
    string = {f"G{i:02d}": rng.standard_normal(512) for i in range(30)}
    mapkg = {f"G{i:02d}": rng.standard_normal(1024) for i in range(30)}
    packs, expected = {}, {}
    for name in ("K562", "Jurkat"):
        ids = np.asarray(sorted(rng.choice(sorted(string), 22, replace=False)))
        features = np.zeros((22, 1538), dtype=np.float32)
        features[:, :512] = [string[g] for g in ids]
        features[:, 512:1536] = [mapkg[g] for g in ids]
        features[:, -2] = 1.0
        features[:, -1] = 1.0
        features[0, -2] = 0.0                                    # no STRING: never in the atlas
        responses = rng.standard_normal((2, 22, 12)).astype(np.float32)
        fit_mask = rng.random(22) < 0.8
        packs[name] = SimpleNamespace(ids=ids, features=features, responses=responses, fit_mask=fit_mask)
        for row in np.flatnonzero(fit_mask & (features[:, -2] > 0.5)):
            a, b = responses[0, row].astype(np.float64), responses[1, row].astype(np.float64)
            expected.setdefault(str(ids[row]), []).append(max(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 0.0))
    packs["RPE1"] = _Exploding()
    full = v2.atlas_with_reliability(packs, ("K562", "Jurkat"), set())
    frozen = sk.atlas({k: packs[k] for k in ("K562", "Jurkat")}, ("K562", "Jurkat"), set())
    same = all(np.array_equal(full[key], frozen[key]) for key in frozen)
    rel_error = max(abs(full["rel"][i] - np.mean(expected[g])) for i, g in enumerate(full["ids"].tolist()))
    unit = np.abs(np.linalg.norm(full["y"], axis=1) - 1).max() < 1e-9
    drop = set(full["ids"][::3].tolist())
    sub = sk.subset_atlas(full, drop)
    aligned = all(abs(sub["rel"][i] - np.mean(expected[g])) < 1e-12 and np.allclose(sub["y"][i], mapkg[g] / np.linalg.norm(mapkg[g]))
                  for i, g in enumerate(sub["ids"].tolist())) and not drop & set(sub["ids"].tolist())
    check("33_v2_reliability_from_training_rows_only",
          same and rel_error < 1e-6 and unit and aligned and sorted(expected) == full["ids"].tolist(),
          f"rel error {rel_error:.1e}")


def test_v2_selection_prefers_the_knn_equivalent_on_ties():
    """EFFECT_V2: a tie must go to the frozen kNN point and the earlier, simpler setting, or the
    selection would hand v2 extra components for free; the grid must be the 48 preregistered
    configurations, and a selection must survive its JSON round trip to the outer stage."""
    import json as _json

    from gene_open_inverse.revision_v1 import effect_v2 as v2

    configs = v2.memory_configs()
    first = configs[:4] == [v2.knn_equivalent(k) for k in v2.GRID_K]
    unique = len(configs) == 48 == len(set(configs))
    tie = v2.select_first_best(configs, lambda c: 1.0) == configs[0]
    later = v2.select_first_best(list(v2.GRID_LAMBDA), {0.0: 0.5, 0.25: 0.6, 0.5: 0.6, 1.0: 0.1}.get) == 0.25
    trip = all(v2.config_key(v2.parse_memory(_json.loads(_json.dumps(list(c))))) == v2.config_key(c) for c in configs)
    check("34_v2_selection_prefers_the_knn_equivalent_on_ties", first and unique and tie and later and trip,
          f"first {first} unique {unique} tie {tie} later {later} trip {trip}")


def _kb_packs(rng, names=("K562", "HepG2", "Jurkat"), n=22, universe=30, genes=12):
    """Synthetic static packs with one STRING and one MAP-KG vector per gene, shared across packs."""
    from types import SimpleNamespace

    string = {f"G{i:02d}": rng.standard_normal(512) for i in range(universe)}
    mapkg = {f"G{i:02d}": rng.standard_normal(1024) for i in range(universe)}
    has_string = {g: rng.random() < 0.85 for g in string}
    has_mapkg = {g: rng.random() < 0.85 for g in string}
    packs = {}
    for name in names:
        ids = np.asarray(sorted(rng.choice(sorted(string), n, replace=False)))
        features = np.zeros((n, 1538), dtype=np.float32)
        features[:, :512] = [string[g] for g in ids]
        features[:, 512:1536] = [mapkg[g] for g in ids]
        features[:, -2] = [float(has_string[g]) for g in ids]
        features[:, -1] = [float(has_mapkg[g]) for g in ids]
        packs[name] = SimpleNamespace(ids=ids, features=features, fit_mask=rng.random(n) < 0.8,
                                      responses=rng.standard_normal((2, n, genes)).astype(np.float32))
    return packs, has_string, has_mapkg


def test_kb_feature_atlas_is_the_frozen_atlas():
    """KNOWLEDGE_BASELINES: with the STRING extractor the feature-substituted atlas must be
    string_knn.atlas exactly, or a MAP-KG or GenePT difference could come from the builder; with
    the MAP-KG extractor it must hold exactly the fit rows that carry MAP-KG, with MAP-KG vectors."""
    from gene_open_inverse.revision_v1 import knowledge_baselines as kb
    from gene_open_inverse.knowledge_baselines_v1 import string_knn as sk

    rng = np.random.default_rng(101)
    packs, has_string, has_mapkg = _kb_packs(rng)
    training = ("K562", "HepG2", "Jurkat")
    frozen = sk.atlas(packs, training, set())
    built = kb.feature_atlas(packs, training, kb.string_extract)
    same = frozen.keys() == built.keys() and all(np.array_equal(built[k], frozen[k]) for k in frozen)
    mapkg = kb.feature_atlas(packs, training, kb.mapkg_extract)
    expected = sorted({str(p.ids[r]) for p in packs.values() for r in np.flatnonzero(p.fit_mask)
                       if has_mapkg[str(p.ids[r])]})
    rows_ok = mapkg["ids"].tolist() == expected
    first = {str(g): p.features[r, 512:1536] for p in packs.values() for r, g in enumerate(p.ids)}
    vec_ok = all(np.allclose(mapkg["x"][i], first[g] / np.linalg.norm(first[g]), atol=1e-6)
                 for i, g in enumerate(mapkg["ids"].tolist()))
    differs = set(expected) != set(frozen["ids"].tolist())
    check("35_kb_feature_atlas_is_the_frozen_atlas", same and rows_ok and vec_ok and differs,
          f"same {same} rows {rows_ok} vectors {vec_ok} membership differs {differs}")


def test_kb_masked_knn_never_reads_a_masked_response():
    """KNOWLEDGE_BASELINES: a masked candidate's effect must not move when the atlas responses of
    its own fold's masked identities change, and the masked effect must be effect_v2's reference
    (itself gated against det4), for any feature block."""
    from gene_open_inverse.revision_v1 import effect_v2 as v2
    from gene_open_inverse.revision_v1 import knowledge_baselines as kb

    rng = np.random.default_rng(103)
    atlas = _knn_atlas(rng, n=200)
    ids = np.concatenate([atlas["ids"][:60], np.asarray([f"N{i:03d}" for i in range(20)])])
    x = np.concatenate([atlas["x"][:60], rng.standard_normal((20, 16)).astype(np.float32)])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    present = rng.random(80) < 0.9
    eligible = np.zeros(80, dtype=bool)
    eligible[:60] = True
    folds = rng.integers(0, 5, 80)
    k = 5
    effect = kb.masked_knn(x, present, atlas, folds, eligible, ids, k)
    reference = v2.masked_reference(x, present, atlas, folds, eligible, ids, k)
    poisoned = {key: value.copy() for key, value in atlas.items()}
    fold0 = set(ids[eligible & (folds == 0)].tolist())
    rows = np.isin(poisoned["ids"], sorted(fold0))
    poisoned["response_raw"][rows] = 1e6
    after = kb.masked_knn(x, present, poisoned, folds, eligible, ids, k)
    target = eligible & (folds == 0)
    stable = np.array_equal(after[target], effect[target])
    moved = not np.array_equal(after[~target], effect[~target])
    check("36_kb_masked_knn_never_reads_a_masked_response",
          np.array_equal(effect, reference) and stable and moved,
          f"reference {np.array_equal(effect, reference)} stable {stable} unmasked moved {moved}")


def test_kb_genept_lookup_and_safe_unpickler():
    """KNOWLEDGE_BASELINES: the GenePT asset must be read without executing code; a symbol matches its
    exact key, else the one key equal to it ignoring case; an ambiguous case-folded match (GenePT holds
    'Alb' beside 'ALB') is absent, never resolved by picking one; a missing symbol is absent, never a
    fallback vector."""
    import io
    import os
    import pickle as _pickle

    from gene_open_inverse.revision_v1 import knowledge_baselines as kb

    rng = np.random.default_rng(107)
    mapping = {"Tp53": rng.standard_normal(1536), "BRCA1": list(rng.standard_normal(1536)),
               "c1orf112": rng.standard_normal(1536).astype(np.float32)}
    loaded = kb.SafeUnpickler(io.BytesIO(_pickle.dumps(mapping, protocol=2))).load()
    loaded4 = kb.SafeUnpickler(io.BytesIO(_pickle.dumps(mapping, protocol=4))).load()
    table = kb.genept_table(loaded)
    same4 = kb.genept_table(loaded4)["values"].tobytes() == table["values"].tobytes()

    class Evil:
        def __reduce__(self):
            return (os.system, ("true",))

    try:
        kb.SafeUnpickler(io.BytesIO(_pickle.dumps({"A": Evil()}))).load()
        refused = False
    except _pickle.UnpicklingError:
        refused = True
    clash = kb.genept_table({"ABC": np.full(1536, 1.0), "Abc": np.full(1536, 2.0), "XyZ": np.full(1536, 3.0)})
    clash_values, clash_found = kb.genept_lookup(np.asarray(["ABC", "abc", "Abc", "XYZ"]), clash)
    collision = (clash_found.tolist() == [True, False, True, True] and clash_values[0, 0] == 1.0
                 and clash_values[2, 0] == 2.0 and clash_values[3, 0] == 3.0
                 and kb.genept_match_kinds(np.asarray(["ABC", "abc", "XYZ", "Q"]), clash)
                 == {"exact": 1, "case_folded_unique": 1, "ambiguous_absent": 1, "missing": 1})
    try:
        kb.genept_table({"ABC": np.zeros(10)})
        width = False
    except ValueError:
        width = True
    values, found = kb.genept_lookup(np.asarray(["TP53", "C1orf112", "brca1", "TP5", "MYC"]), table)
    lookup = found.tolist() == [True, True, True, False, False] and not values[~found].any()
    exact = np.allclose(values[0], mapping["Tp53"].astype(np.float32)) and np.allclose(values[2], np.float32(mapping["BRCA1"]))
    unit, present = kb.unit_block(values, found)
    norms = np.abs(np.linalg.norm(unit[present], axis=1) - 1).max() < 1e-6 and not unit[~present].any()
    check("37_kb_genept_lookup_and_safe_unpickler",
          refused and collision and width and same4 and lookup and exact and norms
          and table["ids"].tolist() == ["BRCA1", "Tp53", "c1orf112"],
          f"refused {refused} collision {collision} width {width} lookup {lookup} exact {exact}")


def test_kb_feature_swap_touches_only_features():
    """KNOWLEDGE_BASELINES: the GenePT ridge must differ from CED only in features and presence; any
    other field changed by the swap (responses, fit_mask, base, utility) would make the contrast a
    protocol difference."""
    from gene_open_inverse.four_context_v1 import harness as hn
    from gene_open_inverse.revision_v1 import knowledge_baselines as kb

    rng = np.random.default_rng(109)
    n, q, g = 12, 3, 5
    pack = hn.ContextPack(name="RPE1", ids=np.asarray([f"G{i}" for i in range(n)]), pool_rows=np.arange(n),
                          query_rows=np.arange(q), self_positions=np.arange(q),
                          responses=rng.standard_normal((2, n, g)), sources=rng.standard_normal((2, n, g)),
                          query_responses=rng.standard_normal((2, q, g)), query_sources=rng.standard_normal((2, q, g)),
                          features=rng.standard_normal((n, 1538)), present=np.ones(n, dtype=bool),
                          base=[rng.standard_normal((q, n)) for _ in range(2)],
                          utility=[rng.standard_normal((q, n)) for _ in range(2)],
                          fit_mask=rng.random(n) < 0.7, verification={"x": 1})
    new_features = rng.standard_normal((n, 1536)).astype(np.float32)
    new_present = rng.random(n) < 0.5
    swapped = kb.with_features(pack, new_features, new_present)
    fields = [f.name for f in __import__("dataclasses").fields(hn.ContextPack)]
    others = all(getattr(swapped, f) is getattr(pack, f) for f in fields if f not in ("features", "present"))
    changed = np.array_equal(swapped.features, new_features) and np.array_equal(swapped.present, new_present)
    untouched = pack.features.shape == (n, 1538) and pack.present.all()
    pools = hn.training_pool({"RPE1": swapped}, ("RPE1",))
    pool_ok = (np.array_equal(pools["features"], new_features[pack.fit_mask])
               and np.array_equal(pools["present"], new_present[pack.fit_mask]))
    check("38_kb_feature_swap_touches_only_features", others and changed and untouched and pool_ok,
          f"others {others} changed {changed} original untouched {untouched} pool {pool_ok}")


def test_kb_exposure_mask_covers_every_own_response():
    """KNOWLEDGE_BASELINES D2: a candidate outside the C-018 eligible set that the arm's features cover and
    whose own response is in the atlas must be masked too, or at k = 1 its effect is its own measured
    response and it shifts the fusion's per-query z-score; with STRING-like coverage the mask must equal
    the eligible set, so the comparators are untouched."""
    from gene_open_inverse.revision_v1 import knowledge_baselines as kb

    rng = np.random.default_rng(113)
    atlas = _knn_atlas(rng, n=200, duplicates=0)
    ids = atlas["ids"][:30]
    x = atlas["x"][:30]
    present = np.ones(30, dtype=bool)
    eligible = np.zeros(30, dtype=bool)
    eligible[:20] = True
    folds = rng.integers(0, 5, 30)
    plain = kb.masked_knn(x, present, atlas, folds, eligible, ids, 1)
    own = atlas["response_raw"][20:30]
    defect = np.array_equal(plain[20:30], own)            # what the as-run GENEPT arms did
    masked = kb.exposure_mask(eligible, present, ids, atlas["ids"])
    fixed = kb.masked_knn(x, present, atlas, folds, masked, ids, 1)
    no_own = not any(np.array_equal(fixed[i], atlas["response_raw"][i]) for i in range(30))
    same_graded = masked[:20].all() and masked[20:].all()
    narrow = kb.exposure_mask(eligible, np.r_[present[:20], np.zeros(10, dtype=bool)], ids, atlas["ids"])
    outside = kb.exposure_mask(eligible, present, ids, atlas["ids"][30:])
    check("39_kb_exposure_mask_covers_every_own_response",
          defect and no_own and same_graded and np.array_equal(narrow, eligible) and np.array_equal(outside, eligible),
          f"defect reproduced {defect} fixed {no_own} narrow {np.array_equal(narrow, eligible)}")


def test_kb_fit_identities_match_the_ridge_pool():
    """KNOWLEDGE_BASELINES D2, ridge path: the identities masked beyond the eligible set must be exactly
    those whose rows the ridge keeps (a fit row with the swapped features present, in a training context),
    never the held context's own rows, so no GenePT-covered identity trains the unmasked fit."""
    from types import SimpleNamespace

    from gene_open_inverse.revision_v1 import knowledge_baselines as kb

    a = SimpleNamespace(ids=np.asarray(["A", "B", "C", "D"]), fit_mask=np.asarray([True, True, False, True]),
                        present=np.asarray([True, False, True, True]))
    b = SimpleNamespace(ids=np.asarray(["D", "E", "F"]), fit_mask=np.asarray([True, True, True]),
                        present=np.asarray([True, True, False]))
    held = SimpleNamespace(ids=np.asarray(["G", "H"]), fit_mask=np.asarray([True, True]),
                           present=np.asarray([True, True]))
    found = kb.fit_identities({"K562": a, "Jurkat": b, "RPE1": held}, ("K562", "Jurkat"))
    pool_ids = np.asarray(["A", "B", "C", "E", "F", "G", "Z"])
    eligible = np.asarray([True, False, False, False, False, False, False])
    present = np.asarray([True, True, True, True, True, True, False])
    masked = kb.exposure_mask(eligible, present, pool_ids, found)
    check("40_kb_fit_identities_match_the_ridge_pool",
          found == {"A", "D", "E"} and masked.tolist() == [True, False, False, True, False, False, False],
          f"identities {sorted(found)} masked {masked.tolist()}")


def test_disease_parsing_and_matching():
    """P1-6D: a mis-parsed term would put mouse signatures or wrong clusters into the registry, and a
    case-fold match that is not unique would silently attach a signature gene to the wrong readout."""
    import tempfile

    from gene_open_inverse.revision_v1 import disease_targets as dt

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lib.txt"
        path.write_text("asthma DOID-2841 human GSE16032 sample 729\t\tA\tB,1.0\tc19orf5\n"
                        "flu C01 mouse GSE1 sample 2\t\tX\n\n")
        library = dt.parse_enrichr(path)
    meta = dt.parse_term("ALS (Amyotrophic Lateral Sclerosis) C0002736 human GSE833 sample 283")
    match = dt.symbol_matcher(np.asarray(["A", "B", "C19orf5", "Dup", "DUP", "E"]))
    up, down, counts = dt.signature_sets(["A", "C19ORF5", "dup", "Q", "E"], ["B", "E"], match)
    check("41_disease_parsing_and_matching",
          library == {"asthma DOID-2841 human GSE16032 sample 729": ["A", "B", "c19orf5"],
                      "flu C01 mouse GSE1 sample 2": ["X"]}
          and meta == {"name": "ALS (Amyotrophic Lateral Sclerosis)", "disease_id": "C0002736",
                       "species": "human", "series": "GSE833", "sample": "283"}
          and match("C19ORF5") == ("C19orf5", "casefold") and match("dup") == (None, "ambiguous")
          and up == {"A", "C19orf5"} and down == {"B"}
          and counts == {"exact": 4, "casefold": 1, "absent": 1, "ambiguous": 1, "dropped_both": 1},
          f"up {up} down {down} counts {counts}")


def test_disease_direction_is_the_programme_vector():
    """P1-6D gate G0a rests on this: an up-only signature must give P1-6's t_S+ bit for bit, the
    reversal must be its exact negation, and a mixed signature must stay unit-norm and signed."""
    from gene_open_inverse.revision_v1 import disease_targets as dt
    from gene_open_inverse.revision_v1 import programme_targets as pt

    genes = np.asarray([f"G{i}" for i in range(40)])
    members = [f"G{i}" for i in range(0, 40, 3)] + ["NOT_ON_AXIS"]
    match = dt.symbol_matcher(genes)
    up, down, _ = dt.signature_sets(members, [], match)
    direction = dt.disease_direction(up, down, genes)
    mixed = dt.disease_direction({"G1", "G2"}, {"G3"}, genes)
    check("42_disease_direction_is_the_programme_vector",
          np.array_equal(direction, pt.programme_vector(members, genes))
          and np.array_equal(-(-direction), direction)
          and abs(np.linalg.norm(mixed) - 1.0) < 1e-12 and mixed[1] > 0 and mixed[3] < 0 and mixed[0] == 0,
          f"max diff {np.abs(direction - pt.programme_vector(members, genes)).max()}")


def test_disease_clusters_join_id_name_and_series():
    """P1-6D: two signatures of one disease under a DOID and a UMLS id, or two diseases from one GEO
    series, counted as independent clusters would narrow the interval without new information."""
    from gene_open_inverse.revision_v1 import disease_targets as dt

    terms = ["asthma DOID-2841 human GSE1 sample 1", "Asthma C0004096 human GSE2 sample 2",
             "eczema DOID-3310 human GSE2 sample 3", "flu DOID-9 human GSE3 sample 4",
             "flu DOID-9 human GSE4 sample 5", "gout DOID-13189 human GSE5 sample 6"]
    labels = dt.cluster_labels(terms)
    groups = {}
    for term, label in labels.items():
        groups.setdefault(label, set()).add(term)
    check("43_disease_clusters_join_id_name_and_series",
          sorted(map(len, groups.values())) == [1, 2, 3]
          and labels[terms[0]] == labels[terms[2]] and labels[terms[3]] == labels[terms[4]]
          and labels[terms[5]] == terms[5] and labels[terms[0]] == min(terms[:3]),
          f"groups {sorted(map(sorted, groups.values()))}")


def test_disease_summary_reproduces_programme_summary():
    """P1-6D gate G0b rests on this: the copied contrast list and statistic must equal the frozen
    P1-6 summarize exactly, or a disease contrast could differ from P1-6 by construction."""
    import json
    import tempfile
    from types import SimpleNamespace

    from gene_open_inverse.revision_v1 import disease_targets as dt
    from gene_open_inverse.revision_v1 import programme_targets as pt

    arms = ["MEASURED", "MEMBER", "CED|EFFECT", "CED|EVAL|s1.0", f"KNN|{pt.PRIMARY_K}|EVAL|s1.0"]
    for scale in pt.SCALES:
        arms += [f"BASE|s{scale}", f"CED|FULL|s{scale}", f"KNN|{pt.PRIMARY_K}|FULL|s{scale}"]
    for k in pt.KS:
        arms.append(f"KNN|{k}|EFFECT")
        if k != pt.PRIMARY_K:
            arms.append(f"KNN|{k}|FULL|s1.0")
    rng = np.random.default_rng(3)
    sets = np.asarray(["S1", "S2", "S3", "S4", "S5"])
    labels = np.repeat(sets, 2)
    signs = np.tile(pt.SIGNS, sets.size)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "registry.json").write_text(json.dumps({"included": sets.tolist()}))
        for held in pt.HELD:
            rows = {arm: rng.standard_normal(2 * labels.size) for arm in arms}
            with (out / f"rows_{held}.npz").open("xb") as stream:
                np.savez(stream, set=np.concatenate([labels, labels]), sign=np.concatenate([signs, signs]),
                         view=np.repeat([0, 1], labels.size), **rows)
        pt.stage_summarize(SimpleNamespace(output_dir=str(out)))
        frozen = json.loads((out / "summary.json").read_text())
        pooled = dt.load_rows(out)
        results, levels = dt.summarize_pooled(pooled, pooled["labels"])
    check("44_disease_summary_reproduces_programme_summary",
          dt._canonical(results) == frozen["contrasts"] and dt._canonical(levels) == frozen["levels"],
          f"{len(results)} contrasts, {len(levels)} levels")


def test_overlap_agreement_definitions():
    """Top-20 overlap: the four per-row statistics must be what the reply says they are. A swapped
    argument order or a set compared as an ordered list would give plausible 0.9-ish shares."""
    from gene_open_inverse.revision_v1 import fusion_overlap as fo

    ids = np.asarray([f"G{i:03d}" for i in range(40)])
    first = np.arange(40, 0, -1, dtype=np.float64)[None].repeat(4, axis=0)     # G000 best, G001 next, ...
    second = first.copy()
    second[1, [0, 1]] = second[1, [1, 0]]                  # row 1: top two swapped
    second[2, 0] = -1.0                                    # row 2: the best falls out of the top 20
    second[3] = first[3][::-1]                             # row 3: reversed list, nothing shared at k = 20 except none
    inside = np.full(4, -1, dtype=np.int64)
    out = fo.list_agreement(first, second, ids, inside, k=20)
    # row 2: G000 drops to the bottom and G020 enters: 19 of 20 are shared, the top 1 changes, and
    #        the runner-up G001 now ranks above G000, which counts as a swap of the top two
    # row 3: the reversed list shares no candidate with the original top 20 (40 candidates)
    check("45_overlap_row_statistics_by_hand",
          np.array_equal(out["overlap"], [1.0, 1.0, 0.95, 0.0])
          and np.array_equal(out["identical"], [1.0, 1.0, 0.0, 0.0])
          and np.array_equal(out["top1_changed"], [0.0, 1.0, 1.0, 1.0])
          and np.array_equal(out["top2_swapped"], [0.0, 1.0, 1.0, 1.0]),
          f"overlap {out['overlap'].tolist()} top2 {out['top2_swapped'].tolist()}")


def test_overlap_top_list_is_the_graded_list():
    """The top-20 compared must be the list BU@20 reads: self column removed, ties by candidate id,
    graded columns only. Checked against ``row_metrics`` through the mean utility of the list."""
    from gene_open_inverse.evaluation_contract_v1 import metrics as mt
    from gene_open_inverse.revision_v1 import fusion_overlap as fo

    rng = np.random.default_rng(71)
    pool = 90
    ids = np.asarray([f"C{i:03d}" for i in range(pool)])
    eligible = rng.random(pool) < 0.75
    own_positions = np.asarray([4, 17, 50, 88, 3, 61])
    eligible[own_positions[[0, 2, 3]]] = True
    pack = type("P", (), {})()
    pack.ids, pack.self_positions = ids, own_positions
    scores = np.round(rng.standard_normal((6, pool)), 1)             # coarse, so ties are common
    utility = rng.standard_normal((6, pool))
    columns, ids_e, inside = fo.eligible_geometry(pack, eligible)
    metrics = mt.row_metrics(scores[:, columns], utility[:, columns], ids_e, inside)
    mine = np.asarray([utility[row, columns][fo.ranked(scores[row, columns], ids_e, int(inside[row]))[:20]].mean()
                       for row in range(6)])
    own_in_top = any(int(inside[row]) in fo.ranked(scores[row, columns], ids_e, int(inside[row]))[:20]
                     for row in range(6) if inside[row] >= 0)
    check("46_overlap_top_list_equals_the_graded_list",
          np.abs(metrics["MU@20"] - mine).max() < 1e-12 and not own_in_top,
          f"max abs {np.abs(metrics['MU@20'] - mine).max():.1e}, ties present {len(np.unique(scores[0])) < pool}")


def test_overlap_normalization_acts_only_through_the_weight_ratio():
    """z(base) + z(effect) ranks as effect + lambda * base, lambda = sd(effect) / sd(base). So FULL and
    EVAL can differ only through lambda, and must agree where lambda agrees. If this failed the
    overlap would have another source than the one the reply names."""
    from gene_open_inverse.revision_v1 import fusion_overlap as fo

    rng = np.random.default_rng(72)
    pool, rows = 120, 30
    base = rng.standard_normal((rows, pool))
    effect = rng.standard_normal((rows, pool))
    eligible = np.zeros(pool, dtype=bool)
    eligible[:80] = True
    effect[:, 80:] *= 6.0                                  # the columns outside change the pool sd
    full = ev.fuse(base, effect)[:, :80]
    graded = p0.fuse_on(base, effect, eligible)[:, :80]
    lam_full = effect.std(axis=1) / base.std(axis=1)
    lam_eval = effect[:, :80].std(axis=1) / base[:, :80].std(axis=1)
    by_full = effect[:, :80] + lam_full[:, None] * base[:, :80]
    by_eval = effect[:, :80] + lam_eval[:, None] * base[:, :80]
    ratio = fo.weight_ratio(base, effect, eligible)
    ids = np.asarray([f"C{i:03d}" for i in range(80)])
    inside = np.full(rows, -1, dtype=np.int64)
    same_as_self = fo.list_agreement(full, by_full, ids, inside)["overlap"]
    eval_self = fo.list_agreement(graded, by_eval, ids, inside)["overlap"]
    differs = fo.list_agreement(full, graded, ids, inside)["overlap"]
    everything = np.ones(pool, dtype=bool)
    unity = fo.weight_ratio(base, effect, everything)
    check("47_overlap_difference_is_the_weight_ratio",
          np.all(same_as_self == 1.0) and np.all(eval_self == 1.0) and np.abs(ratio - lam_eval / lam_full).max() < 1e-12
          and np.abs(unity - 1.0).max() < 1e-12 and differs.min() < 1.0,
          f"min overlap with a changed pool {differs.min():.2f}, ratio range {ratio.min():.2f} to {ratio.max():.2f}")


def test_overlap_gate_is_exact():
    """The gate compares rebuilt rows with the P0 rows to 0.0. A tolerance, or a median compared in
    place of the rows, would let a drifted rebuild through."""
    from gene_open_inverse.revision_v1 import fusion_overlap as fo

    rng = np.random.default_rng(73)
    rows = rng.random(500)
    nudged = rows.copy()
    nudged[123] = np.nextafter(nudged[123], 2.0)
    swapped = rows.copy()
    swapped[[3, 9]] = swapped[[9, 3]]
    check("48_overlap_gate_is_exact",
          fo.rows_equal(rows, rows.copy())["equal"] and not fo.rows_equal(rows, nudged)["equal"]
          and not fo.rows_equal(rows, swapped)["equal"] and np.median(rows) == np.median(swapped)
          and not fo.rows_equal(rows, rows[:-1])["equal"],
          f"one-ulp error {fo.rows_equal(rows, nudged)['max_abs_error']:.1e}")


def test_seed_arms_change_only_the_base():
    """A new base seed must change the fused rows through the base scores alone. If an effect-only
    arm, or the effect cosines, depended on the seed, the contrast would not isolate the base."""
    from gene_open_inverse.revision_v1 import programme_base_seeds as bs

    rng = np.random.default_rng(81)
    targets, pool = 6, 50
    ced = [rng.standard_normal((targets, pool)) for _ in (0, 1)]
    knn = {k: [rng.standard_normal((targets, pool)) for _ in (0, 1)] for k in bs.FUSED_KS}
    base_a = [rng.standard_normal((targets, pool)) for _ in (0, 1)]
    base_b = [rng.standard_normal((targets, pool)) for _ in (0, 1)]
    ids = np.asarray([f"C{i:02d}" for i in range(pool)])
    utility = [rng.standard_normal((targets, pool)) for _ in (0, 1)]
    eligible = np.ones(pool, dtype=bool)
    nobody = np.full(targets, -1, dtype=np.int64)

    def grade(scores):
        from gene_open_inverse.revision_v1 import programme_targets as pt
        return pt.grade_views(scores, utility, ids, eligible, nobody)

    first = bs.arm_rows(base_a, ced, knn, grade)
    again = bs.arm_rows([b.copy() for b in base_a], ced, knn, grade)
    second = bs.arm_rows(base_b, ced, knn, grade)
    expected_base = grade(base_b)
    check("49_seed_arms_change_only_the_base",
          set(first) == set(bs.SEED_ARMS) and all(np.array_equal(first[a], again[a]) for a in first)
          and all(not np.array_equal(first[a], second[a]) for a in first)
          and np.array_equal(second["BASE"], expected_base)
          and not (set(bs.SEED_FREE_ARMS) & set(first)),
          f"arms {sorted(first)}")


def test_seed_gate_and_contrasts():
    """Published-seed gate and the contrast signs. The gate must fail on one ulp or one swapped
    pair, and every contrast must subtract in the direction its name says."""
    from gene_open_inverse.revision_v1 import programme_base_seeds as bs

    rng = np.random.default_rng(82)
    saved = {name: rng.random(60) for name in bs.PUBLISHED_ARMS.values()}
    rebuilt = {new: saved[old].copy() for new, old in bs.PUBLISHED_ARMS.items()}
    fine = bs.rows_match(saved, rebuilt, bs.PUBLISHED_ARMS)
    rebuilt["KNN|20|FULL"][7] = np.nextafter(rebuilt["KNN|20|FULL"][7], 2.0)
    nudged = bs.rows_match(saved, rebuilt, bs.PUBLISHED_ARMS)
    rows = {f"{arm}|S1": rng.random(24) for arm in bs.SEED_ARMS}
    rows.update({arm: rng.random(24) for arm in bs.SEED_FREE_ARMS})
    contrasts = bs.seed_contrasts(rows, "S1")
    check("50_seed_gate_exact_and_contrast_directions",
          all(v["equal"] for v in fine.values()) and not nudged["KNN|20|FULL"]["equal"]
          and sum(not v["equal"] for v in nudged.values()) == 1
          and np.array_equal(contrasts["PRIMARY: BASE+CED - BASE"], rows["CED|FULL|S1"] - rows["BASE|S1"])
          and np.array_equal(contrasts["SECONDARY: BASE+kNN20 - BASE+CED"], rows["KNN|20|FULL|S1"] - rows["CED|FULL|S1"])
          and np.array_equal(contrasts["SECONDARY: CED alone - BASE+CED"], rows["CED|EFFECT"] - rows["CED|FULL|S1"]),
          f"{sum(not v['equal'] for v in nudged.values())} arm(s) flagged after one ulp")


def test_seed_checkpoint_hash_is_checked():
    """The seed's checkpoint is the one the frozen rule chose, and its recorded hash is checked. A
    renamed or retrained file under the same path must stop the run."""
    import hashlib
    import json
    import tempfile

    from gene_open_inverse.revision_v1 import programme_base_seeds as bs

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "epoch_008.pt"
        checkpoint.write_bytes(b"weights")
        good = {"selected": {"CLEAN_BASE": {"checkpoint": str(checkpoint), "epoch": 8,
                                            "sha256": hashlib.sha256(b"weights").hexdigest(),
                                            "G_select_MBRU_median": 0.28}}}
        select = Path(tmp) / "select.json"
        select.write_text(json.dumps(good))
        chosen = bs.resolve_checkpoint(select)
        checkpoint.write_bytes(b"retrained")
        try:
            bs.resolve_checkpoint(select)
            refused = False
        except AssertionError:
            refused = True
    check("51_seed_checkpoint_hash_is_checked", chosen["epoch"] == 8 and refused,
          f"epoch {chosen['epoch']}, tampered file refused {refused}")


def test_seed_summary_reproduces_saved_summary():
    """The published seed's statistics must equal the saved P1-6 summary entry by entry, through
    the same bootstrap; otherwise a seed contrast could differ from the record by construction."""
    import json
    import tempfile
    from types import SimpleNamespace

    from gene_open_inverse.revision_v1 import disease_targets as dt
    from gene_open_inverse.revision_v1 import programme_base_seeds as bs
    from gene_open_inverse.revision_v1 import programme_targets as pt

    arms = ["MEASURED", "MEMBER", "CED|EFFECT", "CED|EVAL|s1.0", f"KNN|{pt.PRIMARY_K}|EVAL|s1.0"]
    for scale in pt.SCALES:
        arms += [f"BASE|s{scale}", f"CED|FULL|s{scale}", f"KNN|{pt.PRIMARY_K}|FULL|s{scale}"]
    for k in pt.KS:
        arms.append(f"KNN|{k}|EFFECT")
        if k != pt.PRIMARY_K:
            arms.append(f"KNN|{k}|FULL|s1.0")
    rng = np.random.default_rng(83)
    sets = np.asarray(["S1", "S2", "S3", "S4", "S5", "S6"])
    labels = np.repeat(sets, 2)
    signs = np.tile(pt.SIGNS, sets.size)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "registry.json").write_text(json.dumps({"included": sets.tolist()}))
        for held in pt.HELD:
            rows = {arm: rng.standard_normal(2 * labels.size) for arm in arms}
            with (out / f"rows_{held}.npz").open("xb") as stream:
                np.savez(stream, set=np.concatenate([labels, labels]), sign=np.concatenate([signs, signs]),
                         view=np.repeat([0, 1], labels.size), **rows)
        pt.stage_summarize(SimpleNamespace(output_dir=str(out)))
        saved = json.loads((out / "summary.json").read_text())
        pooled = dt.load_rows(out)
    mine_rows = {f"{arm}|{bs.PUBLISHED}": pooled["rows"][saved_name] for arm, saved_name in bs.PUBLISHED_ARMS.items()
                 if arm in bs.SEED_ARMS}
    mine_rows.update({arm: pooled["rows"][saved_name] for arm, saved_name in bs.PUBLISHED_ARMS.items()
                      if arm in bs.SEED_FREE_ARMS})
    mine = dict(pooled, rows=mine_rows)
    results, levels = bs.summarize_seed(mine, pooled["labels"], bs.PUBLISHED)
    verdict = bs.compare_to_saved(results, levels, saved)
    broken = dict(mine_rows)
    broken[f"KNN|5|FULL|{bs.PUBLISHED}"] = broken[f"KNN|5|FULL|{bs.PUBLISHED}"] + 1e-9
    results_b, levels_b = bs.summarize_seed(dict(pooled, rows=broken), pooled["labels"], bs.PUBLISHED)
    verdict_b = bs.compare_to_saved(results_b, levels_b, saved)
    check("52_seed_summary_reproduces_saved_summary",
          verdict["equal"] and verdict["checked_contrasts"] == 6 and verdict["checked_levels"] == 9
          and not verdict_b["equal"],
          f"{verdict['checked_contrasts']} contrasts, {verdict['checked_levels']} levels, "
          f"perturbed run flagged {not verdict_b['equal']}")


def main():
    for test in (test_grouped_folds_never_split_an_identity, test_grouped_folds_ignore_row_order,
                 test_fold_basis_sees_training_rows_only, test_same_penalty_gives_identical_predictor,
                 test_eval_pool_fusion, test_proximity_anchors_come_from_the_pool_by_score,
                 test_complex_accession_parser, test_deterministic_knn_ignores_summation_noise,
                 test_deterministic_knn_is_the_frozen_estimator, test_identical_effects_tie_exactly,
                 test_community_folds_keep_modules_whole_and_match_sizes,
                 test_forward_baseline_is_matched_and_masked,
                 test_blas_free_cosine_is_the_frozen_cosine,
                 test_programme_utility_removes_own_gene, test_programme_registry_reads_k562_only,
                 test_programme_grading_matches_frozen_and_signs_flip,
                 test_centred_forward_target_uses_fit_rows_only, test_redundancy_count_bounds,
                 test_rank_concordance_drops_own_column, test_programme_proximity_leaves_own_gene_out,
                 test_utilities_reduce_to_frozen_forms, test_common_axis_reads_training_packs_only,
                 test_programme_score_is_signed_mean_without_own_gene, test_strength_arms_ignore_the_goal,
                 test_v2_memory_reduces_to_predict_det, test_v2_combined_cosine_and_reliability,
                 test_v2_inner_never_loads_held_pack, test_v2_reliability_from_training_rows_only,
                 test_v2_selection_prefers_the_knn_equivalent_on_ties,
                 test_kb_feature_atlas_is_the_frozen_atlas, test_kb_masked_knn_never_reads_a_masked_response,
                 test_kb_genept_lookup_and_safe_unpickler, test_kb_feature_swap_touches_only_features,
                 test_kb_exposure_mask_covers_every_own_response, test_kb_fit_identities_match_the_ridge_pool,
                 test_disease_parsing_and_matching, test_disease_direction_is_the_programme_vector,
                 test_disease_clusters_join_id_name_and_series, test_disease_summary_reproduces_programme_summary,
                 test_overlap_agreement_definitions, test_overlap_top_list_is_the_graded_list,
                 test_overlap_normalization_acts_only_through_the_weight_ratio,
                 test_overlap_gate_is_exact, test_seed_arms_change_only_the_base,
                 test_seed_gate_and_contrasts, test_seed_checkpoint_hash_is_checked,
                 test_seed_summary_reproduces_saved_summary):
        test()
    failed = [name for name, ok, _ in RESULTS if not ok]
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
