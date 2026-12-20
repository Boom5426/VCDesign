"""A STRING-kNN predictor whose output does not depend on the BLAS build.

The frozen ``knowledge_baselines_v1.string_knn.predict`` takes the top k neighbours with
``argpartition`` on a float32 BLAS product and averages with a BLAS ``einsum``. Near-tied
similarities (gap below 1e-6) then resolve differently on different BLAS builds, which changed
the neighbour set of 1 to 18 eligible candidates per context and k (revision tie check,
2026-11-06). This keeps the frozen estimator (same atlas, same masking, same k, same
positive-cosine weights, same raw or unit response) and changes only the numerics:

1. similarities in float64, rounded to ``PRECISION`` so that summation-order noise (about
   1e-15) cannot change them;
2. neighbours ordered by rounded similarity, ties broken by atlas position (atlas ids are
   sorted, so this is gene-id order);
3. the weighted average formed with an explicit product and ``np.sum`` in float64, with no
   BLAS call;
4. the effect cosine formed with numpy's einsum loop, with no BLAS call (``cosine_det``).
"""
from __future__ import annotations

import numpy as np

PRECISION = 9   # decimal places kept in each similarity
EFFECT_DECIMALS = 12   # decimal places kept in an effect before its cosine is taken


def neighbours(similarity: np.ndarray, k: int) -> np.ndarray:
    """Top-k columns per row by rounded similarity, ties by column index."""
    columns = np.broadcast_to(np.arange(similarity.shape[1]), similarity.shape)
    order = np.lexsort((columns, -similarity), axis=1)
    return order[:, :k]


def predict_det(x: np.ndarray, present: np.ndarray, train: dict, k: int, mode: str,
                batch: int = 16) -> np.ndarray:
    """Positive-cosine weighted response average, zero for candidates without STRING."""
    response = np.asarray(train[f"response_{mode}"], dtype=np.float64)
    atlas_x = np.asarray(train["x"], dtype=np.float64)
    out = np.zeros((x.shape[0], response.shape[1]), dtype=np.float64)
    legal = np.flatnonzero(present)
    if not legal.size or not train["ids"].size:
        return out
    k = min(k, atlas_x.shape[0])
    for start in range(0, legal.size, batch):
        rows = legal[start:start + batch]
        sims = np.round(np.asarray(x[rows], dtype=np.float64) @ atlas_x.T, PRECISION)
        top = neighbours(sims, k)
        weights = np.maximum(np.take_along_axis(sims, top, axis=1), 0.0)
        denom = weights.sum(axis=1)
        good = denom > 0
        if good.any():
            stacked = response[top[good]] * weights[good][:, :, None]
            out[rows[good]] = stacked.sum(axis=1) / denom[good, None]
    return out


def effect_cosine_det(responses: np.ndarray, effect: np.ndarray, view: int) -> np.ndarray:
    """``four_context_v1.evaluate.effect_cosine`` computed once per distinct effect row.

    At small k many candidates share one neighbour set and so one predicted effect. Their
    cosines must then tie exactly, so that the ranking's own tie rule (candidate id) decides,
    not the rounding of a BLAS product, which differs by build and by column position.
    """
    from ..four_context_v1 import evaluate as ev

    # Candidates that share a neighbour set differ only by w * r / w rounding (about 1e-16);
    # rounding to EFFECT_DECIMALS merges them so that their cosines tie exactly.
    rounded = np.round(np.asarray(effect, dtype=np.float64), EFFECT_DECIMALS)
    distinct, inverse = np.unique(rounded, axis=0, return_inverse=True)
    return cosine_det(responses, distinct, view)[:, np.ravel(inverse)]


def cosine_det(responses: np.ndarray, effect: np.ndarray, view: int) -> np.ndarray:
    """``four_context_v1.evaluate.effect_cosine`` with the product formed outside BLAS.

    Effect rows that differ only beyond ``EFFECT_DECIMALS`` survive the merge above as distinct
    rows with near-identical cosines. A BLAS product orders those by build-specific rounding
    (revision det3 check, 2026-11-07: k = 1 effect-only rows in RPE1 and HepG2). numpy's own
    einsum loop (``optimize=False``) does not call BLAS, so the order is fixed by the inputs.
    """
    from ..four_context_v1 import evaluate as ev

    direction = ev.unit(np.asarray(responses[view], dtype=np.float64))
    predicted = ev.unit(np.asarray(effect, dtype=np.float64))
    cosine = np.einsum("qg,cg->qc", direction, predicted, optimize=False)
    cosine[:, np.linalg.norm(effect, axis=1) <= 0.0] = 0.0
    return cosine
