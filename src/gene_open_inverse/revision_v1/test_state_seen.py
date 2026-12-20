"""Tests for ``state_seen``: each targets a failure that would otherwise look like a valid result."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gene_open_inverse.four_context_v1 import evaluate as ev  # noqa: E402
try:
    from gene_open_inverse.revision_v1 import state_seen as ss  # noqa: E402
except ImportError:  # the 4090 run directory keeps the module beside its tests, outside the package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import state_seen as ss  # noqa: E402


def test_unpickler_refuses_code_execution(tmp_path):
    """var_dims.pkl comes from a hub: a payload that imports ``os.system`` must be refused, not run."""
    class Payload:
        def __reduce__(self):
            import os
            return (os.system, ("echo should-not-run",))
    path = tmp_path / "var_dims.pkl"
    path.write_bytes(pickle.dumps({"gene_names": ["A"], "x": Payload()}))
    with pytest.raises(pickle.UnpicklingError):
        ss.load_var_dims(tmp_path)


def test_unpickler_reads_plain_metadata(tmp_path):
    (tmp_path / "var_dims.pkl").write_bytes(pickle.dumps({"gene_names": ["A", "B"], "pert_dim": 3, "arr": np.arange(3)}))
    loaded = ss.load_var_dims(tmp_path)
    assert loaded["gene_names"] == ["A", "B"] and loaded["pert_dim"] == 3


def test_out_of_vocabulary_candidate_keeps_a_column_and_scores_zero():
    """A candidate State cannot represent stays in the pool with a zero effect and scores exactly 0."""
    rng = np.random.default_rng(0)
    query = [rng.standard_normal((4, 12)), rng.standard_normal((4, 12))]
    effect = rng.standard_normal((6, 12))
    effect[2] = 0.0
    cosine = ev.effect_cosine(query, effect, 0)
    assert cosine.shape == (4, 6)
    assert np.all(cosine[:, 2] == 0.0)
    assert np.all(np.abs(cosine[:, [0, 1, 3, 4, 5]]) > 0)


def test_hvg_restriction_cannot_change_a_state_ranking():
    """STATE's effect is zero off the HVGs, so scoring on the HVGs only rescales each query row by one
    constant; the fused z-score is unchanged.  (S2's invariance claim.)"""
    rng = np.random.default_rng(1)
    genes, queries, pool = 40, 5, 30
    where = np.sort(rng.choice(genes, 12, replace=False))
    query = [rng.standard_normal((queries, genes)) for _ in range(2)]
    effect = np.zeros((pool, genes))
    effect[:, where] = rng.standard_normal((pool, where.size))
    effect[7] = 0.0
    base = rng.standard_normal((queries, pool))
    full = ev.fuse(base, ev.effect_cosine(query, effect, 1))
    restricted = ev.fuse(base, ev.effect_cosine([q[:, where] for q in query], effect[:, where], 1))
    assert np.abs(full - restricted).max() < 1e-12


def test_effects_are_pert_minus_nontargeting_on_the_hvg_only(tmp_path):
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    from scipy import sparse
    genes = np.asarray([f"G{i}" for i in range(10)])
    hvg = genes[[2, 5, 7]]
    labels = [ss.CONTROL_LABEL] * 4 + ["P1"] * 4 + ["P2"] * 4
    names = [f"c{i}" for i in range(12)]
    obs = pd.DataFrame({ss.PERT_COL: labels, ss.BATCH_COL: "1", ss.CELL_COL: "x"}, index=names)
    given = np.tile(np.asarray([1.0, 2.0, 3.0], dtype=np.float32), (12, 1))
    predicted = given.copy()
    predicted[4:8] += np.asarray([0.5, -1.0, 2.0], dtype=np.float32)
    predicted[8:12] += np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    predicted[:4] += 0.25
    for name, matrix in (("in", given), ("out", predicted)):
        data = anndata.AnnData(X=sparse.csr_matrix((12, 3), dtype=np.float32), obs=obs, var=pd.DataFrame(index=hvg))
        data.obsm[ss.EMBED_KEY] = matrix
        data.write_h5ad(tmp_path / f"{name}.h5ad")
    built = ss.effects_from_output(tmp_path / "out.h5ad", tmp_path / "in.h5ad", hvg, genes)
    assert built["perturbations"].tolist() == ["P1", "P2"]
    assert np.allclose(built["hvg_delta"], [[0.25, -1.25, 1.75], [-0.25, 0.75, -0.25]])
    assert np.count_nonzero(built["effect"][:, [0, 1, 3, 4, 6, 8, 9]]) == 0
    assert np.allclose(built["effect"][:, [2, 5, 7]], built["hvg_delta"])


def test_effects_refuse_an_output_that_is_not_row_aligned_with_its_input(tmp_path):
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    from scipy import sparse
    hvg = np.asarray(["G0", "G1"])
    for name, order in (("in", ["a", "b", "c"]), ("out", ["a", "c", "b"])):
        obs = pd.DataFrame({ss.PERT_COL: [ss.CONTROL_LABEL, "P", "P"], ss.BATCH_COL: "1", ss.CELL_COL: "x"}, index=order)
        data = anndata.AnnData(X=sparse.csr_matrix((3, 2), dtype=np.float32), obs=obs, var=pd.DataFrame(index=hvg))
        data.obsm[ss.EMBED_KEY] = np.ones((3, 2), dtype=np.float32)
        data.write_h5ad(tmp_path / f"{name}.h5ad")
    with pytest.raises(RuntimeError):
        ss.effects_from_output(tmp_path / "out.h5ad", tmp_path / "in.h5ad", hvg, np.asarray(["G0", "G1", "G2"]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
