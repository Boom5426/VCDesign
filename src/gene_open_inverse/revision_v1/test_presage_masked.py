"""Tests for ``presage_masked`` and ``presage_nscc``: each targets a failure that would otherwise look like a valid result.

The tests that need the released PRESAGE classes read the clone from ``PRESAGE_SRC`` and skip without it.
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gene_open_inverse.four_context_v1 import evaluate as ev  # noqa: E402
from gene_open_inverse.open_vocab_generalization_v1 import masking as mk  # noqa: E402
from gene_open_inverse.revision_v1 import presage_masked as pm  # noqa: E402
from gene_open_inverse.revision_v1 import presage_nscc as pn  # noqa: E402

GENES = 12


def make_pack(name: str, ids: list, seed: int, absent: tuple = (), zero_response: tuple = ()) -> SimpleNamespace:
    rng = np.random.default_rng(seed)
    n = len(ids)
    responses = rng.normal(size=(2, n, GENES)).astype(np.float32)
    for row in zero_response:
        responses[:, row] = 0.0
    present = np.ones(n, dtype=bool)
    present[list(absent)] = False
    return SimpleNamespace(name=name, ids=np.asarray(ids, dtype=str), fit_mask=np.ones(n, dtype=bool),
                           features=rng.normal(size=(n, 4)).astype(np.float32), responses=responses,
                           sources=rng.normal(size=(2, n, GENES)).astype(np.float32), present=present)


def synthetic(tmp_path: Path):
    """Three training contexts and a held RPE1 axis with identities that no training context measured."""
    packs = {"K562": make_pack("K562", [f"G{i:03d}" for i in range(60)], 1, absent=(3,), zero_response=(7,)),
             "HepG2": make_pack("HepG2", [f"G{i:03d}" for i in range(0, 20)], 2),
             "Jurkat": make_pack("Jurkat", [f"G{i:03d}" for i in range(10, 40)], 3)}
    held_ids = np.asarray([f"G{i:03d}" for i in range(5, 50)] + ["NEW1", "NEW2"], dtype=str)
    held_present = np.ones(held_ids.size, dtype=bool)
    held_present[4] = False
    full = pm.hn.training_pool(packs, ("K562", "HepG2", "Jurkat"))
    eligible = pm.eligibility(held_ids, held_present, full)
    folds = mk.fold_assignment(held_ids)
    c018 = tmp_path / "c018"
    c018.mkdir()
    np.savez(c018 / "effects_RPE1.npz", eligible=eligible, folds=folds)
    return packs, held_ids, held_present, eligible, folds, c018


# ---------------------------------------------------------------------------------------- G1
def test_fold_models_train_on_the_p13_rows_key_for_key(tmp_path):
    """A fold model must see the seen rows minus the fold's identities, in the same order, with the same responses."""
    packs, held_ids, held_present, eligible, folds, c018 = synthetic(tmp_path)
    result = pm.export_bundle(packs, "RPE1", held_ids, held_present, c018)
    training = ("K562", "HepG2", "Jurkat")
    for fold in range(5):
        removed = held_ids[eligible & (folds == fold)]
        pool = mk.masked_training_pool(packs, training, removed)
        usable = np.asarray(pool["present"], dtype=bool) & (np.linalg.norm(pool["responses"], axis=1) > 0)
        member = result["member"][fold + 1]
        assert np.array_equal(result["keys"][member], pool["keys"][usable])
        assert np.array_equal(result["responses"][member], pool["responses"][usable])
        assert not set(result["identities"][member]) & set(removed.tolist())
    assert result["counts"]["seen"]["rows"] == result["keys"].size
    keys = result["keys"].tolist()
    assert "K562|G007" not in keys, "a row with an all-zero response must not be a training row"
    assert "HepG2|G007" in keys and "K562|G003" not in keys, "same gene in another context stays; a row without a modality goes"


def test_a_fold_candidate_is_never_a_training_identity_of_its_own_model(tmp_path):
    """The masked candidate has no response row in the model that scores it, in any training context."""
    packs, held_ids, held_present, eligible, folds, c018 = synthetic(tmp_path)
    result = pm.export_bundle(packs, "RPE1", held_ids, held_present, c018)
    for fold in range(5):
        scored = set(held_ids[result["candidates"][f"fold{fold}"]].tolist())
        trained_on = set(result["identities"][result["member"][fold + 1]].tolist())
        assert scored and not scored & trained_on
    seen_scored = set(held_ids[result["candidates"]["seen"]].tolist())
    assert not (seen_scored & set(held_ids[eligible].tolist()))


def test_export_refuses_another_eligible_set_than_c018(tmp_path):
    packs, held_ids, held_present, eligible, folds, c018 = synthetic(tmp_path)
    flipped = eligible.copy()
    flipped[np.flatnonzero(eligible)[0]] = False
    np.savez(c018 / "effects_RPE1.npz", eligible=flipped, folds=folds)
    with pytest.raises(AssertionError, match="eligible set differs"):
        pm.export_bundle(packs, "RPE1", held_ids, held_present, c018)


# ---------------------------------------------------------------------------------------- G3
def test_export_takes_the_held_context_as_identities_only(tmp_path):
    packs, held_ids, held_present, eligible, folds, c018 = synthetic(tmp_path)
    packs_with_held = dict(packs, RPE1=make_pack("RPE1", held_ids.tolist(), 9))
    with pytest.raises(AssertionError, match="exactly"):
        pm.export_bundle(packs_with_held, "RPE1", held_ids, held_present, c018)


def test_held_axis_loader_opens_only_ids_and_present(tmp_path, monkeypatch):
    path = tmp_path / "RPE1.npz"
    np.savez(path, ids=np.asarray(["A", "B"]), present=np.asarray([True, False]),
             responses=np.full((2, 2, 3), 777.0, dtype=np.float32), query_responses=np.full((2, 1, 3), 777.0))
    opened = []
    real_load = np.load

    class Spy:
        def __init__(self, store):
            self.store = store

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.store.close()

        def __getitem__(self, key):
            opened.append(key)
            return self.store[key]

    monkeypatch.setattr(pm.np, "load", lambda *a, **k: Spy(real_load(*a, **k)))
    ids, present = pm.load_held_axis(tmp_path, "RPE1")
    assert sorted(opened) == ["ids", "present"] and ids.tolist() == ["A", "B"] and present.tolist() == [True, False]


# ---------------------------------------------------------------------------------------- G4
def fake_predictions(ids, eligible, folds, genes=GENES, masked=()):
    out = {}
    for name, columns in pm.model_candidates(ids, eligible, folds).items():
        block = np.ones((columns.size, genes), dtype=np.float32) * (1 + len(out))
        flag = np.zeros(columns.size, dtype=bool)
        for position in masked:
            if position < columns.size:
                flag[position] = True
        out[name] = {"pred_ids": ids[columns], "pred": block, "all_masked": flag}
    return out


def test_every_column_is_scored_by_exactly_one_model(tmp_path):
    _, ids, _, eligible, folds, _ = synthetic(tmp_path)
    effect, masked = pm.assemble_effect(ids, fake_predictions(ids, eligible, folds), eligible, folds, GENES)
    assert effect.shape == (ids.size, GENES) and (np.linalg.norm(effect, axis=1) > 0).all() and not masked.any()
    broken = fake_predictions(ids, eligible, folds)
    broken["fold2"]["pred_ids"] = broken["fold2"]["pred_ids"][:-1]
    broken["fold2"]["pred"] = broken["fold2"]["pred"][:-1]
    broken["fold2"]["all_masked"] = broken["fold2"]["all_masked"][:-1]
    with pytest.raises(AssertionError, match="G4"):
        pm.assemble_effect(ids, broken, eligible, folds, GENES)
    swapped = fake_predictions(ids, eligible, folds)
    swapped["fold0"], swapped["fold1"] = swapped["fold1"], swapped["fold0"]
    with pytest.raises(AssertionError, match="G4"):
        pm.assemble_effect(ids, swapped, eligible, folds, GENES)


def test_candidate_with_no_knowledge_source_scores_zero_not_the_constant_answer(tmp_path):
    """The network returns one constant vector for a candidate with every source masked; it must not be ranked."""
    _, ids, _, eligible, folds, _ = synthetic(tmp_path)
    predictions = fake_predictions(ids, eligible, folds, masked=(0,))
    effect, masked = pm.assemble_effect(ids, predictions, eligible, folds, GENES)
    assert masked.sum() == 6
    assert (np.linalg.norm(effect[masked], axis=1) == 0).all()
    queries = np.random.default_rng(0).normal(size=(2, 3, GENES))
    assert (ev.effect_cosine(queries, effect, 0)[:, masked] == 0).all()


def formal_records(bundle_sha: str = "b" * 64) -> dict:
    record = {"max_epochs": 1000, "bundle_sha256": bundle_sha, "static_sha256": "s" * 64, "gat_forward": "batched", "code_sha256": "k" * 64,
              "presage": {"presage_py_sha256": "p" * 64}, "released_config": {"sha256": {"singles_config.json.gz": "c" * 64}}}
    return {name: dict(record) for name in pm.MODELS}


def test_a_capped_timing_run_or_a_foreign_bundle_is_never_graded():
    """The planning session's rule: smoke predictions are never graded, compared with CED or reused."""
    manifest = {"bundle_sha256": "b" * 64}
    assert pm.check_provenance(formal_records(), manifest)["static_sha256"] == "s" * 64
    capped = formal_records()
    capped["fold3"]["max_epochs"] = 60
    with pytest.raises(AssertionError, match="timing run"):
        pm.check_provenance(capped, manifest)
    with pytest.raises(AssertionError, match="another|other than"):
        pm.check_provenance(formal_records("a" * 64), manifest)
    mixed = formal_records()
    mixed["seen"]["static_sha256"] = "t" * 64
    with pytest.raises(AssertionError, match="differ"):
        pm.check_provenance(mixed, manifest)
    other_code = formal_records()
    other_code["fold4"]["code_sha256"] = "z" * 64
    with pytest.raises(AssertionError, match="differ"):
        pm.check_provenance(other_code, manifest)
    other_graph_layer = formal_records()
    other_graph_layer["fold2"]["gat_forward"] = "loop"
    with pytest.raises(AssertionError, match="differ"):
        pm.check_provenance(other_graph_layer, manifest)
    unverified = formal_records()
    unverified["fold1"]["released_config"] = {}
    with pytest.raises(AssertionError, match="release configuration"):
        pm.check_provenance(unverified, manifest)


def test_prediction_specificity_separates_one_generic_answer_from_distinct_ones():
    same = np.tile(np.arange(1.0, GENES + 1), (20, 1))
    distinct = np.eye(GENES)[:10]
    assert pm.prediction_specificity(same, np.arange(20)) == pytest.approx(1.0)
    assert pm.prediction_specificity(distinct, np.arange(10)) < 0.4


# ------------------------------------------------------------------------------------ knowledge table
def test_msigdb_set_nodes_named_for_the_screens_are_dropped_and_listed():
    """The released MSigDB files are node embeddings: gene sets are index rows, not named columns."""
    import pandas as pd
    index = ["TP53", "MYC", "REACTOME_APOPTOSIS", "REPLOGLE_K562_ESSENTIAL_UP", "nadig_hepg2_signature",
             "HALLMARK_MYC", "GSE_PERTURB_SEQ_X", "MY_CRISPRI_SET", "ESSENTIAL_RPE1_GENES", "ESSENTIAL_GENES_GENERIC"]
    frame = pd.DataFrame(np.ones((len(index), 3)), index=index, columns=["0", "1", "2"])
    source = "pathway_embeddings/c2.cgp.v2023.2.Hs.symbols"
    kept, record = pn.drop_leaky_sets(frame, source)
    assert record["rows_removed"] == ["REPLOGLE_K562_ESSENTIAL_UP", "nadig_hepg2_signature", "GSE_PERTURB_SEQ_X",
                                      "MY_CRISPRI_SET", "ESSENTIAL_RPE1_GENES"]
    assert kept.index.tolist() == ["TP53", "MYC", "REACTOME_APOPTOSIS", "HALLMARK_MYC", "ESSENTIAL_GENES_GENERIC"]
    assert record["set_nodes_in_index"] == 8 and record["columns_are_names"] is False and record["columns_removed"] == []
    named = pd.DataFrame(np.ones((2, 3)), index=["A", "B"], columns=["REPLOGLE_X", "REACTOME_Y", "NADIG_Z"])
    kept_columns, record_columns = pn.drop_leaky_sets(named, source)
    assert kept_columns.columns.tolist() == ["REACTOME_Y"] and record_columns["columns_are_names"] is True
    for other in ("other_embeddings/GenePT_ada", "pathway_embeddings/stringdb.human.high"):
        same, nothing = pn.drop_leaky_sets(frame, other)
        assert same.shape == frame.shape and nothing == {"applies": False}


def test_reduction_is_the_declared_centre_scale_pca_zero_pad():
    import pandas as pd
    rng = np.random.default_rng(0)
    table_ids = np.asarray([f"G{i:02d}" for i in range(30)] + ["ABSENT"], dtype=str)
    values = rng.normal(size=(25, 6)).astype(np.float32)
    values[:, 2] = 3.0                                    # no variance: dropped before the noise term
    frame = pd.DataFrame(values, index=[f"G{i:02d}" for i in range(25)] + [], columns=list("abcdef"))
    out, record = pn.reduce_source(frame, table_ids)
    assert out.shape == (31, pn.N_EMB) and record["features_kept"] == 5 and record["n_components"] == 4
    assert (out[25:] == 0).all(), "identities absent from the source must stay zero (masked)"
    assert (out[:25, 4:] == 0).all(), "components beyond the PCA rank are zero padded"
    assert np.allclose(np.linalg.norm(out[:25, :4], axis=0), 1.0, atol=1e-5)
    again, _ = pn.reduce_source(frame, table_ids)
    assert np.array_equal(out, again), "a fixed seed must make the reduction repeatable"


def test_transpose_source_uses_exactly_the_rows_it_is_given():
    rng = np.random.default_rng(1)
    genes = np.asarray([f"G{i:02d}" for i in range(8)], dtype=str)
    table_ids = np.asarray(sorted(genes.tolist() + ["NOT_A_READOUT_GENE"]), dtype=str)
    rows = rng.normal(size=(20, 8))
    first = pn.transpose_source(rows, genes, table_ids)
    again = pn.transpose_source(rows, genes, table_ids)
    extra = pn.transpose_source(np.vstack([rows, rng.normal(size=(1, 8)) * 50]), genes, table_ids)
    assert np.array_equal(first, again) and not np.allclose(first, extra)
    assert (first[list(table_ids).index("NOT_A_READOUT_GENE")] == 0).all()


def test_table_normalization_and_mask_follow_the_released_constructor():
    table = np.zeros((6, 4, 2), dtype=np.float32)
    table[:5, :, 0] = np.arange(1, 5) * np.arange(1, 6)[:, None]
    table[:2, :, 1] = 1.0                                  # more than half of the rows are absent: median norm is 0
    scaled = pn.normalize_table(table)
    norms = np.linalg.norm(table[:, :, 0].astype(np.float64), axis=1)
    assert np.allclose(scaled[:, :, 0], table[:, :, 0] / np.median(norms))
    assert np.array_equal(scaled[:, :, 1], table[:, :, 1]), "a zero median norm is replaced by one"
    assert pn.source_mask(scaled).shape == (6, 1, 2) and not pn.source_mask(scaled)[5].any()


# -------------------------------------------------------------------------------------------- pickles
def test_unpickler_refuses_code_execution_and_reads_a_dataframe(tmp_path):
    import pandas as pd

    class Payload:
        def __reduce__(self):
            return (os.system, ("echo should-not-run",))

    bad = tmp_path / "bad.pkl"
    bad.write_bytes(pickle.dumps(Payload()))
    with pytest.raises(pickle.UnpicklingError):
        pn.load_pickle(bad)
    frame = pd.DataFrame(np.arange(6, dtype=np.float32).reshape(3, 2), index=["A", "B", "C"], columns=["x", "y"])
    good = tmp_path / "good.pkl"
    good.write_bytes(pickle.dumps(frame))
    loaded = pn.load_pickle(good)
    assert loaded.equals(frame)


# ------------------------------------------------------------------------------- released configuration
RELEASED_DEFAULTS = {"data.batch_size": 16, "model.lr": 0.0024, "model.weight_decay": 2.17e-13,
                     "model.item_hidden_size": 512, "model.item_nlayers": 0, "model.pathway_item_hidden_size": 128,
                     "model.pathway_item_nlayers": 2, "model.pathway_weight_type": "gat", "model.pool_nlayers": 2,
                     "model.softmax_temperature": 0.15, "model.gat_weight": 0.85, "model.batch_norm": True,
                     "model.n_nmf_embedding": 128, "training.max_epochs": 10000}
RELEASED_SINGLES = {"model_softmax_temperature": 0.1, "training_max_epochs": 1000, "model_item_hidden_size": 512,
                    "model_pathway_item_hidden_size": 128, "model_pathway_item_nlayers": 2, "model_pool_nlayers": 2,
                    "model_gat_weight": 0.85, "model_batch_norm": True, "model_n_nmf_embedding": 128,
                    "model_item_nlayers": 0, "model_pathway_weight_type": "gat"}
RELEASED_K562_GW = {"data_batch_size": 256, "model_item_hidden_size": 1024, "model_lr": 0.00135,
                    "model_pathway_item_hidden_size": 256, "model_pathway_item_nlayers": 3, "model_weight_decay": 1e-15}


def write_configs(directory: Path, defaults=None, singles=None, dataset=None) -> Path:
    import gzip
    import json
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in zip(pn.RELEASED_CONFIG_FILES, (defaults or RELEASED_DEFAULTS, singles or RELEASED_SINGLES,
                                                       dataset or RELEASED_K562_GW)):
        with gzip.open(directory / name, "wt") as stream:
            json.dump(content, stream)
    return directory


def test_training_settings_are_the_released_k562_genome_wide_run_unmixed(tmp_path):
    """Not the argparse defaults and not a per-dataset config of an essential screen."""
    record = pn.verify_released_config(write_configs(tmp_path / "ok"))
    effective = record["effective"]
    assert effective["model.lr"] == 0.00135 and effective["model.weight_decay"] == 1e-15
    assert effective["data.batch_size"] == 256 and effective["model.item_hidden_size"] == 1024
    assert effective["model.pathway_item_hidden_size"] == 256 and effective["model.pathway_item_nlayers"] == 3
    assert effective["model.softmax_temperature"] == 0.1 and effective["training.max_epochs"] == 1000
    assert set(record["sha256"]) == set(pn.RELEASED_CONFIG_FILES)
    assert (pn.LEARNING_RATE, pn.WEIGHT_DECAY, pn.BATCH) == (0.00135, 1e-15, 256)


@pytest.mark.parametrize("layer, key, value", [
    ("dataset", "model_lr", 0.0024),                       # the argparse default instead of the released value
    ("dataset", "data_batch_size", 16),                    # an essential-screen batch size
    ("dataset", "model_pathway_item_nlayers", 2),
    ("singles", "model_softmax_temperature", 0.15),        # the default instead of the singles value
    ("singles", "training_max_epochs", 10000)])
def test_a_value_that_differs_from_the_released_files_stops_the_run(tmp_path, layer, key, value):
    singles, dataset = dict(RELEASED_SINGLES), dict(RELEASED_K562_GW)
    {"singles": singles, "dataset": dataset}[layer][key] = value
    with pytest.raises(AssertionError, match="differ from the released"):
        pn.verify_released_config(write_configs(tmp_path / "bad", singles=singles, dataset=dataset))


# ------------------------------------------------------------------------------- the assembled K562 tensor
def fake_cache(root: Path, table_ids: np.ndarray) -> Path:
    """Every released source as a tiny DataFrame, plus a decoy named like the assembled K562 tensor."""
    import pandas as pd
    rng = np.random.default_rng(0)
    for source in pn.RELEASED_SOURCES:
        path = root / f"{source}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        index = table_ids[:24].tolist() + (["SET_NODE_1", "SET_NODE_2"] if pn.is_msigdb(source) else [])
        pd.DataFrame(rng.normal(size=(len(index), 7)).astype(np.float32), index=index).to_pickle(path)
    decoy = root / ("pathway_embeddings/WeightedDeepset.sample.knowledge_experimental_128_Node2Vec_temp_replogle_k562_"
                    "essential_unfiltered.128.100.5.3.3.1.0.2.0.32.Node2Vec.5.embeddings.pkl")
    decoy.write_bytes(b"this is not a knowledge source")
    return root


def test_the_assembled_k562_tensor_is_never_opened_by_the_table_build(tmp_path, monkeypatch):
    import builtins
    table_ids = np.asarray([f"G{i:02d}" for i in range(30)], dtype=str)
    np.save(tmp_path / "table_ids.npy", table_ids)
    cache = fake_cache(tmp_path / "cache", table_ids)
    opened = []
    real_open, real_path_open = builtins.open, Path.open
    monkeypatch.setattr(builtins, "open", lambda file, *a, **k: (opened.append(str(file)), real_open(file, *a, **k))[1])
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: (opened.append(str(self)), real_path_open(self, *a, **k))[1])
    pn.run_build_static(SimpleNamespace(cache=str(cache), table_ids=str(tmp_path / "table_ids.npy"),
                                        output_dir=str(tmp_path / "static")))
    monkeypatch.undo()
    assert not [path for path in opened if "WeightedDeepset" in path], "the assembled K562 tensor was opened"
    assert {path for path in opened if path.endswith(".pkl")} == {str(cache / f"{s}.pkl") for s in pn.RELEASED_SOURCES}
    assert len(pn.RELEASED_SOURCES) == 40, "exactly the 40 released sources and nothing else is read"
    with np.load(tmp_path / "static" / "static_all.npz", allow_pickle=False) as store:
        assert store["table"].shape == (30, 128, 40) and store["names"].tolist() == list(pn.RELEASED_SOURCES)


def test_the_loader_refuses_the_assembled_k562_tensor_by_name(tmp_path):
    decoy = tmp_path / "WeightedDeepset.anything.embeddings.pkl"
    decoy.write_bytes(b"x")
    with pytest.raises(ValueError, match="never read"):
        pn.load_pickle(decoy)
    assert not any("WeightedDeepset" in source for source in pn.RELEASED_SOURCES)
    assert len(pn.arm_sources("STATIC")) == 35 and len(pn.arm_sources("EXP")) == 40


# ------------------------------------------------------------------------ released classes (need the clone)
def presage_or_skip():
    source = os.environ.get("PRESAGE_SRC", "")
    if not (Path(source) / "src" / "presage.py").exists():
        pytest.skip("PRESAGE clone not found; set PRESAGE_SRC")
    pytest.importorskip("torch_geometric")
    pytest.importorskip("scanpy")
    pytest.importorskip("pytorch_lightning")
    return pn.import_presage(source)[0]


def test_composition_equals_the_released_presage_forward_on_singles():
    """Our composition must be the released model: same parameters, same table normalization, same output."""
    import pandas as pd
    import torch
    presage = presage_or_skip()
    rng = np.random.default_rng(0)
    n_ids, sources, genes = 24, 5, 16
    raw = rng.normal(size=(n_ids, pn.N_EMB, sources)).astype(np.float32)
    raw[10:, :, 1] = 0.0                                   # source 1 absent for the last candidates
    raw[20:, :, :] = 0.0                                   # candidates 20 and up have no source at all

    class Stub:
        def __init__(self, datamodule, config):
            pass

        def _prep_inputs(self):
            return raw.astype(np.float64)

    presage.PrepareInputs = Stub
    names = [f"G{i:02d}" for i in range(n_ids)]
    dataset = SimpleNamespace(adata=SimpleNamespace(var=SimpleNamespace(index=pd.Index(names))),
                              indmtx=np.eye(8, n_ids), X=rng.normal(size=(8, genes)))
    datamodule = SimpleNamespace(batch_size=4, train_dataset=dataset, X_train_pca=None)
    config = dict(pn.CONFIG, added_singles_loss_scale=1.0, pca_dim=None, learnable_gene_embedding=False)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = presage.PRESAGE(config, datamodule, 1, genes).to(device)
    mine = pn.build_model(presage, raw.shape, genes).to(device)
    loop = pn.build_model(presage, raw.shape, genes, batched_gat=False).to(device)
    mine.load_state_dict(real.state_dict(), strict=True)
    loop.load_state_dict(real.state_dict(), strict=True)
    real.eval()
    mine.eval()
    loop.eval()
    assert np.allclose(real.gene_embeddings.cpu().numpy(), pn.normalize_table(raw), atol=1e-6)
    assert np.array_equal(real.mask.cpu().numpy(), pn.source_mask(pn.normalize_table(raw)))
    chosen = np.asarray([0, 3, 9, 12, 19, 21])
    onehot = torch.zeros(chosen.size, n_ids, device=real._device)
    onehot[torch.arange(chosen.size), torch.as_tensor(chosen)] = 1.0
    with torch.no_grad():
        released = real(onehot)[0]
        composed = mine(real.gene_embeddings[chosen], real.mask[chosen])
        looped = loop(real.gene_embeddings[chosen], real.mask[chosen])
    assert torch.allclose(released, looped, atol=1e-5), "composition with the released per-sample loop"
    assert torch.allclose(released, composed, atol=1e-5), "composition with the batched graph layer"


def test_batched_gat_pool_equals_the_released_per_sample_loop_in_value_and_gradient():
    """The one place the released code is not run as released: same function, tested value and gradient.

    The value is compared with the released LeakyReLU. Gradients are compared with an identity activation:
    an element within rounding of the LeakyReLU kink can take the other slope in one implementation, which
    moves a few gradient entries by their full size and is not a difference in the batching.
    """
    import copy
    import torch
    from torch import nn
    from types import MethodType
    presage = presage_or_skip()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch, hidden, sources = 7, pn.CONFIG["item_hidden_size"], 11
    for activation in ("leaky", "identity"):
        torch.manual_seed(0)
        released = presage.GATPool(sources, dict(pn.CONFIG, num_genes=8)).to(device)
        with torch.no_grad():                                # break the near-zero initial symmetry of the weights
            released.pathway_weight_vector.normal_(0, 1)
            released.pooled_vec.normal_(0, 1)
        if activation == "identity":
            released.activation = nn.Identity()
        batched = copy.deepcopy(released)
        batched.forward = MethodType(pn.batched_gat_forward, batched)
        mask = torch.rand(batch, 1, sources, device=device) > 0.4
        mask[0] = False                                      # a candidate with no source at all
        mask[1] = True
        x = torch.randn(batch, hidden, sources, device=device)
        x1, x2 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        for mode in ("eval", "train"):
            getattr(released, mode)()
            getattr(batched, mode)()
            y1, y2 = released(x1, mask), batched(x2, mask)
            assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-4), (activation, mode, float((y1 - y2).abs().max()))
        if activation == "leaky":
            continue
        weights = torch.randn_like(y1)
        (y1 * weights).sum().backward()
        (y2 * weights).sum().backward()
        assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-4), float((x1.grad - x2.grad).abs().max())
        named = dict(released.named_parameters())
        assert list(named) == [name for name, _ in batched.named_parameters()]
        for name, parameter in batched.named_parameters():
            assert torch.allclose(named[name].grad, parameter.grad, atol=1e-4, rtol=1e-4), name


def test_the_on_device_equivalence_check_passes_and_a_broken_forward_stops_the_run():
    """The check that opens the main job: it must pass on the real layer and fail on a wrong one."""
    import torch
    presage = presage_or_skip()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    good = pn.gat_equivalence(presage, device)
    assert good["failures"] == []
    assert set(good) >= {f"{arm}|{mode}|{act}" for arm in ("STATIC", "EXP") for mode in ("eval", "train")
                         for act in ("leaky", "identity")}
    assert all(good[key]["forward_relative"] < 1e-6 for key in good if key.count("|") == 2)

    def off_by_a_thousandth(self, tensor, mask):
        return pn.batched_gat_forward(self, tensor, mask) * 1.001

    bad = pn.gat_equivalence(presage, device, forward=off_by_a_thousandth)
    assert bad["failures"] and any("forward relative" in message for message in bad["failures"])


def test_training_restores_the_epoch_it_reports_as_best():
    """If the last epoch were kept instead of the best one, the reported validation MSE would not reproduce."""
    import torch
    presage = presage_or_skip()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    n_ids, sources, genes, rows = 40, 4, 10, 60
    table = rng.normal(size=(n_ids, pn.N_EMB, sources)).astype(np.float32)
    mask = torch.as_tensor(pn.source_mask(table), device=device)
    table_t = torch.as_tensor(pn.normalize_table(table), device=device)
    row_index = rng.integers(0, n_ids, size=rows)
    targets = torch.as_tensor(rng.normal(size=(rows, genes)).astype(np.float32), device=device)
    validation = np.zeros(rows, dtype=bool)
    validation[::6] = True
    entries = []
    model, record = pn.train_model(presage, table_t, mask, row_index, targets, validation, 3, device, 12,
                                   entries.append)
    curve = record["validation_curve"]
    assert record["best_epoch"] == int(np.argmin(curve)) + 1 and len(entries) == record["epochs_run"]
    index = torch.as_tensor(row_index[validation], device=device)
    with torch.no_grad():
        predicted = model(table_t[index], mask[index])
    mse = float(((predicted - targets[torch.as_tensor(np.flatnonzero(validation), device=device)]) ** 2).mean())
    assert mse == pytest.approx(record["best_validation_mse"], rel=1e-4)


# --------------------------------------------------------------------------------------------- summary
def test_contrasts_subtract_in_the_stated_direction():
    labels = np.asarray([f"Q{i % 12}" for i in range(48)])
    rng = np.random.default_rng(0)
    base = rng.normal(size=48)
    rows = {"BASE": base, "CED": base + 0.05, "CED_EVAL": base + 0.05, "CED_EFFECT": base + 0.02, "KNN": base + 0.08,
            "STATIC|FULL|mean": base + 0.10, "STATIC|EFFECT|mean": base + 0.03, "STATIC|EVAL|mean": base + 0.06}
    table = pm.contrast_table(rows, labels, "STATIC", "mean")
    assert table["BASE+STATIC - VCDesign-CED"]["median"] == pytest.approx(0.05)
    assert table["STATIC alone - CED alone"]["median"] == pytest.approx(0.01)
    assert table["BASE+STATIC - BASE"]["median"] == pytest.approx(0.10)
    assert table["BASE+STATIC - BASE+KNN20"]["median"] == pytest.approx(0.02)
    assert table["BASE+STATIC - VCDesign-CED (EVAL normalization)"]["median"] == pytest.approx(0.01)
