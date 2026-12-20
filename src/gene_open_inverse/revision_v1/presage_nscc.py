#!/usr/bin/env python3
"""PRESAGE under response-unseen masking, NSCC side: knowledge table, training, prediction.

Preregistration: ``Paper/notes/PRESAGE_MASKED_PREREG_2026-11-14.md``.

The released model classes (``GeneEmbeddingTransformation`` over ``PathwayMLP``, ``Pool`` over
``GATPool``, ``ItemNet`` over ``ItemMLP``) are imported at run time from a local clone of
github.com/genentech/PRESAGE (``--presage-src``). Nothing of PRESAGE or of its embedding cache is
vendored in this repository: the code is under the Genentech Non-Commercial Software License and the
embeddings under CC BY-NC 4.0. What is written here is the part the preregistration declares as ours:
the per-source reduction (centre, scale, PCA, zero pad), the fold-local transpose source, the
composition of the released classes for single perturbations, and the training loop.

Stages:
    build-static  the label-free knowledge table over the shared candidate identities, one per arm
    train         one model (the seen model or one masking fold) for one held context, seed and arm

This file imports nothing from the repository packages, so it runs from a bare copy on the cluster.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np

# ----------------------------------------------------------------------------------------------
# Declared configuration (preregistration, "Method under test" and "Knowledge sources")
# ----------------------------------------------------------------------------------------------
N_EMB = 128
NOISE_SEED = 20261114               # per-source noise term and every PCA random_state
NOISE_SCALE = 1e-6
# The released K562 genome-wide run: defaults_config, then singles_config, then replogle_k562_gw_config,
# merged as train_presage.py merges them (data config over singles config over defaults). The rule that picks
# it is fixed before any result: the released config whose training-set size matches ours (8.2k to 8.9k rows
# against about 10k for genome-wide K562). ``verify_released_config`` checks every value below against the
# three released files at run time, so a typing slip here aborts the run.
CONFIG = {"n_nmf_embedding": N_EMB, "pathway_item_hidden_size": 256, "pathway_item_nlayers": 3,
          "item_hidden_size": 1024, "item_nlayers": 0, "pathway_weight_type": "gat", "pool_nlayers": 2,
          "softmax_temperature": 0.1, "gat_weight": 0.85, "batch_norm": True}
LEARNING_RATE = 0.00135
WEIGHT_DECAY = 1e-15
BATCH = 256
MAX_EPOCHS = 1000
RELEASED_CONFIG_FILES = ("defaults_config.json.gz", "singles_config.json.gz", "replogle_k562_gw_config.json.gz")
# The released config files set no early stopping; the release as a whole does, in train.py lines 238 to 246:
# EarlyStopping(monitor="val_loss", min_delta=1e-6, patience=10). Those are the values used here.
PATIENCE = 10
MIN_DELTA = 1e-6
GRAD_CLIP = 0.1                     # released Trainer(gradient_clip_val=0.1), train.py line 269
VALIDATION_BLOCK = 512
# MSigDB gene sets named for the screens this benchmark is built from are removed before PCA.
LEAKY_NAME = re.compile(r"REPLOGLE|NADIG|PERTURB|CRISPRI|ESSENTIAL_(K562|RPE1|HEPG2|JURKAT)", re.IGNORECASE)
MODEL_NAMES = ("seen", "fold0", "fold1", "fold2", "fold3", "fold4")

# The released ``sample.knowledge_experimental.txt``, in its order. The five screens of other cell
# lines (fitness or imaging, not expression) are the labelled EXP additions; STATIC leaves them out.
RELEASED_SOURCES = (
    "other_embeddings/HeLa_DMEM", "other_embeddings/A549_CP186", "other_embeddings/HeLa_HPLM",
    "other_embeddings/CRISPRGeneEffectDepMap", "other_embeddings/funk.cellprofiler.embeddings",
    "other_embeddings/GenePT_ada", "other_embeddings/GenePT_protein_embedding",
    "other_embeddings/biogpt_emb_gene2biogpt", "other_embeddings/esm_emb_gene2esm",
    "pathway_embeddings/stringdb.human.highest", "pathway_embeddings/stringdb.human.high",
    "pathway_embeddings/stringdb.human.medium",
) + tuple(f"pathway_embeddings/{name}.v2023.2.Hs.symbols" for name in (
    "c1.all", "c2.cgp", "c2.cp.pid", "c2.cp.reactome", "c2.cp.wikipathways", "c3.all", "c3.mir.mirdb",
    "c3.mir.mir_legacy", "c3.mir", "c3.tft.gtrd", "c3.tft.tft_legacy", "c3.tft", "c4.3ca", "c4.all",
    "c4.cgn", "c4.cm", "c5.all", "c5.go.bp", "c5.go.cc", "c5.go.mf", "c5.go", "c5.hpo", "c6.all", "c7.all",
    "c7.immunesigdb", "c7.vax", "c8.all", "h.all"))
EXPERIMENTAL = frozenset({"other_embeddings/HeLa_DMEM", "other_embeddings/A549_CP186",
                          "other_embeddings/HeLa_HPLM", "other_embeddings/CRISPRGeneEffectDepMap",
                          "other_embeddings/funk.cellprofiler.embeddings"})


def arm_sources(arm: str) -> tuple[str, ...]:
    if arm == "EXP":
        return RELEASED_SOURCES
    if arm == "STATIC":
        return tuple(name for name in RELEASED_SOURCES if name not in EXPERIMENTAL)
    raise ValueError(f"unknown arm {arm!r}")


def is_msigdb(source: str) -> bool:
    stem = source.split("/")[-1]
    return source.startswith("pathway_embeddings/") and not stem.startswith("stringdb")


# ----------------------------------------------------------------------------------------------
# Untrusted pickles: the cache is a download, so nothing in it may import code we have not listed.
# ----------------------------------------------------------------------------------------------
ALLOWED_GLOBALS = frozenset({
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("pandas.core.frame", "DataFrame"), ("pandas.core.series", "Series"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas.core.internals.managers", "SingleBlockManager"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"), ("pandas.core.indexes.multi", "MultiIndex"),
    ("builtins", "slice"), ("collections", "OrderedDict"), ("builtins", "object"),
    ("copyreg", "_reconstructor"),
})


class SafeUnpickler(pickle.Unpickler):
    """Refuses every global outside ``ALLOWED_GLOBALS``, so a payload cannot import ``os.system``."""

    def find_class(self, module: str, name: str):
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"refusing to import {module}.{name} from an untrusted pickle")
        return super().find_class(module, name)


def load_pickle(path: Path):
    if "WeightedDeepset" in Path(path).name:
        raise ValueError("the cached assembled K562 tensor is not a knowledge source and is never read")
    with Path(path).open("rb") as stream:
        return SafeUnpickler(stream).load()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def released_training_config(configs_dir: Path) -> tuple:
    """The settings of the released K562 genome-wide run, merged as ``train_presage.py`` merges them.

    A key such as ``model_lr`` becomes ``model.lr``, a data config overrides the singles config, and
    both override the defaults. Returns the merged settings and the sha256 of the three files.
    """
    def read(name: str) -> dict:
        with gzip.open(Path(configs_dir) / name, "rt") as stream:
            return json.load(stream)

    defaults, singles, dataset = (read(name) for name in RELEASED_CONFIG_FILES)
    merged = dict(defaults)
    for layer in (singles, dataset):
        merged.update({key.replace("_", ".", 1): value for key, value in layer.items() if value is not None})
    return merged, {name: sha256_file(Path(configs_dir) / name) for name in RELEASED_CONFIG_FILES}


def verify_released_config(configs_dir: Path) -> dict:
    """Abort unless this module's constants equal the released K562 genome-wide settings."""
    merged, hashes = released_training_config(configs_dir)
    expected = {"model.lr": LEARNING_RATE, "model.weight_decay": WEIGHT_DECAY, "data.batch_size": BATCH,
                "training.max_epochs": MAX_EPOCHS, **{f"model.{key}": value for key, value in CONFIG.items()}}
    wrong = {key: {"released": merged.get(key), "here": value} for key, value in expected.items()
             if merged.get(key) != value}
    if wrong:
        raise AssertionError(f"settings differ from the released K562 genome-wide config: {wrong}")
    return {"effective": {key: merged[key] for key in sorted(expected)}, "sha256": hashes}


# ----------------------------------------------------------------------------------------------
# Knowledge table
# ----------------------------------------------------------------------------------------------
def drop_leaky_sets(frame, source: str) -> tuple:
    """Drop gene sets named for the screens in this benchmark (MSigDB sources only).

    The released MSigDB files hold precomputed 128-d node embeddings of a gene to gene-set graph, so
    the gene sets are rows named in the index and the columns are bare dimensions. Rows and columns
    are both tested. Removing a set node cannot undo its effect on the gene embeddings, which were
    computed with it, so the returned record is an audit first and a filter second.

    Returns the frame, and a record with the removed row and column names, the number of index entries
    that carry an underscore (gene symbols never do, so these are the set nodes), and whether the
    columns are names at all.
    """
    if not is_msigdb(source):
        return frame, {"applies": False}
    rows = [str(name) for name in frame.index]
    columns = [str(name) for name in frame.columns]
    leaky_rows = np.asarray([bool(LEAKY_NAME.search(name)) for name in rows], dtype=bool)
    leaky_columns = np.asarray([bool(LEAKY_NAME.search(name)) for name in columns], dtype=bool)
    record = {"applies": True, "rows_removed": np.asarray(rows)[leaky_rows].tolist(),
              "columns_removed": np.asarray(columns)[leaky_columns].tolist(),
              "set_nodes_in_index": int(sum("_" in name for name in rows)),
              "columns_are_names": not all(name.lstrip("-").isdigit() for name in columns)}
    return frame.loc[~leaky_rows, ~leaky_columns], record


def reduce_source(frame, table_ids: np.ndarray, seed: int = NOISE_SEED, n_emb: int = N_EMB) -> tuple:
    """PRESAGE's per-source reduction: centre, scale, PCA, zero pad, over the shared identities.

    ``frame`` is genes (rows) by features (columns). Returns ``[len(table_ids), n_emb]`` float32 with
    a zero row for every identity the source does not hold, and a small record. A source with no
    usable feature or no shared identity returns all zeros, which the table masks.
    """
    from sklearn.decomposition import PCA

    out = np.zeros((table_ids.size, n_emb), dtype=np.float32)
    index = np.asarray([str(value) for value in frame.index])
    if len(set(index.tolist())) != index.size:
        raise ValueError("a source has duplicated gene identifiers")
    position = {name: i for i, name in enumerate(table_ids.tolist())}
    shared = np.asarray(sorted(set(index.tolist()) & set(position)), dtype=str)
    record = {"genes_in_source": int(index.size), "features_in_source": int(frame.shape[1]),
              "identities_shared": int(shared.size)}
    if shared.size < 3:
        return out, dict(record, features_kept=0, n_components=0)
    row_of = {name: i for i, name in enumerate(index.tolist())}
    values = frame.iloc[[row_of[name] for name in shared.tolist()]].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("a source holds non-finite values; PRESAGE would fail on them and so do we")
    keep = values.astype(np.float64).var(axis=0) != 0
    values = values[:, keep]
    record["features_kept"] = int(values.shape[1])
    n_components = min(values.shape[1] - 1, n_emb, shared.size - 1)
    if n_components < 1:
        return out, dict(record, n_components=0)
    noise = np.random.default_rng(seed).standard_normal(values.shape, dtype=np.float32) * np.float32(NOISE_SCALE)
    values = values + noise
    values = values - values.mean(axis=0, keepdims=True)
    values = values / values.std(axis=0, keepdims=True)
    components = PCA(n_components=n_components, random_state=seed).fit(values.T).components_.T
    rows = np.asarray([position[g] for g in shared.tolist()], dtype=np.int64)
    out[rows, :n_components] = components.astype(np.float32)
    return out, dict(record, n_components=int(n_components))


def transpose_source(responses: np.ndarray, readout_genes: np.ndarray, table_ids: np.ndarray,
                     seed: int = NOISE_SEED, n_emb: int = N_EMB) -> np.ndarray:
    """A readout gene's PCA loading over the given training rows (PRESAGE's "transpose" source).

    ``responses`` are the training rows only, perturbation by readout gene. A candidate that is not a
    readout gene gets a zero row, which the table masks.
    """
    from sklearn.decomposition import PCA

    components = min(responses.shape[0], responses.shape[1], n_emb)
    loadings = PCA(n_components=components, random_state=seed).fit(np.asarray(responses, dtype=np.float32)).components_.T
    padded = np.zeros((loadings.shape[0], n_emb), dtype=np.float32)
    padded[:, :components] = loadings
    position = {name: i for i, name in enumerate(table_ids.tolist())}
    out = np.zeros((table_ids.size, n_emb), dtype=np.float32)
    for gene_index, gene in enumerate(readout_genes.tolist()):
        row = position.get(gene)
        if row is not None:
            out[row] = padded[gene_index]
    return out


def normalize_table(table: np.ndarray) -> np.ndarray:
    """``PRESAGE.__init__``: divide each source by the median over table rows of the row norm,
    zeros included, with a zero median replaced by one."""
    norms = np.linalg.norm(table.astype(np.float64), axis=1, keepdims=True)
    scale = np.median(norms, axis=(0, 1), keepdims=True)
    scale[scale == 0] = 1.0
    return (table / scale).astype(np.float32)


def source_mask(table: np.ndarray) -> np.ndarray:
    """``PRESAGE.mask``: a source is present for a candidate when its embedding does not sum to zero."""
    return table.sum(axis=1, keepdims=True) != 0


def run_build_static(args) -> None:
    cache = Path(args.cache)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "static_all.npz"
    if target.exists():
        raise FileExistsError(target)
    table_ids = np.load(args.table_ids, allow_pickle=False).astype(str)
    sources = RELEASED_SOURCES          # every released source once; each arm selects its columns by name
    slices, records = [], []
    for source in sources:
        started = time.time()
        path = cache / f"{source}.pkl"
        frame = load_pickle(path)
        raw_shape, raw_dtype = list(frame.shape), str(frame.dtypes.iloc[0])
        frame, audit = drop_leaky_sets(frame, source)
        block, record = reduce_source(frame, table_ids)
        slices.append(block)
        records.append(dict(record, source=source, file_sha256=sha256_file(path), raw_shape=raw_shape,
                            raw_dtype=raw_dtype, leakage_audit=audit, seconds=round(time.time() - started, 2),
                            identities_with_embedding=int((block.sum(axis=1) != 0).sum())))
        removed = audit.get("rows_removed", []) + audit.get("columns_removed", [])
        print(f"{source}: {records[-1]['identities_with_embedding']} identities, "
              f"{record['n_components']} components, {len(removed)} leaky set names {removed}", flush=True)
        del frame
    table = np.stack(slices, axis=-1)
    with target.open("xb") as stream:
        np.savez(stream, table=table, names=np.asarray(sources, dtype=str), table_ids=table_ids)
    manifest = {"sources": records, "shape": list(table.shape),
                "arms": {arm: list(arm_sources(arm)) for arm in ("STATIC", "EXP")},
                "table_ids_sha256": sha256_file(Path(args.table_ids)), "static_sha256": sha256_file(target),
                "leaky_set_names_matched": sorted({name for r in records for key in ("rows_removed", "columns_removed")
                                                   for name in r["leakage_audit"].get(key, [])}),
                "runtime": runtime()}
    with (output / "static_all.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")


# ----------------------------------------------------------------------------------------------
# Model, training, prediction
# ----------------------------------------------------------------------------------------------
def import_presage(source_dir: str):
    """Import ``presage.py`` from the clone. Returns the module and its identity for the record."""
    sys.path.insert(0, str(Path(source_dir) / "src"))
    import presage  # noqa: E402  (the released module, not ours)
    commit = Path(source_dir) / "PRESAGE_COMMIT.txt"
    return presage, {"presage_py_sha256": sha256_file(Path(source_dir) / "src" / "presage.py"),
                     "commit": commit.read_text().strip() if commit.exists() else None}


def batched_gat_forward(self, tensor, mask):
    """The released ``GATPool.forward`` for all samples at once.

    The released method calls its graph layer once per sample in a Python loop, 512 calls per step at
    batch 256, which costs 21 s per epoch on a GPU, 144 s with twelve processes on one GPU and 824 s on
    a CPU. This is the same function: the per-sample star graphs become one disjoint union, which a
    graph attention layer treats as independent graphs, so every output equals the per-sample one up to
    float rounding. Parameters and state-dict keys are those of the released module; only ``forward`` is
    replaced. A test requires equal outputs and equal gradients against the released method.

    ``tensor`` is ``[batch, hidden, sources]`` and ``mask`` is ``[batch, 1, sources]``.
    """
    import torch
    from torch.nn import functional as F

    batch, hidden, sources = tensor.shape
    tensor = tensor * mask
    weights = F.softmax(self.pathway_weight_vector.unsqueeze(0) * mask / self.temperature, dim=-1)
    present = mask.sum(-1).clamp(min=1)                                    # [batch, 1]; no source counts as one
    skip = (tensor * weights).sum(-1) * sources / present                  # [batch, hidden]
    nodes = sources + 1                                                    # the sources and the pooled vector
    tensor = torch.cat([tensor, self.pooled_vec.expand(batch, -1).unsqueeze(-1)], dim=-1)
    offsets = torch.arange(batch, device=tensor.device) * nodes
    edges = (self.edge_index.to(tensor.device).unsqueeze(1) + offsets.view(1, batch, 1)).reshape(2, -1)
    for _ in range(self.nlayers):
        features = self.gatconv(tensor.transpose(1, 2).reshape(batch * nodes, hidden), edges)
        tensor = self.activation(features.reshape(batch, nodes, hidden).transpose(1, 2))
    return tensor[:, :, -1] * self.gat_weight + skip * (1 - self.gat_weight)


FORWARD_TOLERANCE = 1e-5            # largest allowed forward difference, relative to the output scale
GRADIENT_TOLERANCE = 1e-4           # largest allowed relative L2 gradient difference, smooth activation


def gat_equivalence(presage, device, forward=None, batch: int = 16, seed: int = 0) -> dict:
    """One fixed batch through the released per-sample graph layer and the batched one.

    Done at the production sizes (hidden size and source counts of both arms) on the device the run uses,
    so it covers the build of torch and torch_geometric on that machine. Each arm and mode is run twice.
    With the released LeakyReLU the forward is compared and the gradient differences are only recorded:
    an activation within rounding of its kink can take the other slope in one implementation, which moves
    a few gradient entries by their full size and says nothing about the batching. With an identity
    activation in both layers the gradients are compared strictly, since nothing is left to flip.
    Returns the differences, and lists in ``failures`` every forward difference above ``FORWARD_TOLERANCE``
    and every smooth-activation gradient difference above ``GRADIENT_TOLERANCE``.
    """
    import copy
    import torch
    from torch import nn

    forward = forward or batched_gat_forward
    record, failures = {}, []
    for arm in ("STATIC", "EXP"):
        sources = len(arm_sources(arm)) + 1                      # plus the transpose source
        for activation in ("leaky", "identity"):
            torch.manual_seed(seed)
            released = presage.GATPool(sources, dict(CONFIG, num_genes=8)).to(device)
            with torch.no_grad():                                 # the released initial weights are near zero
                released.pathway_weight_vector.normal_(0, 1)
                released.pooled_vec.normal_(0, 1)
            if activation == "identity":
                released.activation = nn.Identity()
            batched = copy.deepcopy(released)
            batched.forward = MethodType(forward, batched)
            x = torch.randn(batch, CONFIG["item_hidden_size"], sources, device=device)
            mask = torch.rand(batch, 1, sources, device=device) > 0.3
            mask[0] = False                                       # a candidate with no source at all
            weights = torch.randn(batch, CONFIG["item_hidden_size"], device=device)
            for mode in ("eval", "train"):
                getattr(released, mode)()
                getattr(batched, mode)()
                released.zero_grad()
                batched.zero_grad()
                x1, x2 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
                y1, y2 = released(x1, mask), batched(x2, mask)
                (y1 * weights).sum().backward()
                (y2 * weights).sum().backward()
                named = dict(released.named_parameters())
                g1 = torch.cat([named[n].grad.flatten() for n in named])
                g2 = torch.cat([q.grad.flatten() for _, q in batched.named_parameters()])
                entry = {"forward_abs": float((y1 - y2).abs().max()), "forward_scale": float(y1.abs().max()),
                         "input_grad_abs": float((x1.grad - x2.grad).abs().max()),
                         "parameter_grad_abs": float((g1 - g2).abs().max()),
                         "input_grad_rel_l2": float((x1.grad - x2.grad).norm() / x1.grad.norm()),
                         "parameter_grad_rel_l2": float((g1 - g2).norm() / g1.norm())}
                entry["forward_relative"] = entry["forward_abs"] / entry["forward_scale"]
                key = f"{arm}|{mode}|{activation}"
                record[key] = entry
                if not entry["forward_relative"] <= FORWARD_TOLERANCE:
                    failures.append(f"{key}: forward relative difference {entry['forward_relative']:.2e}")
                if activation == "identity":
                    for name in ("input_grad_rel_l2", "parameter_grad_rel_l2"):
                        if not entry[name] <= GRADIENT_TOLERANCE:
                            failures.append(f"{key}: {name} {entry[name]:.2e}")
    record["failures"] = failures
    record["tolerances"] = {"forward_relative": FORWARD_TOLERANCE, "gradient_rel_l2_identity_activation": GRADIENT_TOLERANCE}
    return record


def build_model(presage, table_shape: tuple, genes: int, batched_gat: bool = True):
    """``PRESAGE.forward_to_emb`` then ``emb_to_out`` for single perturbations, over the released classes.

    The submodule names are those of ``presage.PRESAGE``, so the two state dicts have the same keys.
    ``batched_gat`` swaps in ``batched_gat_forward`` for the released per-sample loop; the loop stays
    available (``False``) as the reference the batched version is tested against.
    """
    from torch import nn

    class PresageSingles(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            config = dict(CONFIG, num_genes=genes)
            self.activation = nn.LeakyReLU()
            self.pathway_encoder = presage.GeneEmbeddingTransformation(SimpleNamespace(shape=table_shape),
                                                                       config, "MLP")
            self.pool = presage.Pool(table_shape[2], config)
            if batched_gat:
                self.pool.pool.forward = MethodType(batched_gat_forward, self.pool.pool)
            self.item_net = presage.ItemNet("MLP", genes, config)

        def forward(self, embeddings, mask):
            hidden = self.activation(self.pathway_encoder(embeddings))
            return self.item_net(self.pool(hidden, None, mask))

    return PresageSingles()


def runtime() -> dict:
    info = {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "numpy": np.__version__, "host": platform.node()}
    for name in ("torch", "torch_geometric", "sklearn", "pandas", "scipy"):
        try:
            info[name] = __import__(name).__version__
        except ImportError:
            info[name] = None
    return info


def train_model(presage, table, mask, row_index, targets, validation, seed: int, device, max_epochs: int,
                log, batched_gat: bool = True) -> tuple:
    """Adam on MSE with the released clipping, early stopping on validation MSE, best epoch restored.

    ``table`` and ``mask`` are on ``device`` and indexed by candidate; ``row_index`` maps each training
    row to its candidate; ``targets`` are the raw consensus training responses.
    """
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    model = build_model(presage, tuple(table.shape), targets.shape[1], batched_gat).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    index = torch.as_tensor(row_index, device=device)
    fit_rows, val_rows = np.flatnonzero(~validation), np.flatnonzero(validation)
    best, best_cosine, best_state, stale, history = np.inf, float("nan"), None, 0, []
    skipped, seconds = 0, []
    for epoch in range(max_epochs):
        started = time.time()
        model.train()
        order = generator.permutation(fit_rows)
        total, batches = torch.zeros((), device=device), 0
        for start in range(0, order.size, BATCH):
            chosen = torch.as_tensor(order[start:start + BATCH], device=device)
            if chosen.numel() < 2:          # BatchNorm cannot train on one row
                skipped += 1
                continue
            candidate = index[chosen]
            loss = F.mse_loss(model(table[candidate], mask[candidate]), targets[chosen])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            total += loss.detach()
            batches += 1
        model.eval()
        errors, cosines = [], []
        with torch.no_grad():
            for start in range(0, val_rows.size, VALIDATION_BLOCK):
                chosen = torch.as_tensor(val_rows[start:start + VALIDATION_BLOCK], device=device)
                candidate = index[chosen]
                predicted = model(table[candidate], mask[candidate])
                errors.append(((predicted - targets[chosen]) ** 2).mean(dim=1))
                cosines.append(F.cosine_similarity(predicted, targets[chosen], dim=1, eps=1e-12))
        value = float(torch.cat(errors).mean())
        cosine = float(torch.cat(cosines).mean())
        history.append(value)
        seconds.append(round(time.time() - started, 3))
        log({"epoch": epoch + 1, "train_mse": float(total) / max(batches, 1), "validation_mse": value,
             "validation_cosine": cosine, "seconds": seconds[-1]})
        if value < best - MIN_DELTA:
            best, best_cosine, stale = value, cosine, 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_state is None:
        raise FloatingPointError("the validation MSE was never finite, so there is no epoch to restore")
    model.load_state_dict(best_state)
    model.eval()
    record = {"rows": int(targets.shape[0]), "validation_rows": int(validation.sum()), "epochs_run": len(history),
              "max_epochs": int(max_epochs), "best_epoch": int(np.argmin(history)) + 1,
              "best_validation_mse": best, "best_validation_cosine": best_cosine, "validation_curve": history,
              "epoch_seconds": seconds, "skipped_singleton_batches": skipped,
              "parameters": int(sum(p.numel() for p in model.parameters())), "sources": int(table.shape[2])}
    return model, record


def predict(model, table, mask, candidates: np.ndarray, device) -> tuple:
    """Predicted response per candidate, and which candidates have no knowledge source at all."""
    import torch

    chosen_all = torch.as_tensor(candidates, device=device)
    blocks = []
    with torch.no_grad():
        for start in range(0, chosen_all.numel(), VALIDATION_BLOCK):
            chosen = chosen_all[start:start + VALIDATION_BLOCK]
            blocks.append(model(table[chosen], mask[chosen]).float().cpu().numpy())
    absent = ~mask[chosen_all].any(dim=-1).squeeze(-1).cpu().numpy()
    return np.concatenate(blocks), absent


def run_check_gat(args) -> None:
    import torch

    device = torch.device(args.device)
    presage, identity = import_presage(args.presage_src)
    record = gat_equivalence(presage, device)
    record.update({"presage": identity, "runtime": dict(runtime(), device=str(device),
                                                        cuda=torch.cuda.get_device_name(device) if device.type == "cuda" else None)})
    with (Path(args.output_dir) / "gat_equivalence.json").open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for key, entry in record.items():
        if "|" in key:
            print(key, {k: f"{v:.2e}" for k, v in entry.items() if k.endswith(("relative", "rel_l2"))}, flush=True)
    if record["failures"]:
        raise AssertionError(f"the batched graph layer differs from the released one: {record['failures']}")
    print("batched graph layer equals the released per-sample loop within tolerance", flush=True)


def run_train(args) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.threads:
        torch.set_num_threads(int(args.threads))
    held, arm, seed, model_index = args.held, args.arm, int(args.seed), int(args.model)
    name = MODEL_NAMES[model_index]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{held}_{arm}_{seed}_m{model_index}"
    prediction_path, record_path = output / f"pred_{stem}.npz", output / f"train_{stem}.json"
    if prediction_path.exists() and record_path.exists():
        print(f"{stem}: done, skipping", flush=True)
        return
    for path in (prediction_path, record_path):
        if path.exists():
            raise FileExistsError(f"{path} exists without its pair; remove both to rerun")
    device = torch.device(args.device)
    released = verify_released_config(Path(args.configs_dir))
    presage, identity = import_presage(args.presage_src)
    with np.load(args.bundle, allow_pickle=False) as store:
        bundle = {key: store[key] for key in store.files}
    if list(bundle["model_names"].astype(str)) != list(MODEL_NAMES):
        raise AssertionError("bundle model order differs from this module")
    with np.load(args.static, allow_pickle=False) as store:
        static, table_ids, source_names = store["table"], store["table_ids"].astype(str), store["names"].astype(str)
    if not np.array_equal(table_ids, bundle["table_ids"].astype(str)):
        raise AssertionError("the static table and the bundle were cut over different candidate identities")
    wanted = set(arm_sources(arm))
    columns = [i for i, name in enumerate(source_names.tolist()) if name in wanted]
    if len(columns) != len(wanted):
        raise AssertionError(f"the static table lacks sources of arm {arm}")
    static, source_names = static[:, :, columns], source_names[columns]
    member = bundle["member"][model_index]
    responses = bundle["responses"][member]
    validation = bundle["validation"][member]
    identities = bundle["row_identities"][member].astype(str)
    position = {candidate: i for i, candidate in enumerate(table_ids.tolist())}
    row_index = np.asarray([position[g] for g in identities.tolist()], dtype=np.int64)
    # The transpose source is built from this model's own training rows, so a masked candidate's
    # response row never enters it.
    transpose = transpose_source(responses, bundle["readout_genes"].astype(str), table_ids)
    full = normalize_table(np.concatenate([transpose[:, :, None], static], axis=2))
    mask_np = source_mask(full)
    table = torch.as_tensor(full, device=device)
    mask = torch.as_tensor(mask_np, device=device)
    targets = torch.as_tensor(np.ascontiguousarray(responses, dtype=np.float32), device=device)
    log_path = output / f"log_{stem}.jsonl"
    with log_path.open("w") as log_stream:        # a log without its prediction pair is an interrupted run
        def log(entry: dict) -> None:
            log_stream.write(json.dumps(entry) + "\n")
            log_stream.flush()
            print(stem, entry, flush=True)

        started = time.time()
        model, record = train_model(presage, table, mask, row_index, targets, validation, seed, device,
                                    int(args.max_epochs), log, args.gat_forward == "batched")
    candidates = np.asarray([position[g] for g in bundle[f"pred_ids_{name}"].astype(str).tolist()], dtype=np.int64)
    predictions, absent = predict(model, table, mask, candidates, device)
    record.update({"held": held, "arm": arm, "seed": seed, "model": name, "model_index": model_index,
                   "source_names": ["transpose"] + source_names.tolist(), "candidates": int(candidates.size),
                   "candidates_without_any_source": int(absent.sum()), "gat_forward": args.gat_forward,
                   "training_rows_without_any_source": int((~mask_np[row_index].any(axis=-1)).sum()),
                   "seconds_total": round(time.time() - started, 2), "presage": identity, "released_config": released,
                   "bundle_sha256": sha256_file(Path(args.bundle)), "static_sha256": sha256_file(Path(args.static)),
                   "code_sha256": sha256_file(Path(__file__)),
                   "runtime": dict(runtime(), device=str(device), threads=int(torch.get_num_threads()),
                                   cuda=torch.cuda.get_device_name(device) if device.type == "cuda" else None)})
    with prediction_path.open("xb") as stream:
        np.savez(stream, pred_ids=bundle[f"pred_ids_{name}"], pred=predictions.astype(np.float32), all_masked=absent)
    with record_path.open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"{stem}: epochs {record['epochs_run']} best {record['best_epoch']} "
          f"val mse {record['best_validation_mse']:.6g} cos {record['best_validation_cosine']:.4f} "
          f"in {record['seconds_total']} s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    build = sub.add_parser("build-static")
    build.add_argument("--cache", required=True, help="directory holding pathway_embeddings/ and other_embeddings/")
    build.add_argument("--table-ids", dest="table_ids", required=True)
    build.add_argument("--output-dir", dest="output_dir", required=True)
    check = sub.add_parser("check-gat")
    check.add_argument("--presage-src", dest="presage_src", required=True)
    check.add_argument("--output-dir", dest="output_dir", required=True)
    check.add_argument("--device", default="cuda")
    train = sub.add_parser("train")
    train.add_argument("--bundle", required=True)
    train.add_argument("--static", required=True)
    train.add_argument("--held", choices=("RPE1", "HepG2", "Jurkat"), required=True)
    train.add_argument("--arm", choices=("STATIC", "EXP"), required=True)
    train.add_argument("--seed", required=True)
    train.add_argument("--model", choices=[str(i) for i in range(6)], required=True)
    train.add_argument("--presage-src", dest="presage_src", required=True)
    train.add_argument("--configs-dir", dest="configs_dir", required=True, help="the released cache/configs folder")
    train.add_argument("--output-dir", dest="output_dir", required=True)
    train.add_argument("--max-epochs", dest="max_epochs", type=int, default=MAX_EPOCHS)
    train.add_argument("--device", default="cuda", help="cuda or cpu; on cpu the node must not expose a GPU")
    train.add_argument("--threads", type=int, default=None, help="torch intra-op threads per task")
    train.add_argument("--gat-forward", dest="gat_forward", choices=("batched", "loop"), default="batched",
                       help="batched is the same function as the released per-sample loop, tested equal")
    args = parser.parse_args()
    {"build-static": run_build_static, "train": run_train, "check-gat": run_check_gat}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
