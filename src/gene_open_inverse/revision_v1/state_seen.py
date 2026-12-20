#!/usr/bin/env python3
"""STATE_SEEN_V1: STATE (ST-HVG-Replogle) as one more SEEN-regime effect branch.

Preregistration: ``Paper/notes/STATE_SEEN_PREREG_2026-11-14.md`` (written before the full run).
This module holds the pipeline shared by the half-day feasibility smoke test and the full run.

An arm here is an *effect branch*: a predicted response vector ``e_c`` on the frozen G_4 gene axis
for every pool candidate ``c`` of a held context, scored exactly as every other effect branch of
the closure run ``ebc_v1``: ``cos(u_q, e_c)`` through ``four_context_v1.evaluate.effect_cosine``
(a candidate with no predicted effect scores 0), fused with BASE by the frozen
``four_context_v1.evaluate.fuse``.  Nothing is fitted here.

STATE is run zero-shot.  Its ST-HVG-Replogle zeroshot checkpoint for a held context never saw a
cell of that context in training (the zero-shot TOML sends every cell of the held cell type to
test), and it has no pretrained cell embedder: its input is the log-normalised expression of the
2,000 highly variable genes of the held context's own control cells.  Its output lives on those
2,000 genes only.

Stages (``state tx infer`` runs in its own environment; the rest runs in this package's environment):
    select     deterministic smoke perturbations (pool, in the State vocabulary, C-018 eligible)
    pool       every pool identity in the State vocabulary, and the G3 coverage record
    inputs     control cells + one virtual clone set per perturbation -> input.h5ad
    infer      ``state tx infer`` on that file (subprocess, no ``--all-perts``)
    effects    predicted response per perturbation on G_4 (pred(p) minus pred(non-targeting))
    smoke      feasibility statistics against the frozen packs (cosines to the measured response)
    gate       G1: the comparator rows reproduce the stored ``ebc_v1`` rows (no STATE number is read)
    score      G2, then the STATE and BASE+STATE rows (primary, S1, S2, S4, S5) for one context and variant
    summarize  the preregistered contrasts over the three contexts
    posthoc    goal-blindness controls (post-hoc design note), primary effects only
"""
from __future__ import annotations

import os
import argparse
import hashlib
import json
import pickle
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HELD = ("RPE1", "HepG2", "Jurkat")
VARIANT = "STATE (ST-HVG-Replogle)"
CONTROL_LABEL = "non-targeting"
PERT_COL = "gene"
BATCH_COL = "gem_group"
CELL_COL = "cell_line"
EMBED_KEY = "X_hvg"
CONTROL_NAMESPACE = "VCDESIGN_STATE_SEEN_V1_CONTROLS"
SMOKE_NAMESPACE = "VCDESIGN_STATE_SEEN_V1_SMOKE"
N_CONTROLS = 256          # control cells per context = virtual cells per perturbation
SMOKE_PERTS = 50
FC_RUN = os.environ.get("VCDESIGN_FC_RUN", "runs/four_context_v1")
C018_RUN = os.environ.get("VCDESIGN_C018_RUN", "runs/decision_consistent_effect_v1")
STATE_BIN = os.environ.get("VCDESIGN_STATE_BIN", "state")


class _SafeUnpickler(pickle.Unpickler):
    """var_dims.pkl holds builtins, numpy scalars and dtypes only; anything else is refused."""
    ALLOWED = {("builtins", "dict"), ("builtins", "list"), ("builtins", "str"), ("builtins", "set"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
               ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
               ("numpy._core.multiarray", "scalar"), ("_codecs", "encode")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def load_var_dims(model_dir: Path) -> dict:
    with (Path(model_dir) / "var_dims.pkl").open("rb") as stream:
        return _SafeUnpickler(stream).load()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime() -> dict:
    return {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "numpy": np.__version__}


def unit_rows(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-30)


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", unit_rows(np.asarray(a, np.float64)), unit_rows(np.asarray(b, np.float64)))


def model_dir(root: Path, held: str) -> Path:
    return Path(root) / "zeroshot" / held.lower()


def vocabulary(directory: Path) -> list[str]:
    return [str(n) for n in load_var_dims(directory)["pert_names"]]


# ----------------------------------------------------------------------------- selection

def eligible_mask(held: str) -> np.ndarray:
    with np.load(Path(C018_RUN) / f"effects_{held}.npz", allow_pickle=False) as store:
        return store["eligible"].astype(bool)


def smoke_perturbations(held: str, directory: Path, count: int = SMOKE_PERTS) -> list[str]:
    """Pool identities that are C-016/C-018 eligible and in the State vocabulary, hash-ranked."""
    from gene_open_inverse.external_baselines_v1.cells import cell_key_rank
    with np.load(Path(FC_RUN) / "packs" / f"{held}.npz", allow_pickle=False) as store:
        ids = store["ids"].astype(str)
    vocab = set(vocabulary(directory))
    usable = [i for i, flag in zip(ids.tolist(), eligible_mask(held).tolist()) if flag and i in vocab]
    order = cell_key_rank([f"{held}|{i}" for i in usable], SMOKE_NAMESPACE)
    return sorted(usable[j] for j in order[:count].tolist())


# ----------------------------------------------------------------------------- inputs

VARIANTS = ("primary", "median_library", "constant_batch")
CONSTANT_BATCH_LABEL = "1"   # index 0 of the saved gem-group map, the label ``state tx infer`` itself falls back to


def _lognorm(source, rows: np.ndarray, genes: np.ndarray, target: float) -> np.ndarray:
    """``Source.lognorm`` with a free library target (library over the full row, then the gene subset)."""
    values = source.counts(rows)
    library = values.sum(axis=1)
    if not np.all(np.isfinite(library) & (library > 0)):
        raise ValueError(f"{source.context}: a selected cell has no positive library")
    values = np.log1p(values / library[:, None] * target)
    position = {g: i for i, g in enumerate(source.genes.tolist()) if source.gene_keep[i]}
    return np.ascontiguousarray(values[:, [position[g] for g in genes.tolist()]])


def build_input(held: str, directory: Path, perts: list[str], output: Path, n_controls: int = N_CONTROLS,
                variant: str = "primary") -> dict:
    """Control cells of the held context plus ``n_controls`` virtual clones per perturbation.

    This is what ``state tx infer --all-perts --virtual-cells-per-pert`` constructs, with the
    same ``n_controls`` control cells serving as the basal pool, as the clone template and as
    the ``non-targeting`` cells, so every perturbation and the control baseline see the same
    cells and the same gem-group composition.  Only control cells are read: no perturbed cell
    of the held context enters.
    """
    import anndata
    import pandas as pd
    from scipy import sparse

    from gene_open_inverse.external_baselines_v1.cells import Source

    if output.exists():
        raise FileExistsError(output)
    hvg = np.asarray([str(n) for n in load_var_dims(directory)["gene_names"]], dtype=str)
    source = Source(held)
    control_rows = source.select(source.control, n_controls, f"{CONTROL_NAMESPACE}:{held}")
    target = 1.0e4
    if variant == "median_library":
        # State's own ``preprocess_train`` calls ``normalize_total`` with no target: the median library
        all_rows = np.flatnonzero(source.labels == source.control)
        target = float(np.median(source.counts(all_rows).sum(axis=1)))
    matrix = _lognorm(source, control_rows, hvg, target).astype(np.float32)
    if variant != "median_library" and not np.array_equal(matrix, source.lognorm(control_rows, hvg).astype(np.float32)):
        raise RuntimeError("the input normalisation differs from the frozen four_context_v1 recipe")
    batches = source.batches[control_rows]
    if variant == "constant_batch":
        batches = np.full(batches.shape, CONSTANT_BATCH_LABEL)
    names = source.names[control_rows]
    blocks_x, labels, batch_col, obs_names = [matrix], [CONTROL_LABEL] * len(control_rows), [*batches], [*names]
    for pert in perts:
        blocks_x.append(matrix)
        labels += [pert] * len(control_rows)
        batch_col += [*batches]
        obs_names += [f"{n}__virt_{pert}" for n in names]
    stacked = np.concatenate(blocks_x)
    obs = pd.DataFrame({PERT_COL: labels, BATCH_COL: batch_col, CELL_COL: held.lower()}, index=obs_names)
    adata = anndata.AnnData(X=sparse.csr_matrix((stacked.shape[0], hvg.size), dtype=np.float32), obs=obs,
                            var=pd.DataFrame(index=hvg))
    adata.obsm[EMBED_KEY] = stacked
    adata.write_h5ad(output)
    return {"held": held, "n_controls": int(len(control_rows)), "perturbations": len(perts),
            "cells": int(stacked.shape[0]), "hvg": int(hvg.size), "control_namespace": CONTROL_NAMESPACE,
            "control_rows_sha256": hashlib.sha256(np.asarray(control_rows, dtype=np.int64).tobytes()).hexdigest(),
            "gem_groups_in_controls": int(np.unique(batches).size),
            "input_sha256": sha256_file(output), "source": str(source.path),
            "library_target": target, "variant": variant,
            "lognorm": "log1p(counts / row sum * 1e4), library over the full gene row (four_context_v1.build)"}


# ----------------------------------------------------------------------------- infer

def run_infer(held: str, directory: Path, checkpoint: Path, adata: Path, output: Path, seed: int, log: Path) -> dict:
    if output.exists() or log.exists():
        raise FileExistsError(output if output.exists() else log)
    command = [STATE_BIN, "tx", "infer", "--model-dir", str(directory), "--checkpoint", str(checkpoint),
               "--adata", str(adata), "--output", str(output), "--pert-col", PERT_COL, "--embed-key", EMBED_KEY,
               "--celltype-col", CELL_COL, "--batch-col", BATCH_COL, "--control-pert", CONTROL_LABEL,
               "--seed", str(seed)]
    with log.open("xb") as stream:
        done = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    text = log.read_text(errors="replace")
    if done.returncode != 0:
        raise RuntimeError(f"state tx infer failed ({done.returncode}); see {log}")
    return {"command": command, "seed": seed, "returncode": done.returncode,
            "batch_label_misses": [line for line in text.splitlines() if "not found in saved mapping" in line],
            "mapping_fallbacks": [line for line in text.splitlines() if "not in mapping" in line][:5],
            "output_sha256": sha256_file(output)}


# ----------------------------------------------------------------------------- effects

def effects_from_output(adata_path: Path, input_path: Path, hvg: np.ndarray, genes: np.ndarray) -> dict:
    """pred(p) minus pred(non-targeting) on the G_4 axis; zero outside the 2,000 HVGs."""
    import anndata

    adata = anndata.read_h5ad(adata_path)
    given = anndata.read_h5ad(input_path)
    if not np.array_equal(given.obs_names.to_numpy(), adata.obs_names.to_numpy()):
        raise RuntimeError("the inference output is not row-aligned with its input")
    given_control = np.asarray(given.obsm[EMBED_KEY], dtype=np.float64)[
        given.obs[PERT_COL].astype(str).to_numpy() == CONTROL_LABEL].mean(axis=0)
    predicted = np.asarray(adata.obsm[EMBED_KEY], dtype=np.float64)
    labels = adata.obs[PERT_COL].astype(str).to_numpy()
    control = predicted[labels == CONTROL_LABEL].mean(axis=0)
    position = {g: i for i, g in enumerate(genes.tolist())}
    if not all(h in position for h in hvg.tolist()):
        raise RuntimeError("an HVG is off the G_4 axis")
    where = np.asarray([position[h] for h in hvg.tolist()])
    perts = [p for p in dict.fromkeys(labels.tolist()) if p != CONTROL_LABEL]
    effect = np.zeros((len(perts), genes.size), dtype=np.float64)
    raw_hvg = np.zeros((len(perts), hvg.size), dtype=np.float64)
    for row, pert in enumerate(perts):
        delta = predicted[labels == pert].mean(axis=0) - control
        raw_hvg[row] = delta
        effect[row, where] = delta
    return {"perturbations": np.asarray(perts, dtype=str), "effect": effect, "hvg_delta": raw_hvg,
            "hvg_positions": where, "control_prediction_mean": control,
            "input_control_mean": given_control}


# ----------------------------------------------------------------------------- smoke

def smoke_statistics(held: str, effects: dict, packs_dir: str, genes: np.ndarray) -> dict:
    """Item 4 of the feasibility smoke test: STATE against the measured response of the held context."""
    from gene_open_inverse.external_baselines_v1 import contract as cc
    from gene_open_inverse.external_baselines_v1 import evaluate as ee
    from gene_open_inverse.external_baselines_v1 import scores as sc
    from gene_open_inverse.four_context_v1 import evaluate as ev
    from gene_open_inverse.four_context_v1 import harness as hn

    packs = {name: hn.load_pack(name, packs_dir) for name in cc.TRAINING_CONTEXTS}
    pack = packs[held]
    ids = np.asarray(pack.ids, dtype=str)
    index = {i: k for k, i in enumerate(ids.tolist())}
    perts = effects["perturbations"].astype(str)
    rows = np.asarray([index[p] for p in perts.tolist()])
    truth = ev.consensus(np.asarray(pack.responses))[rows]
    signature, covered = sc.profiles(packs, held, pack)
    sig = signature[rows]
    state = effects["effect"]
    where = effects["hvg_positions"]
    with np.load(Path(C018_RUN) / f"effects_{held}.npz", allow_pickle=False) as store:
        eligible, folds = store["eligible"].astype(bool), store["folds"]
        ced = store["unit_seen"].astype(np.float64)[rows]
    common = ee._common(held, pack, eligible, folds)["SEEN"][rows]

    def block(prediction: np.ndarray, restrict: bool) -> np.ndarray:
        if restrict:
            return row_cosine(prediction[:, where], truth[:, where])
        return row_cosine(prediction, truth)

    def mismatch(prediction: np.ndarray, reference: np.ndarray) -> dict:
        grid = unit_rows(prediction) @ unit_rows(reference).T
        diagonal = np.diag(grid).copy()
        off = grid[~np.eye(len(grid), dtype=bool)]
        ranks = (grid > diagonal[:, None]).sum(axis=1) + 1
        return {"matched_mean": float(diagonal.mean()), "mismatched_mean": float(off.mean()),
                "matched_minus_mismatched": float(diagonal.mean() - off.mean()),
                "top1_among_candidates": float(np.mean(ranks == 1)), "median_rank": float(np.median(ranks)),
                "candidates": int(len(grid))}

    def pairwise(prediction: np.ndarray) -> float:
        grid = unit_rows(prediction) @ unit_rows(prediction).T
        return float(grid[~np.eye(len(grid), dtype=bool)].mean())

    out = {"held": held, "perturbations": int(len(perts)), "variant": VARIANT,
           "cosine_to_measured_consensus": {
               "state_G4": _summary(block(state, False)), "state_HVG2000": _summary(block(state, True)),
               "profiled_G4": _summary(block(sig, False)), "profiled_HVG2000": _summary(block(sig, True)),
               "ced_G4": _summary(block(ced, False)), "ced_HVG2000": _summary(block(ced, True))},
           "specific_cosine_after_common_axis_removed": {
               "state": _summary(ee.specific_cosine(state, truth, common)),
               "profiled": _summary(ee.specific_cosine(sig, truth, common)),
               "ced": _summary(ee.specific_cosine(ced, truth, common))},
           "identity_specificity_within_the_set": {
               "state_HVG2000": mismatch(state[:, where], truth[:, where]),
               "profiled_HVG2000": mismatch(sig[:, where], truth[:, where]),
               "state_G4": mismatch(state, truth), "profiled_G4": mismatch(sig, truth)},
           "collapse_diagnostic_mean_pairwise_cosine_between_perturbations": {
               "state_HVG2000": pairwise(state[:, where]), "measured_HVG2000": pairwise(truth[:, where]),
               "profiled_HVG2000": pairwise(sig[:, where])},
           "state_effect_norm_HVG2000": _summary(np.linalg.norm(effects["hvg_delta"], axis=1)),
           "measured_response_norm_HVG2000": _summary(np.linalg.norm(truth[:, where], axis=1)),
           "profiled_candidates_covered": int(covered[rows].sum())}
    return out


def _summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "q25": float(np.quantile(values, 0.25)), "q75": float(np.quantile(values, 0.75)),
            "n": int(values.size)}


# ----------------------------------------------------------------------------- full run: gate and scoring

E_RUN = os.environ.get("VCDESIGN_EXTERNAL_RUN", "runs/external_baselines_v1")
ROW_TOLERANCE = 1e-12
PRIMARY_SEED = 20260916
NOISE_SEED = 20260917
METRICS = ("BU@10", "BU@20", "BU@50", "MU@20", "HvHit@20")
STATE_ARM, FUSED_ARM = "STATE", "BASE+STATE"
PROFILED_HVG, CED_HVG, VCDESIGN_HVG = "PROFILED_HVG", "CED_HVG", "VCDESIGN_HVG"
PAIRWISE_LIMIT = 0.999
NT_CORRELATION_FLOOR = 0.99


def pool_perturbations(held: str, directory: Path) -> tuple[list[str], dict]:
    """Every pool identity in the State vocabulary (G3 coverage is recorded with it)."""
    with np.load(Path(FC_RUN) / "packs" / f"{held}.npz", allow_pickle=False) as store:
        ids, self_positions = store["ids"].astype(str), store["self_positions"]
    vocab = set(vocabulary(directory))
    inside = np.asarray([i in vocab for i in ids.tolist()], dtype=bool)
    eligible = eligible_mask(held)
    coverage = {"pool": int(ids.size), "pool_in_vocabulary": int(inside.sum()),
                "pool_out_of_vocabulary": int((~inside).sum()), "eligible_stratum": int(eligible.sum()),
                "eligible_in_vocabulary": int((eligible & inside).sum()),
                "eligible_in_vocabulary_fraction": float((eligible & inside).sum() / eligible.sum()),
                "queries": int(self_positions.size), "queries_with_own_gene_in_vocabulary": int(inside[self_positions].sum()),
                "vocabulary_size": len(vocab)}
    return sorted(ids[inside].tolist()), coverage


def rebuilt_comparators(held: str, pack, packs: dict) -> dict:
    """BASE, PROFILED and VCDESIGN SEEN scores from the packs and C-018, as ``scores.build`` forms them."""
    from gene_open_inverse.decision_consistent_effect_v1 import arms as dca
    from gene_open_inverse.external_baselines_v1 import contract as cc
    from gene_open_inverse.external_baselines_v1 import scores as sc
    from gene_open_inverse.four_context_v1 import evaluate as ev

    with np.load(Path(C018_RUN) / f"effects_{held}.npz", allow_pickle=False) as store:
        unit_seen, eligible, folds = (store["unit_seen"].astype(np.float64), store["eligible"].astype(bool),
                                      store["folds"])
    signature, covered = sc.profiles(packs, held, pack)
    if not covered[eligible].all():
        raise RuntimeError(f"{held}: an eligible candidate has no profiled signature")
    cos_ced = dca.cosine_scores(pack, unit_seen)
    scores = {cc.BASE: [np.asarray(pack.base[v], dtype=np.float64) for v in (0, 1)],
              cc.PROFILED: dca.cosine_scores(pack, signature),
              cc.VCDESIGN: [ev.fuse(pack.base[v], cos_ced[v]) for v in (0, 1)]}
    return {"scores": scores, "unit_seen": unit_seen, "signature": signature, "eligible": eligible, "folds": folds}


def stage_gate(args) -> None:
    from gene_open_inverse.external_baselines_v1 import contract as cc
    from gene_open_inverse.external_baselines_v1 import evaluate as ee
    from gene_open_inverse.external_baselines_v1 import scores as sc
    from gene_open_inverse.four_context_v1 import harness as hn
    from gene_open_inverse.ppm_v1.contract_readout import _rows

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "gate.json"
    if target.exists():
        raise FileExistsError(target)
    stored = json.loads((Path(E_RUN) / "external_baselines_v1.json").read_text())
    packs = {name: hn.load_pack(name, args.packs) for name in cc.TRAINING_CONTEXTS}
    gate: dict = {"prereg_sha256": check_prereg(args), "ebc_run": E_RUN}
    per, worst = {}, 0.0
    arms = (cc.BASE, cc.PROFILED, cc.VCDESIGN)
    for held in HELD:
        pack = packs[held]
        built = rebuilt_comparators(held, pack, packs)
        stored_scores = sc.load(Path(E_RUN) / "scores" / f"{held}.npz")["scores"]["SEEN"]
        columns = np.flatnonzero(built["eligible"])
        per[held] = {"labels": ee._labels(pack), "SEEN": {}}
        for arm in arms:
            # Deviation D1: the score matrices agree to float rounding (BLAS summation order), not bitwise,
            # so the gate is 1e-12 on the matrices and exact equality of every graded per-row metric.
            gap = max(float(np.abs(built["scores"][arm][v] - stored_scores[arm][v]).max()) for v in (0, 1))
            gate[f"G1_score_matrices_within_1e-12|{held}|{arm}"] = bool(gap <= ROW_TOLERANCE)
            gate[f"G1_score_matrices_max_abs_difference|{held}|{arm}"] = gap
            per[held]["SEEN"][arm] = _rows(pack, built["scores"][arm], columns)
            from_stored = _rows(pack, stored_scores[arm], columns)
            gate[f"G1_every_graded_row_metric_equal_to_stored_scores|{held}|{arm}"] = all(
                np.array_equal(per[held]["SEEN"][arm][m], from_stored[m]) for m in from_stored)
            entry = stored["main_table"]["SEEN"][arm][held]["BU@20"]
            rows = per[held]["SEEN"][arm]["BU@20"]
            diff = max(abs(float(np.median(rows)) - entry["median"]), abs(float(np.mean(rows)) - entry["mean"]))
            worst = max(worst, diff)
            gate[f"G1_rows|{held}|{arm}"] = bool(diff <= ROW_TOLERANCE and rows.size == entry["rows"])
    for arm in arms:
        rows = np.concatenate([per[h]["SEEN"][arm]["BU@20"] for h in HELD])
        entry = stored["main_table"]["SEEN"][arm]["pooled"]["BU@20"]
        diff = max(abs(float(np.median(rows)) - entry["median"]), abs(float(np.mean(rows)) - entry["mean"]))
        worst = max(worst, diff)
        gate[f"G1_rows|pooled|{arm}"] = bool(diff <= ROW_TOLERANCE and rows.size == entry["rows"])
    for better, worse in ((cc.VCDESIGN, cc.BASE), (cc.VCDESIGN, cc.PROFILED)):
        mine = ee._contrast(per, HELD, "SEEN", better, worse)
        theirs = stored["contrasts"]["SEEN"][f"{better}_minus_{worse}"]
        diff = max(abs(mine["median"] - theirs["median"]), abs(mine["mean"] - theirs["mean"]),
                   *(abs(a - b) for a, b in zip(mine["median_ci95"], theirs["median_ci95"])))
        worst = max(worst, diff)
        gate[f"G1_contrast|{better}_minus_{worse}"] = bool(diff <= ROW_TOLERANCE and mine["replicates"] == 10000
                                                           and mine["seed"] == 20260916)
    gate["G1_max_abs_difference"] = worst
    gate["passes"] = bool(all(v for k, v in gate.items() if k.startswith("G1_") and isinstance(v, bool)))
    gate["runtime"] = runtime()
    target.write_text(json.dumps(gate, indent=1, sort_keys=True) + "\n")
    print(json.dumps(gate, indent=1, sort_keys=True))
    if not gate["passes"]:
        raise AssertionError("G1 failed: the comparator rows do not reproduce the stored ebc_v1 rows")


def check_prereg(args) -> str:
    recorded = Path(args.prereg_sha256).read_text().split()[0]
    observed = sha256_file(Path(args.prereg))
    if observed != recorded:
        raise AssertionError("the preregistration differs from its recorded hash")
    return observed


def _rows_scope(pack, scores: dict, columns: np.ndarray, keep: np.ndarray | None = None) -> dict:
    from gene_open_inverse.ppm_v1.contract_readout import _rows

    out = {}
    for arm, views in scores.items():
        rows = _rows(pack, views, columns)
        out[arm] = {m: (rows[m] if keep is None else rows[m][keep]) for m in METRICS}
    return out


def stage_score(args) -> None:
    from gene_open_inverse.decision_consistent_effect_v1 import arms as dca
    from gene_open_inverse.external_baselines_v1 import contract as cc
    from gene_open_inverse.external_baselines_v1 import evaluate as ee
    from gene_open_inverse.four_context_v1 import evaluate as ev
    from gene_open_inverse.four_context_v1 import harness as hn

    gate = json.loads((Path(args.gate_dir) / "gate.json").read_text())
    if not gate.get("passes"):
        raise AssertionError("G1 has not passed")
    prereg = check_prereg(args)
    work = Path(args.work)
    held = args.held
    directory = model_dir(Path(args.hvg_root), held)
    packs = {name: hn.load_pack(name, args.packs) for name in cc.TRAINING_CONTEXTS}
    pack = packs[held]
    genes = _genes()
    ids = np.asarray(pack.ids, dtype=str)
    vocab = set(vocabulary(directory))
    inside = np.asarray([i in vocab for i in ids.tolist()], dtype=bool)
    # ---- G2: STATE pipeline integrity (before any score)
    with np.load(work / f"effects_seed{PRIMARY_SEED}.npz", allow_pickle=False) as store:
        perts, effect_rows = store["perturbations"].astype(str), store["effect"]
        hvg_delta, where = store["hvg_delta"], store["hvg_positions"]
        nt, given = store["control_prediction_mean"], store["input_control_mean"]
    infer = json.loads((work / f"infer_seed{PRIMARY_SEED}.json").read_text())
    grid = unit_rows(hvg_delta)
    pairwise = float((grid @ grid.T)[~np.eye(len(grid), dtype=bool)].mean())
    g2 = {"held": held, "variant": args.variant, "prereg_sha256": prereg,
          "input_record": json.loads((work / "input_record.json").read_text()),
          "batch_label_misses": len(infer["batch_label_misses"]), "mapping_fallbacks": len(infer["mapping_fallbacks"]),
          "perturbations_with_effect": int(perts.size), "pool_in_vocabulary": int(inside.sum()),
          "effects_cover_exactly_the_in_vocabulary_pool": bool(set(perts.tolist()) == set(ids[inside].tolist())),
          "effects_finite": bool(np.isfinite(effect_rows).all()),
          "pred_nt_vs_input_control_correlation": float(np.corrcoef(nt, given)[0, 1]),
          "mean_pairwise_cosine_between_perturbations": pairwise}
    g2["passes"] = bool(g2["batch_label_misses"] == 0 and g2["mapping_fallbacks"] == 0
                        and g2["effects_cover_exactly_the_in_vocabulary_pool"] and g2["effects_finite"]
                        and g2["pred_nt_vs_input_control_correlation"] >= NT_CORRELATION_FLOOR
                        and pairwise < PAIRWISE_LIMIT)
    (work / "g2.json").write_text(json.dumps(g2, indent=1, sort_keys=True) + "\n")
    if not g2["passes"]:
        raise AssertionError(f"G2 failed for {held} {args.variant}: {g2}")
    # ---- scoring (G2 passed)
    comp = rebuilt_comparators(held, pack, packs)
    eligible, folds, unit_seen, signature = comp["eligible"], comp["folds"], comp["unit_seen"], comp["signature"]
    index = {i: k for k, i in enumerate(ids.tolist())}
    effect = np.zeros((ids.size, genes.size), dtype=np.float64)
    effect[[index[p] for p in perts.tolist()]] = effect_rows
    cosine = dca.cosine_scores(pack, effect)
    scores = dict(comp["scores"])
    scores[STATE_ARM] = cosine
    scores[FUSED_ARM] = [ev.fuse(pack.base[v], cosine[v]) for v in (0, 1)]
    columns = np.flatnonzero(eligible)
    out: dict = {}
    labels = ee._labels(pack)

    def put(scope: str, rows: dict, lab: np.ndarray) -> None:
        out[f"{scope}|labels"] = lab
        for arm, metrics in rows.items():
            for m, values in metrics.items():
                out[f"{scope}|{arm}|{m}"] = values

    put("primary", _rows_scope(pack, scores, columns), labels)
    # S1: eligible in-vocabulary columns, queries whose own gene is in the vocabulary
    columns_v = np.flatnonzero(eligible & inside)
    keep = np.tile(inside[np.asarray(pack.self_positions)], 2)
    put("S1", _rows_scope(pack, scores, columns_v, keep), labels[keep])
    # S2: the same effects scored on the 2,000 HVGs only
    q_hvg = [np.asarray(pack.query_responses[v], dtype=np.float64)[:, where] for v in (0, 1)]
    cos_state_h = [ev.effect_cosine(q_hvg, effect[:, where], v) for v in (0, 1)]
    cos_prof_h = [ev.effect_cosine(q_hvg, signature[:, where], v) for v in (0, 1)]
    cos_ced_h = [ev.effect_cosine(q_hvg, unit_seen[:, where], v) for v in (0, 1)]
    fused_state_h = [ev.fuse(pack.base[v], cos_state_h[v]) for v in (0, 1)]
    invariance = max(float(np.abs(fused_state_h[v] - scores[FUSED_ARM][v]).max()) for v in (0, 1))
    s2 = {cc.BASE: scores[cc.BASE], STATE_ARM: cos_state_h, FUSED_ARM: fused_state_h, PROFILED_HVG: cos_prof_h,
          CED_HVG: cos_ced_h, VCDESIGN_HVG: [ev.fuse(pack.base[v], cos_ced_h[v]) for v in (0, 1)]}
    s2_rows = _rows_scope(pack, s2, columns)
    equal = all(np.array_equal(s2_rows[a][m], out[f"primary|{a}|{m}"]) for a in (STATE_ARM, FUSED_ARM) for m in METRICS)
    put("S2", s2_rows, labels)
    # S4: candidate-level prediction quality on eligible in-vocabulary candidates
    truth = ev.consensus(np.asarray(pack.responses))[columns_v]
    common = ee._common(held, pack, eligible, folds)["SEEN"][columns_v]
    cand = {}
    for name, matrix in (("STATE", effect), ("PROFILED", signature), ("CED", unit_seen)):
        sub = matrix[columns_v]
        cand[name] = {"cosine_G4": _summary(row_cosine(sub, truth)),
                      "cosine_HVG2000": _summary(row_cosine(sub[:, where], truth[:, where])),
                      "specific_cosine": _summary(ee.specific_cosine(sub, truth, common))}
    state_unit = unit_rows(effect[columns_v][:, where])
    measured_unit = unit_rows(truth[:, where])
    n = len(columns_v)
    cand["pairwise_cosine_HVG2000"] = {
        "STATE": float((state_unit @ state_unit.T)[~np.eye(n, dtype=bool)].mean()),
        "measured": float((measured_unit @ measured_unit.T)[~np.eye(n, dtype=bool)].mean())}
    record = {"held": held, "variant": args.variant, "prereg_sha256": prereg, "g2": g2,
              "coverage": pool_perturbations(held, directory)[1],
              "S2_state_invariance_max_abs_fused_difference": invariance,
              "S2_state_rows_identical_under_hvg_restriction": bool(equal),
              "S4_candidate_level": cand, "runtime": runtime()}
    noise = work / f"effects_seed{NOISE_SEED}.npz"
    if noise.exists():
        with np.load(noise, allow_pickle=False) as other:
            if not np.array_equal(other["perturbations"].astype(str), perts):
                raise AssertionError("the two inference seeds list different perturbations")
            record["S5_seed_to_seed_cosine_HVG2000"] = _summary(row_cosine(hvg_delta, other["hvg_delta"]))
    np.savez(work / "rows.npz", **out)
    (work / "score_record.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: record[k] for k in ("held", "variant", "coverage", "S2_state_rows_identical_under_hvg_restriction")}, indent=1))
    if not equal:
        raise AssertionError("S2: STATE rows changed under the HVG restriction; the invariance claim in the preregistration failed")


def _load_scope(run: Path, variant: str, scope: str) -> dict:
    per = {}
    for held in HELD:
        with np.load(run / "full" / held / variant / "rows.npz", allow_pickle=False) as store:
            arms: dict = {}
            for key in store.files:
                parts = key.split("|")
                if parts[0] == scope and len(parts) == 3:
                    arms.setdefault(parts[1], {})[parts[2]] = store[key]
            per[held] = {"labels": store[f"{scope}|labels"].astype(str), "SEEN": arms}
    return per


def stage_summarize(args) -> None:
    from gene_open_inverse.external_baselines_v1 import contract as cc
    from gene_open_inverse.external_baselines_v1 import evaluate as ee

    run = Path(args.run_dir)
    target = Path(args.output)
    if target.exists():
        raise FileExistsError(target)
    base, ced, prof = cc.BASE, cc.VCDESIGN, cc.PROFILED
    pairs = {"C1_STATE_minus_PROFILED": (STATE_ARM, prof), "C2_BASE+STATE_minus_VCDESIGN": (FUSED_ARM, ced),
             "C3_BASE+STATE_minus_BASE": (FUSED_ARM, base)}
    keys = ("median", "mean", "median_ci95", "state", "qwr", "clusters", "entries", "replicates", "seed", "by_context")

    def trim(entry: dict | None) -> dict | None:
        return None if entry is None else {k: entry[k] for k in keys if k in entry}

    def absolute(per: dict, arms: tuple) -> dict:
        return {arm: {scope: {m: _summary(np.concatenate([per[h]["SEEN"][arm][m] for h in hs])) for m in METRICS}
                      for scope, hs in [(h, (h,)) for h in HELD] + [("pooled", HELD)]} for arm in arms}

    result: dict = {"schema": "VCDESIGN_STATE_SEEN_V1", "variant_label": VARIANT,
                    "prereg_sha256": check_prereg(args), "records": {}}
    per = _load_scope(run, "primary", "primary")
    result["primary"] = {
        "absolute_BU@20_and_companions": absolute(per, (base, prof, ced, STATE_ARM, FUSED_ARM)),
        "contrasts": {name: {m: trim(ee._contrast(per, HELD, "SEEN", b, w, m)) for m in METRICS}
                      for name, (b, w) in pairs.items()}}
    per1 = _load_scope(run, "primary", "S1")
    result["S1_vocabulary_restricted"] = {
        "queries": {h: int(per1[h]["labels"].size // 2) for h in HELD},
        "absolute": absolute(per1, (base, prof, ced, STATE_ARM, FUSED_ARM)),
        "contrasts": {name: trim(ee._contrast(per1, HELD, "SEEN", b, w)) for name, (b, w) in pairs.items()}}
    per2 = _load_scope(run, "primary", "S2")
    hv = {"C1_STATE_minus_PROFILED_HVG": (STATE_ARM, PROFILED_HVG),
          "C2_BASE+STATE_minus_VCDESIGN_HVG": (FUSED_ARM, VCDESIGN_HVG),
          "C3_BASE+STATE_minus_BASE": (FUSED_ARM, base),
          "PROFILED_HVG_minus_BASE": (PROFILED_HVG, base), "VCDESIGN_HVG_minus_BASE": (VCDESIGN_HVG, base),
          "CED_HVG_effect_only_minus_BASE": (CED_HVG, base)}
    result["S2_hvg_axis"] = {"absolute": absolute(per2, (base, STATE_ARM, FUSED_ARM, PROFILED_HVG, CED_HVG, VCDESIGN_HVG)),
                             "contrasts": {name: trim(ee._contrast(per2, HELD, "SEEN", b, w)) for name, (b, w) in hv.items()}}
    for variant in ("median_library", "constant_batch"):
        if all((run / "full" / h / variant / "rows.npz").exists() for h in HELD):
            pv = _load_scope(run, variant, "primary")
            result[f"S3_{variant}"] = {
                "absolute": absolute(pv, (base, STATE_ARM, FUSED_ARM)),
                "contrasts": {name: trim(ee._contrast(pv, HELD, "SEEN", b, w)) for name, (b, w) in pairs.items()}}
        else:
            result[f"S3_{variant}"] = "NOT_RUN"
    for variant in ("primary", "median_library", "constant_batch"):
        for h in HELD:
            path = run / "full" / h / variant / "score_record.json"
            if path.exists():
                result["records"][f"{h}|{variant}"] = json.loads(path.read_text())
    result["runtime"] = runtime()
    target.write_text(json.dumps(result, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: result["primary"]["contrasts"][k]["BU@20"] for k in pairs}, indent=1, default=str)[:4000])



def stage_posthoc(args) -> None:
    """Post-hoc goal-blindness controls (``STATE_SEEN_POSTHOC_2026-11-14.md``), primary effects only."""
    from gene_open_inverse.decision_consistent_effect_v1 import arms as dca
    from gene_open_inverse.external_baselines_v1 import contract as cc
    from gene_open_inverse.external_baselines_v1 import evaluate as ee
    from gene_open_inverse.four_context_v1 import evaluate as ev
    from gene_open_inverse.four_context_v1 import harness as hn

    run, target = Path(args.run_dir), Path(args.output)
    if target.exists():
        raise FileExistsError(target)
    gate = json.loads((Path(args.gate_dir) / "gate.json").read_text())
    if not gate.get("passes"):
        raise AssertionError("G1 has not passed")
    packs = {name: hn.load_pack(name, args.packs) for name in cc.TRAINING_CONTEXTS}
    genes = _genes()
    per: dict = {}
    for held in HELD:
        pack = packs[held]
        comp = rebuilt_comparators(held, pack, packs)
        ids = np.asarray(pack.ids, dtype=str)
        index = {i: k for k, i in enumerate(ids.tolist())}
        with np.load(run / "full" / held / "primary" / f"effects_seed{PRIMARY_SEED}.npz", allow_pickle=False) as store:
            perts, rows = store["perturbations"].astype(str), store["effect"]
        effect = np.zeros((ids.size, genes.size), dtype=np.float64)
        effect[[index[p] for p in perts.tolist()]] = rows
        covered = np.linalg.norm(effect, axis=1) > 0
        specific = effect.copy()
        specific[covered] -= effect[covered].mean(axis=0)
        cos = dca.cosine_scores(pack, effect)
        n_queries = cos[0].shape[0]
        roll = n_queries // 2
        cos_qs = [np.roll(cos[v], roll, axis=0) for v in (0, 1)]
        cos_ced = dca.cosine_scores(pack, comp["unit_seen"])
        cos_ced_qs = [np.roll(cos_ced[v], roll, axis=0) for v in (0, 1)]
        norm = np.linalg.norm(effect, axis=1)
        norm_views = [np.broadcast_to(norm, cos[0].shape).copy() for _ in (0, 1)]
        cos_sp = dca.cosine_scores(pack, specific)
        base = [pack.base[v] for v in (0, 1)]
        scores = {cc.BASE: comp["scores"][cc.BASE], cc.VCDESIGN: comp["scores"][cc.VCDESIGN],
                  STATE_ARM: cos, FUSED_ARM: [ev.fuse(base[v], cos[v]) for v in (0, 1)],
                  "STATE_QS": cos_qs, "BASE+STATE_QS": [ev.fuse(base[v], cos_qs[v]) for v in (0, 1)],
                  "STATE_NP": norm_views, "BASE+STATE_NP": [ev.fuse(base[v], norm_views[v]) for v in (0, 1)],
                  "STATE_SP": cos_sp, "BASE+STATE_SP": [ev.fuse(base[v], cos_sp[v]) for v in (0, 1)],
                  "BASE+CED_QS": [ev.fuse(base[v], cos_ced_qs[v]) for v in (0, 1)]}
        per[held] = {"labels": ee._labels(pack), "SEEN": _rows_scope(pack, scores, np.flatnonzero(comp["eligible"]))}
    pairs = {"STATE_QS_minus_STATE": ("STATE_QS", STATE_ARM),
             "BASE+STATE_QS_minus_BASE": ("BASE+STATE_QS", cc.BASE),
             "BASE+STATE_minus_BASE+STATE_QS": (FUSED_ARM, "BASE+STATE_QS"),
             "BASE+STATE_NP_minus_BASE": ("BASE+STATE_NP", cc.BASE),
             "BASE+STATE_SP_minus_BASE+STATE": ("BASE+STATE_SP", FUSED_ARM),
             "BASE+CED_QS_minus_BASE": ("BASE+CED_QS", cc.BASE),
             "VCDESIGN_minus_BASE+CED_QS": (cc.VCDESIGN, "BASE+CED_QS"),
             "BASE+STATE_minus_BASE": (FUSED_ARM, cc.BASE),
             "VCDESIGN_minus_BASE": (cc.VCDESIGN, cc.BASE)}
    keys = ("median", "mean", "median_ci95", "state", "clusters", "entries", "by_context")
    result = {"schema": "VCDESIGN_STATE_SEEN_V1_POSTHOC", "design": "Paper/notes/STATE_SEEN_POSTHOC_2026-11-14.md",
              "design_sha256": sha256_file(Path(args.prereg)),
              "absolute_BU@20": {arm: {scope: {"median": float(np.median(np.concatenate([per[h]["SEEN"][arm]["BU@20"] for h in hs]))),
                                               "mean": float(np.mean(np.concatenate([per[h]["SEEN"][arm]["BU@20"] for h in hs])))}
                                       for scope, hs in [(h, (h,)) for h in HELD] + [("pooled", HELD)]}
                                 for arm in per[HELD[0]]["SEEN"]},
              "contrasts": {name: {k: v for k, v in ee._contrast(per, HELD, "SEEN", b, w).items() if k in keys}
                            for name, (b, w) in pairs.items()},
              "runtime": runtime()}
    target.write_text(json.dumps(result, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: (v["median"], v["median_ci95"], v["state"]) for k, v in result["contrasts"].items()}, indent=1))


# ----------------------------------------------------------------------------- command line

def _genes() -> np.ndarray:
    return np.load(Path(FC_RUN) / "genes" / "G_4.npy", allow_pickle=True).astype(str)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stage", required=True, choices=("select", "pool", "inputs", "infer", "effects", "smoke", "gate", "score", "summarize", "posthoc"))
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--hvg-root", help="ST-HVG-Replogle snapshot root (pinned revision)")
    parser.add_argument("--work", help="working directory for this held context and variant")
    parser.add_argument("--prereg")
    parser.add_argument("--prereg-sha256", dest="prereg_sha256")
    parser.add_argument("--gate-dir", dest="gate_dir")
    parser.add_argument("--output-dir", dest="output_dir")
    parser.add_argument("--run-dir", dest="run_dir")
    parser.add_argument("--output")
    parser.add_argument("--perts-file", help="json list of perturbations; default: select")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", choices=VARIANTS, default="primary")
    parser.add_argument("--n-controls", type=int, default=N_CONTROLS)
    parser.add_argument("--packs", default=str(Path(FC_RUN) / "packs"))
    args = parser.parse_args()
    if args.stage == "gate":
        stage_gate(args)
        return 0
    if args.stage == "summarize":
        stage_summarize(args)
        return 0
    if args.stage == "posthoc":
        stage_posthoc(args)
        return 0
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    directory = model_dir(Path(args.hvg_root), args.held)
    checkpoint = directory / "checkpoints" / "final.ckpt"
    record: dict
    if args.stage == "score":
        stage_score(args)
        return 0
    if args.stage == "pool":
        perts, coverage = pool_perturbations(args.held, directory)
        target = work / "perts.json"
        if target.exists():
            raise FileExistsError(target)
        target.write_text(json.dumps(perts))
        record = {"held": args.held, "perturbations": len(perts), "coverage": coverage}
    elif args.stage == "select":
        perts = smoke_perturbations(args.held, directory)
        target = work / "perts.json"
        if target.exists():
            raise FileExistsError(target)
        target.write_text(json.dumps(perts))
        record = {"held": args.held, "perturbations": len(perts), "first": perts[:5]}
    elif args.stage == "inputs":
        perts = json.loads(Path(args.perts_file or work / "perts.json").read_text())
        record = build_input(args.held, directory, perts, work / "input.h5ad", args.n_controls, args.variant)
        (work / "input_record.json").write_text(json.dumps(record, indent=1) + "\n")
    elif args.stage == "infer":
        record = run_infer(args.held, directory, checkpoint, work / "input.h5ad", work / f"output_seed{args.seed}.h5ad",
                           args.seed, work / f"infer_seed{args.seed}.log")
        record["checkpoint_sha256"] = sha256_file(checkpoint)
        (work / f"infer_seed{args.seed}.json").write_text(json.dumps(record, indent=1) + "\n")
    elif args.stage == "effects":
        hvg = np.asarray([str(n) for n in load_var_dims(directory)["gene_names"]], dtype=str)
        built = effects_from_output(work / f"output_seed{args.seed}.h5ad", work / "input.h5ad", hvg, _genes())
        np.savez(work / f"effects_seed{args.seed}.npz", **built)
        record = {"perturbations": int(built["perturbations"].size), "finite": bool(np.isfinite(built["effect"]).all()),
                  "effect_sha256": hashlib.sha256(built["effect"].tobytes()).hexdigest(),
                  "pred_nt_vs_input_control_mean_correlation_over_HVG": float(np.corrcoef(
                      built["control_prediction_mean"], built["input_control_mean"])[0, 1]),
                  "pred_nt_minus_input_control_mean_abs_mean": float(np.abs(
                      built["control_prediction_mean"] - built["input_control_mean"]).mean()),
                  "input_control_mean_over_HVG": float(built["input_control_mean"].mean()),
                  "pred_nt_mean_over_HVG": float(built["control_prediction_mean"].mean())}
    else:
        with np.load(work / f"effects_seed{args.seed}.npz", allow_pickle=False) as store:
            effects = {k: store[k] for k in store.files}
        record = smoke_statistics(args.held, effects, args.packs, _genes())
        other = sorted(work.glob("effects_seed*.npz"))
        if len(other) >= 2:
            with np.load(other[0], allow_pickle=False) as a, np.load(other[1], allow_pickle=False) as b:
                record["seed_to_seed_cosine_of_effects_HVG2000"] = _summary(row_cosine(a["hvg_delta"], b["hvg_delta"]))
                record["seed_files"] = [other[0].name, other[1].name]
    record["runtime"] = runtime()
    print(json.dumps(record, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
