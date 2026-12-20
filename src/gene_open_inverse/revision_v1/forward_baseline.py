#!/usr/bin/env python3
"""P1-3: matched-capacity forward baseline.

Preregistration: ``Paper/notes/P1-3_FORWARD_BASELINE_PREREG_2026-11-06.md`` (preregistered before the run).

Stages:
    run        one held context, one masking scheme, one seed: train, score, grade
    summarize  the preregistered contrasts against VCDesign-CED and the STRING-kNN
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..decision_consistent_effect_v1 import arms
from ..decision_consistent_effect_v1 import stats as st
from ..final_clean_model_v1.model import CleanCapabilityEncoder
from ..four_context_v1 import contract as fc
from ..four_context_v1 import evaluate as ev
from ..four_context_v1 import harness as hn
from ..four_context_v1 import predictors as pd
from ..open_vocab_generalization_v1 import masking as mk
from . import grouped_fit as gf
from . import p0_strict as p0

HELD = ("RPE1", "HepG2", "Jurkat")
SCHEMES = ("PUBLISHED", "RANDOM_GENE", "COMMUNITY")
SEEDS = (20261106, 20261107)
MODALITIES = {"STRING": 512, "MAPKG": 1024}
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
BATCH = 256
EPOCHS = 60
PATIENCE = 8
DROPOUT = 0.10
VALIDATION = "VCDESIGN_REBUTTAL_P1-3:VAL:"
STD_FLOOR = 1e-6
QUERY_BLOCK = 8


class ForwardResponseModel(nn.Module):
    """r_hat(x_s, k_c), built from the base scorer's encoder maps (see the preregistration)."""

    def __init__(self, genes: int, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.source_encoder = nn.Sequential(
            nn.Linear(genes, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(1024, 512), nn.LayerNorm(512), nn.GELU(),
        )
        self.candidate_encoder = CleanCapabilityEncoder(MODALITIES, dropout)
        self.lift = nn.Linear(256, 512)
        self.modulation = nn.Linear(512, 1024)
        nn.init.zeros_(self.modulation.weight)
        with torch.no_grad():
            self.modulation.bias[:512].fill_(1.0)
            self.modulation.bias[512:].zero_()
        self.decoder = nn.Sequential(
            nn.Linear(512, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(1024, 2048), nn.LayerNorm(2048), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2048, genes),
        )

    def candidates(self, features: torch.Tensor) -> torch.Tensor:
        descriptors = {"STRING": features[:, :512], "MAPKG": features[:, 512:1536]}
        masks = {"STRING": features[:, -2] > 0.5, "MAPKG": features[:, -1] > 0.5}
        return self.lift(self.candidate_encoder(descriptors, masks).embedding)

    def decode(self, source_code: torch.Tensor, lifted: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.modulation(source_code).chunk(2, dim=-1)
        return self.decoder(gamma * lifted + beta)

    def forward(self, source: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return self.decode(self.source_encoder(source), self.candidates(features))


def training_rows(packs: dict, names: tuple[str, ...], excluded) -> dict:
    """``masking.masked_training_pool`` plus each row's matched control state."""
    excluded = set(np.asarray(sorted(excluded), dtype=str).tolist())
    parts = {"features": [], "responses": [], "sources": [], "present": [], "keys": []}
    for name in names:
        pack = packs[name]
        rows = np.flatnonzero(pack.fit_mask)
        rows = rows[np.asarray([v not in excluded for v in pack.ids[rows].tolist()], dtype=bool)]
        parts["features"].append(pack.features[rows])
        parts["responses"].append(ev.consensus(pack.responses[:, rows]))
        parts["sources"].append(ev.consensus(pack.sources[:, rows]))
        parts["present"].append(pack.present[rows])
        parts["keys"].append(np.asarray([f"{name}|{v}" for v in pack.ids[rows].tolist()], dtype=str))
    pool = {k: np.concatenate(v) for k, v in parts.items()}
    reference = mk.masked_training_pool(packs, names, np.asarray(sorted(excluded), dtype=str))
    for key in ("features", "responses", "present", "keys"):
        floating = np.issubdtype(np.asarray(pool[key]).dtype, np.floating)
        if not np.array_equal(pool[key], reference[key], equal_nan=floating):
            raise AssertionError(f"training rows differ from the CED pool in {key}")
    pool["contexts"] = tuple(names)
    return pool


def usable_rows(pool: dict) -> np.ndarray:
    """Rows with a modality and a non-zero response: the rows both models can learn from."""
    present = np.flatnonzero(np.asarray(pool["present"], dtype=bool))
    return present[np.linalg.norm(pool["responses"][present], axis=1) > 0]


def validation_mask(keys: np.ndarray) -> np.ndarray:
    """The preregistered gene-grouped 10% early-stopping split."""
    genes = gf.row_identities(np.asarray(keys, dtype=str))
    return np.asarray([int(hashlib.sha256((VALIDATION + g).encode()).hexdigest(), 16) % 10 == 0
                       for g in genes.tolist()], dtype=bool)


def _mean_cosine(predicted: np.ndarray, target: np.ndarray) -> float:
    a = predicted / np.maximum(np.linalg.norm(predicted, axis=1, keepdims=True), 1e-12)
    b = target / np.linalg.norm(target, axis=1, keepdims=True)
    return float(np.mean(np.sum(a * b, axis=1)))


def ridge_reference(pool: dict) -> dict:
    """The frozen unit-target ridge fitted on the forward model's fit rows, scored on its validation rows."""
    rows = usable_rows(pool)
    validation = validation_mask(pool["keys"][rows])
    fit_rows = rows[~validation]
    part = arms.unit_target_pool({k: v[fit_rows] for k, v in pool.items() if isinstance(v, np.ndarray)})
    model = pd.fit(part["features"], part["responses"], part["present"], part["keys"], pool["contexts"])
    held = rows[validation]
    return {"validation_cosine": _mean_cosine(model.effect(pool["features"][held], pool["present"][held]),
                                              pool["responses"][held]),
            "penalty": float(model.penalty), "fit_rows": int(fit_rows.size), "validation_rows": int(held.size)}


def _to(array, device) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(array, dtype=np.float32), device=device)


def train(pool: dict, seed: int, device: torch.device) -> tuple:
    keep = usable_rows(pool)
    target = pool["responses"][keep]
    target = target / np.linalg.norm(target, axis=1, keepdims=True)
    source = pool["sources"][keep]
    mean, std = source.mean(axis=0), np.maximum(source.std(axis=0), STD_FLOOR)
    genes = gf.row_identities(pool["keys"][keep])
    validation = validation_mask(pool["keys"][keep])
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    model = ForwardResponseModel(target.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    x = _to((source - mean) / std, device)
    k = _to(pool["features"][keep], device)
    y = _to(target, device)
    fit_rows, val_rows = np.flatnonzero(~validation), np.flatnonzero(validation)
    best, best_state, stale, history = -np.inf, None, 0, []
    for epoch in range(EPOCHS):
        model.train()
        order = generator.permutation(fit_rows)
        for start in range(0, order.size, BATCH):
            batch = torch.as_tensor(order[start:start + BATCH], device=device)
            loss = (1.0 - F.cosine_similarity(model(x[batch], k[batch]), y[batch], dim=1, eps=1e-12)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            batch = torch.as_tensor(val_rows, device=device)
            value = float(F.cosine_similarity(model(x[batch], k[batch]), y[batch], dim=1, eps=1e-12).mean())
        history.append(value)
        if value > best:
            best, stale = value, 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    record = {"rows": int(keep.size), "validation_rows": int(validation.sum()),
              "validation_genes": int(np.unique(genes[validation]).size),
              "epochs_run": len(history), "best_epoch": int(np.argmax(history)) + 1,
              "best_validation_cosine": best, "validation_curve": history,
              "parameters": int(sum(p.numel() for p in model.parameters())),
              "std_floor_binding_genes": int((source.std(axis=0) < STD_FLOOR).sum())}
    return model, (mean, std), record


@torch.no_grad()
def score(model, stats, pack, columns: np.ndarray, device) -> list[np.ndarray]:
    """cos(d_q, r_hat(x_q, k_c)) for every query and the given candidate columns."""
    mean, std = stats
    features = np.asarray(pack.features)[columns]
    lifted = model.candidates(_to(features, device))
    nothing = ~((features[:, -2] > 0.5) | (features[:, -1] > 0.5))
    out = []
    for view in (0, 1):
        source = _to((np.asarray(pack.query_sources[view], dtype=np.float64) - mean) / std, device)
        direction = F.normalize(_to(pack.query_responses[view], device), dim=1, eps=1e-12)
        code = model.source_encoder(source)
        block = np.zeros((source.shape[0], columns.size))
        for start in range(0, source.shape[0], QUERY_BLOCK):
            stop = min(start + QUERY_BLOCK, source.shape[0])
            predicted = model.decode(code[start:stop, None, :], lifted[None, :, :])
            predicted = F.normalize(predicted, dim=-1, eps=1e-12)
            block[start:stop] = torch.einsum("qcg,qg->qc", predicted, direction[start:stop]).double().cpu().numpy()
        block[:, nothing] = 0.0
        out.append(block)
    return out


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    held, scheme, seed = args.held, args.scheme, int(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"rows_{held}_{scheme}_{seed}.npz"
    if target.exists():
        raise FileExistsError(target)
    device = torch.device(args.device)
    packs = {name: hn.load_pack(name, args.packs) for name in fc.CONTEXTS}
    training = tuple(name for name in fc.CONTEXTS if name != held)
    pack = packs[held]
    ids = np.asarray(pack.ids, dtype=str)
    full = hn.training_pool(packs, training)
    eligible = np.isin(ids, np.unique(gf.row_identities(full["keys"]))) & np.asarray(pack.present, dtype=bool)
    with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
        if not np.array_equal(store["eligible"].astype(bool), eligible):
            raise AssertionError(f"{held}: eligible set differs from C-018")
        published_folds = store["folds"].astype(np.int64)
    if not np.array_equal(published_folds, mk.fold_assignment(ids)):
        raise AssertionError(f"{held}: published folds differ from C-018")
    if scheme == "PUBLISHED":
        folds = published_folds
        removed = [ids[eligible & (folds == f)] for f in range(5)]
    else:
        with np.load(Path(args.folds), allow_pickle=False) as store:
            fold_of = dict(zip(store["genes"].astype(str).tolist(), store[scheme].tolist()))
        folds = np.asarray([fold_of[g] for g in ids.tolist()])
        removed = [np.asarray([g for g, f in fold_of.items() if f == fold]) for fold in range(5)]

    cosine = [np.zeros((pack.query_responses.shape[1], ids.size)) for _ in (0, 1)]
    records = {}
    seen_pool = training_rows(packs, training, [])
    records["ridge_reference_seen"] = ridge_reference(seen_pool)
    seen_model, seen_stats, records["seen"] = train(seen_pool, seed, device)
    del seen_pool
    outside = np.flatnonzero(~eligible)
    for view, block in enumerate(score(seen_model, seen_stats, pack, outside, device)):
        cosine[view][:, outside] = block
    del seen_model
    for fold in range(5):
        model, stats, records[f"fold_{fold}"] = train(training_rows(packs, training, removed[fold]), seed, device)
        inside = np.flatnonzero(eligible & (folds == fold))
        for view, block in enumerate(score(model, stats, pack, inside, device)):
            cosine[view][:, inside] = block
        print(f"{held} {scheme} {seed} fold {fold}: val cos {records[f'fold_{fold}']['best_validation_cosine']:.4f} "
              f"epoch {records[f'fold_{fold}']['best_epoch']}", flush=True)
        del model
    rows = {"BASE": p0.grade(pack, pack.base, eligible),
            "FWD|EFFECT": p0.grade(pack, cosine, eligible),
            "FWD|FULL": p0.grade(pack, [ev.fuse(pack.base[v], cosine[v]) for v in (0, 1)], eligible),
            "FWD|EVAL": p0.grade(pack, [p0.fuse_on(pack.base[v], cosine[v], eligible) for v in (0, 1)], eligible)}
    with target.open("xb") as stream:
        np.savez(stream, query_gene=p0.query_labels(pack), **rows)
    record = {"held": held, "scheme": scheme, "seed": seed, "training": records,
              "medians": {k: float(np.median(v)) for k, v in rows.items()},
              "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                          "numpy": np.__version__, "torch": torch.__version__, "device": str(device)}}
    with (output / f"run_{held}_{scheme}_{seed}.json").open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(held, scheme, seed, {k: round(v, 4) for k, v in record["medians"].items()})


def run_summarize(args):
    output = Path(args.output_dir)
    target = output / "summary.json"
    if target.exists():
        raise FileExistsError(target)
    reference = {"PUBLISHED": {h: Path(args.published_rows) / f"rows_{h}.npz" for h in HELD},
                 "RANDOM_GENE": {h: Path(args.community_dir) / f"rows_{h}_RANDOM_GENE.npz" for h in HELD},
                 "COMMUNITY": {h: Path(args.community_dir) / f"rows_{h}_COMMUNITY.npz" for h in HELD}}
    names = {"PUBLISHED": {"CED": "CED|FULL", "CED_EVAL": "CED|EVAL", "CED_EFFECT": "CED|EFFECT",
                           "KNN": "KNN|raw|20|FULL"},
             "RANDOM_GENE": {"CED": "CED|unit|FULL", "CED_EVAL": "CED|unit|EVAL", "KNN": "KNN|raw|20|FULL"},
             "COMMUNITY": {"CED": "CED|unit|FULL", "CED_EVAL": "CED|unit|EVAL", "KNN": "KNN|raw|20|FULL"}}
    rows, labels = {}, None
    for scheme in SCHEMES:
        rows[scheme] = {}
        ref = [np.load(reference[scheme][h], allow_pickle=False) for h in HELD]
        names_here = np.concatenate([r["query_gene"].astype(str) for r in ref])
        labels = names_here if labels is None else labels
        if not np.array_equal(labels, names_here):
            raise AssertionError("reference rows are in another query order")
        rows[scheme]["BASE"] = np.concatenate([r["BASE"] for r in ref])
        for arm, key in names[scheme].items():
            rows[scheme][arm] = np.concatenate([r[key] for r in ref])
        for seed in SEEDS:
            mine = [np.load(output / f"rows_{h}_{scheme}_{seed}.npz", allow_pickle=False) for h in HELD]
            if not np.array_equal(np.concatenate([m["BASE"] for m in mine]), rows[scheme]["BASE"]):
                raise AssertionError(f"{scheme} {seed}: BASE differs from the reference rows")
            for arm in ("FWD|EFFECT", "FWD|FULL", "FWD|EVAL"):
                rows[scheme][f"{arm}|{seed}"] = np.concatenate([m[arm] for m in mine])
        for arm in ("FWD|EFFECT", "FWD|FULL", "FWD|EVAL"):
            rows[scheme][f"{arm}|mean"] = np.mean([rows[scheme][f"{arm}|{s}"] for s in SEEDS], axis=0)

    def stat(values):
        r = st.cluster_bootstrap_labels(values, labels)
        return {"median": r["median"], "median_ci95": r["median_ci95"], "mean": r["mean"]}

    summary = {"contrasts": {}, "levels": {}}
    for scheme in SCHEMES:
        r = rows[scheme]
        summary["levels"][scheme] = {k: float(np.median(v)) for k, v in r.items()}
        for tag in [str(s) for s in SEEDS] + ["mean"]:
            c = {f"FWD alone - VCDesign-CED": r[f"FWD|EFFECT|{tag}"] - r["CED"],
                 f"BASE+FWD - VCDesign-CED": r[f"FWD|FULL|{tag}"] - r["CED"],
                 f"BASE+FWD - BASE": r[f"FWD|FULL|{tag}"] - r["BASE"],
                 f"BASE+FWD - BASE+KNN20": r[f"FWD|FULL|{tag}"] - r["KNN"],
                 f"BASE+FWD - VCDesign-CED (EVAL normalization)": r[f"FWD|EVAL|{tag}"] - r["CED_EVAL"]}
            if "CED_EFFECT" in r:
                c["FWD alone - CED alone"] = r[f"FWD|EFFECT|{tag}"] - r["CED_EFFECT"]
            summary["contrasts"][f"{scheme}|{tag}"] = {k: stat(v) for k, v in c.items()}
    drops = {}
    for tag in [str(s) for s in SEEDS] + ["mean"]:
        fwd = rows["RANDOM_GENE"][f"FWD|FULL|{tag}"] - rows["COMMUNITY"][f"FWD|FULL|{tag}"]
        ced = rows["RANDOM_GENE"]["CED"] - rows["COMMUNITY"]["CED"]
        knn = rows["RANDOM_GENE"]["KNN"] - rows["COMMUNITY"]["KNN"]
        drops[tag] = {"FWD drop": stat(fwd), "FWD drop - KNN20 drop": stat(fwd - knn),
                      "FWD drop - CED drop": stat(fwd - ced)}
    summary["community_drops"] = drops
    summary["runtime"] = {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version()}
    with target.open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for key, block in summary["contrasts"].items():
        print(key, {k: (round(v["median"], 4), [round(x, 4) for x in v["median_ci95"]]) for k, v in block.items()})
    for tag, block in drops.items():
        print("drops", tag, {k: (round(v["median"], 4), [round(x, 4) for x in v["median_ci95"]]) for k, v in block.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("run", "summarize"), required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--packs")
    parser.add_argument("--c018")
    parser.add_argument("--folds")
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--scheme", choices=SCHEMES)
    parser.add_argument("--seed")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--published-rows", dest="published_rows")
    parser.add_argument("--community-dir", dest="community_dir")
    args = parser.parse_args()
    (run if args.stage == "run" else run_summarize)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
