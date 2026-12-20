#!/usr/bin/env python3
"""P1-3 post-hoc diagnostic: the forward model trained on centred targets (FWD-C).

Amendment 3 (2026-11-11) of ``Paper/notes/P1-3_FORWARD_BASELINE_PREREG_2026-11-06.md``. Not
preregistered as a P1-3 arm; it replaces no P1-3 number.

Everything is ``forward_baseline`` (model, training rows, validation split, source
standardization, budget, seeds, scoring) except the training target: y_c = u_c - m, with
u_c = r_c / ||r_c|| and m the mean of u_c over the pool's fit rows (validation rows excluded).
The P1-3 diagnostic found that predictions collapse toward the shared response; centring removes
that component from the target.

Stages:
    run        one held context and seed, PUBLISHED masking: train, score, grade
    summarize  FWD-C against BASE, CED alone, VCDesign-CED, BASE+kNN20 and the P1-3 FWD rows
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..decision_consistent_effect_v1 import stats as st
from ..four_context_v1 import contract as fc
from ..four_context_v1 import evaluate as ev
from ..four_context_v1 import harness as hn
from ..open_vocab_generalization_v1 import masking as mk
from . import forward_baseline as fb
from . import grouped_fit as gf
from . import p0_strict as p0

HELD = fb.HELD
SEEDS = fb.SEEDS
SPECIFICITY_SOURCES = 4      # first four view-0 query sources, as in posthoc_fwd_diag.py


def centred_targets(pool: dict, keep: np.ndarray, validation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """u_c - m, with m the mean unit response over the fit rows only."""
    unit = pool["responses"][keep]
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    centre = unit[~validation].mean(axis=0)
    return unit - centre, centre


def train_centred(pool: dict, seed: int, device: torch.device) -> tuple:
    """``forward_baseline.train`` with the centred target; nothing else differs."""
    keep = fb.usable_rows(pool)
    validation = fb.validation_mask(pool["keys"][keep])
    target, centre = centred_targets(pool, keep, validation)
    source = pool["sources"][keep]
    mean, std = source.mean(axis=0), np.maximum(source.std(axis=0), fb.STD_FLOOR)
    genes = gf.row_identities(pool["keys"][keep])
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    model = fb.ForwardResponseModel(target.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=fb.LEARNING_RATE, weight_decay=fb.WEIGHT_DECAY)
    x = fb._to((source - mean) / std, device)
    k = fb._to(pool["features"][keep], device)
    y = fb._to(target, device)
    fit_rows, val_rows = np.flatnonzero(~validation), np.flatnonzero(validation)
    best, best_state, stale, history = -np.inf, None, 0, []
    for epoch in range(fb.EPOCHS):
        model.train()
        order = generator.permutation(fit_rows)
        for start in range(0, order.size, fb.BATCH):
            batch = torch.as_tensor(order[start:start + fb.BATCH], device=device)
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
            if stale >= fb.PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    record = {"rows": int(keep.size), "validation_rows": int(validation.sum()),
              "validation_genes": int(np.unique(genes[validation]).size),
              "epochs_run": len(history), "best_epoch": int(np.argmax(history)) + 1,
              "best_validation_cosine_to_centred_target": best, "validation_curve": history,
              "parameters": int(sum(p.numel() for p in model.parameters())),
              "centre_norm": float(np.linalg.norm(centre)),
              "std_floor_binding_genes": int((source.std(axis=0) < fb.STD_FLOOR).sum())}
    return model, (mean, std), record


@torch.no_grad()
def specificity(model, stats, pack, columns: np.ndarray, device) -> float:
    """Mean cosine of each candidate's prediction to the candidate-mean prediction."""
    mean, std = stats
    lifted = model.candidates(fb._to(np.asarray(pack.features)[columns], device))
    sources = np.asarray(pack.query_sources[0][:SPECIFICITY_SOURCES], dtype=np.float64)
    code = model.source_encoder(fb._to((sources - mean) / std, device))
    predicted = F.normalize(model.decode(code[:, None, :], lifted[None]), dim=-1).double().cpu().numpy()
    values = []
    for block in predicted:
        centre = block.mean(axis=0)
        values.append(float(np.mean(block @ (centre / np.linalg.norm(centre)))))
    return float(np.mean(values))


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    held, seed = args.held, int(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"rows_{held}_{seed}.npz"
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
        folds = store["folds"].astype(np.int64)
    if not np.array_equal(folds, mk.fold_assignment(ids)):
        raise AssertionError(f"{held}: published folds differ from C-018")

    cosine = [np.zeros((pack.query_responses.shape[1], ids.size)) for _ in (0, 1)]
    records = {}
    seen_model, seen_stats, records["seen"] = train_centred(fb.training_rows(packs, training, []), seed, device)
    outside = np.flatnonzero(~eligible)
    for view, block in enumerate(fb.score(seen_model, seen_stats, pack, outside, device)):
        cosine[view][:, outside] = block
    records["seen_specificity"] = specificity(seen_model, seen_stats, pack, np.flatnonzero(eligible), device)
    del seen_model
    for fold in range(5):
        inside = np.flatnonzero(eligible & (folds == fold))
        model, stats, records[f"fold_{fold}"] = train_centred(
            fb.training_rows(packs, training, ids[inside]), seed, device)
        for view, block in enumerate(fb.score(model, stats, pack, inside, device)):
            cosine[view][:, inside] = block
        print(f"{held} {seed} fold {fold}: val cos {records[f'fold_{fold}']['best_validation_cosine_to_centred_target']:.4f} "
              f"epoch {records[f'fold_{fold}']['best_epoch']}", flush=True)
        del model
    rows = {"BASE": p0.grade(pack, pack.base, eligible),
            "FWDC|EFFECT": p0.grade(pack, cosine, eligible),
            "FWDC|FULL": p0.grade(pack, [ev.fuse(pack.base[v], cosine[v]) for v in (0, 1)], eligible),
            "FWDC|EVAL": p0.grade(pack, [p0.fuse_on(pack.base[v], cosine[v], eligible) for v in (0, 1)], eligible)}
    with target.open("xb") as stream:
        np.savez(stream, query_gene=p0.query_labels(pack), **rows)
    record = {"held": held, "seed": seed, "scheme": "PUBLISHED", "status": "POST-HOC DIAGNOSTIC (P1-3 amendment 3)",
              "training": records, "medians": {k: float(np.median(v)) for k, v in rows.items()},
              "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                          "numpy": np.__version__, "torch": torch.__version__, "device": str(device)}}
    with (output / f"run_{held}_{seed}.json").open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(held, seed, {k: round(v, 4) for k, v in record["medians"].items()},
          "specificity", round(records["seen_specificity"], 3))


def run_summarize(args):
    output = Path(args.output_dir)
    target = output / "summary.json"
    if target.exists():
        raise FileExistsError(target)
    reference = [np.load(Path(args.published_rows) / f"rows_{h}.npz", allow_pickle=False) for h in HELD]
    labels = np.concatenate([r["query_gene"].astype(str) for r in reference])
    rows = {"BASE": np.concatenate([r["BASE"] for r in reference]),
            "CED": np.concatenate([r["CED|FULL"] for r in reference]),
            "CED_EVAL": np.concatenate([r["CED|EVAL"] for r in reference]),
            "CED_EFFECT": np.concatenate([r["CED|EFFECT"] for r in reference]),
            "KNN": np.concatenate([r["KNN|raw|20|FULL"] for r in reference])}
    for seed in SEEDS:
        mine = [np.load(output / f"rows_{h}_{seed}.npz", allow_pickle=False) for h in HELD]
        old = [np.load(Path(args.p13_dir) / f"rows_{h}_PUBLISHED_{seed}.npz", allow_pickle=False) for h in HELD]
        if not np.array_equal(np.concatenate([m["query_gene"].astype(str) for m in mine]), labels):
            raise AssertionError(f"{seed}: rows are in another query order")
        if not np.array_equal(np.concatenate([m["BASE"] for m in mine]), rows["BASE"]):
            raise AssertionError(f"{seed}: BASE differs from the reference rows")
        for arm in ("FWDC|EFFECT", "FWDC|FULL", "FWDC|EVAL"):
            rows[f"{arm}|{seed}"] = np.concatenate([m[arm] for m in mine])
        rows[f"FWD|EFFECT|{seed}"] = np.concatenate([o["FWD|EFFECT"] for o in old])
    for arm in ("FWDC|EFFECT", "FWDC|FULL", "FWDC|EVAL", "FWD|EFFECT"):
        rows[f"{arm}|mean"] = np.mean([rows[f"{arm}|{s}"] for s in SEEDS], axis=0)

    def stat(values):
        r = st.cluster_bootstrap_labels(values, labels)
        return {"median": r["median"], "median_ci95": r["median_ci95"], "mean": r["mean"]}

    contrasts = {}
    for tag in [str(s) for s in SEEDS] + ["mean"]:
        contrasts[tag] = {k: stat(v) for k, v in {
            "FWD-C alone - CED alone": rows[f"FWDC|EFFECT|{tag}"] - rows["CED_EFFECT"],
            "FWD-C alone - VCDesign-CED": rows[f"FWDC|EFFECT|{tag}"] - rows["CED"],
            "FWD-C alone - FWD alone (P1-3)": rows[f"FWDC|EFFECT|{tag}"] - rows[f"FWD|EFFECT|{tag}"],
            "BASE+FWD-C - BASE": rows[f"FWDC|FULL|{tag}"] - rows["BASE"],
            "BASE+FWD-C - VCDesign-CED": rows[f"FWDC|FULL|{tag}"] - rows["CED"],
            "BASE+FWD-C - BASE+KNN20": rows[f"FWDC|FULL|{tag}"] - rows["KNN"],
            "BASE+FWD-C - VCDesign-CED (EVAL normalization)": rows[f"FWDC|EVAL|{tag}"] - rows["CED_EVAL"]}.items()}
    runs = {f"{h}|{s}": json.loads((output / f"run_{h}_{s}.json").read_text()) for h in HELD for s in SEEDS}
    summary = {"status": "POST-HOC DIAGNOSTIC (P1-3 amendment 3); P1-3 verdict unchanged",
               "levels": {k: float(np.median(v)) for k, v in rows.items()}, "contrasts": contrasts,
               "seen_specificity": {k: v["training"]["seen_specificity"] for k, v in runs.items()},
               "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version()}}
    with target.open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for tag, block in contrasts.items():
        print(tag, {k: (round(v["median"], 4), [round(x, 4) for x in v["median_ci95"]]) for k, v in block.items()})
    print("specificity", {k: round(v, 3) for k, v in summary["seen_specificity"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("run", "summarize"), required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--packs")
    parser.add_argument("--c018")
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--seed")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--published-rows", dest="published_rows", help="det4 kNN-curve rows (CED and kNN arms)")
    parser.add_argument("--p13-dir", dest="p13_dir", help="P1-3 run directory (FWD rows)")
    args = parser.parse_args()
    (run if args.stage == "run" else run_summarize)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
