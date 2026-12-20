#!/usr/bin/env python3
"""Top-20 overlap between the two fusion normalizations.

Pool normalization can alter the relative ranking of existing candidates. The
method of record z-scores each branch over the context pool (FULL), the robustness analysis
z-scores over the eligible pool (EVAL, ``p0_strict.fuse_on``). The two differ in which columns
set each row's mean and standard deviation, so they can differ in the ranking, and this module
measures by how much, on the lists the metric reads.

Setting: every query-view row of the published response-unseen analysis: the three held
contexts, the published masking, unit-direction targets, base seed 20260916.

Preregistration: ``Paper/notes/TOP20_OVERLAP_PREREG_2026-11-14.md``.

Stages:
    run        per held context: rebuild the FULL and EVAL scores from the cached base scores and
               the C-018 masked unit effects, GATE (their BU@20 rows must equal the P0 rows
               exactly), then the top-20 statistics.
    summarize  pooled and per-context statistics, query-gene cluster bootstrap.

    python -m gene_open_inverse.revision_v1.fusion_overlap --stage run --held RPE1 \
        --packs PACKS --c018 C018_RUN --p0-run P0_RUN --output-dir OUT
    python -m gene_open_inverse.revision_v1.fusion_overlap --stage summarize --output-dir OUT
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..decision_consistent_effect_v1 import stats as st
from ..four_context_v1 import evaluate as ev
from ..four_context_v1 import harness as hn
from ..model.open_vocab_dual_encoder_v1.metrics import stable_order
from . import p0_strict as p0

HELD = p0.HELD
K = 20
P0_KEYS = {"FULL": "FROZEN|FULL|unit", "EVAL": "FROZEN|EVAL|unit", "BASE": "BASE"}
STATS = ("overlap", "identical", "top1_changed", "top2_swapped")


# ----------------------------------------------------------------------------- pure functions

def eligible_geometry(pack, eligible: np.ndarray):
    """Columns graded, their ids, and each query's own position among them (-1 if outside).

    The same construction as ``p0_strict.grade``, so a top-20 list here is the list that
    BU@20 reads.
    """
    columns = np.flatnonzero(eligible)
    remap = {int(position): index for index, position in enumerate(columns.tolist())}
    inside = np.asarray([remap.get(int(value), -1) for value in pack.self_positions],
                        dtype=np.int64)
    return columns, np.take(np.asarray(pack.ids, dtype=str), columns), inside


def ranked(scores_row: np.ndarray, ids: np.ndarray, own: int) -> np.ndarray:
    """Candidate positions best first, own column removed: the order ``row_metrics`` grades."""
    excluded = own if own >= 0 else None
    order = stable_order(scores_row, ids, excluded)
    return order[order != own] if excluded is not None else order


def list_agreement(first: np.ndarray, second: np.ndarray, ids: np.ndarray, inside: np.ndarray,
                   k: int = K) -> dict:
    """Per-row agreement of two rankings over the same graded columns.

    ``first`` and ``second`` are [rows, graded columns]. ``first`` plays FULL, ``second`` EVAL.
    overlap       |top-k(first) and top-k(second)| / k
    identical     the two top-k sets are the same set (order ignored)
    top1_changed  the rank-1 candidate differs
    top2_swapped  the two best of ``first`` appear in the opposite order in ``second``
    """
    if first.shape != second.shape or first.shape[1] != ids.size or first.shape[0] != inside.size:
        raise ValueError("scores, candidate ids and own positions must be aligned")
    if first.shape[1] <= k + 1:
        raise ValueError("the graded pool is too small for a top-k comparison")
    rows = first.shape[0]
    out = {name: np.empty(rows) for name in STATS}
    for row in range(rows):
        order_a = ranked(first[row], ids, int(inside[row]))
        order_b = ranked(second[row], ids, int(inside[row]))
        out["overlap"][row] = np.intersect1d(order_a[:k], order_b[:k]).size / k
        out["identical"][row] = float(np.array_equal(np.sort(order_a[:k]), np.sort(order_b[:k])))
        out["top1_changed"][row] = float(order_a[0] != order_b[0])
        position_b = np.empty(first.shape[1], dtype=np.int64)
        position_b[order_b] = np.arange(order_b.size)
        best, runner_up = order_a[0], order_a[1]
        out["top2_swapped"][row] = float(position_b[runner_up] < position_b[best])
    return out


def weight_ratio(base: np.ndarray, effect: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Per row, lambda_EVAL / lambda_FULL, where lambda = sd(effect) / sd(base).

    z(base) + z(effect) = (effect + lambda * base) / sd(effect) + a row constant, so the ranking of
    a row depends on the normalization only through lambda. FULL takes the two standard
    deviations over the pool, EVAL over the graded columns. A ratio of 1 means identical rankings.
    """
    base = np.asarray(base, dtype=np.float64)
    effect = np.asarray(effect, dtype=np.float64)
    lam_full = np.maximum(effect.std(axis=1), 1e-12) / np.maximum(base.std(axis=1), 1e-12)
    lam_eval = (np.maximum(effect[:, eligible].std(axis=1), 1e-12)
                / np.maximum(base[:, eligible].std(axis=1), 1e-12))
    return lam_eval / lam_full


def rows_equal(saved: np.ndarray, rebuilt: np.ndarray) -> dict:
    """The gate comparison: exact, element by element."""
    saved = np.asarray(saved, dtype=np.float64)
    rebuilt = np.asarray(rebuilt, dtype=np.float64)
    if saved.shape != rebuilt.shape:
        return {"equal": False, "max_abs_error": float("inf"), "rows": [int(saved.size), int(rebuilt.size)]}
    error = float(np.abs(saved - rebuilt).max()) if saved.size else 0.0
    return {"equal": bool(np.array_equal(saved, rebuilt)), "max_abs_error": error,
            "rows": [int(saved.size), int(rebuilt.size)]}


# ----------------------------------------------------------------------------- stages

def stage_run(args):
    held = args.held
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"rows_{held}.npz"
    if target.exists():
        raise FileExistsError(target)
    pack = hn.load_pack(held, args.packs)
    with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
        eligible = store["eligible"].astype(bool)
        unit_cross = store["unit_cross"]
    cosine = [ev.effect_cosine(pack.query_responses, unit_cross, view) for view in (0, 1)]
    full = [ev.fuse(pack.base[view], cosine[view]) for view in (0, 1)]
    evaluated = [p0.fuse_on(pack.base[view], cosine[view], eligible) for view in (0, 1)]

    # Gate: BU@20 rows must equal the P0 rows (FROZEN fit, unit target) exactly.
    with np.load(Path(args.p0_run) / f"rows_{held}.npz", allow_pickle=False) as store:
        saved = {key: store[key] for key in P0_KEYS.values()}
        saved_labels = store["query_gene"].astype(str)
    labels = p0.query_labels(pack)
    rebuilt = {"FULL": p0.grade(pack, full, eligible), "EVAL": p0.grade(pack, evaluated, eligible),
               "BASE": p0.grade(pack, pack.base, eligible)}
    gate = {name: rows_equal(saved[P0_KEYS[name]], rebuilt[name]) for name in P0_KEYS}
    gate["labels_equal"] = bool(np.array_equal(saved_labels, labels))
    gate["p0_run"] = str(args.p0_run)
    gate["passes"] = bool(all(gate[name]["equal"] for name in P0_KEYS) and gate["labels_equal"])
    p0._write_new_json(output / f"gate_{held}.json", gate)
    if not gate["passes"]:
        raise AssertionError(f"{held}: the rebuilt FULL, EVAL or BASE rows differ from the P0 rows: {gate}")

    columns, ids_e, inside = eligible_geometry(pack, eligible)
    rows = {"query_gene": labels, "view": np.repeat([0, 1], pack.self_positions.size)}
    arms = {"FULL_vs_EVAL": (full, evaluated), "BASE_vs_FULL": (pack.base, full),
            "BASE_vs_EVAL": (pack.base, evaluated)}
    for name, (first, second) in arms.items():
        per_view = [list_agreement(np.asarray(first[v])[:, columns], np.asarray(second[v])[:, columns],
                                   ids_e, inside) for v in (0, 1)]
        for stat in STATS:
            rows[f"{name}|{stat}"] = np.concatenate([block[stat] for block in per_view])
    rows["lambda_ratio"] = np.concatenate([weight_ratio(pack.base[v], cosine[v], eligible) for v in (0, 1)])
    with target.open("xb") as stream:
        np.savez(stream, **rows)
    record = {"held": held, "pool": int(pack.ids.size), "eligible": int(eligible.sum()),
              "queries": int(pack.self_positions.size), "rows": int(labels.size), "k": K,
              "gate": gate, "timestamp": datetime.now(timezone.utc).isoformat()}
    p0._write_new_json(output / f"context_{held}.json", record)
    print(held, "gate passed;", {stat: round(float(rows[f"FULL_vs_EVAL|{stat}"].mean()), 4)
                                  for stat in STATS}, flush=True)


def summarize(args):
    output = Path(args.output_dir)
    target = output / "summary.json"
    if target.exists():
        raise FileExistsError(target)
    loaded = {}
    for held in HELD:
        gate = json.loads((output / f"gate_{held}.json").read_text())
        if not gate["passes"]:
            raise AssertionError(f"{held}: gate did not pass")
        with np.load(output / f"rows_{held}.npz", allow_pickle=False) as store:
            loaded[held] = {key: store[key] for key in store.files}

    def block(values, labels):
        r = st.cluster_bootstrap_labels(values, labels)
        return {"rows": int(values.size), "clusters": r["clusters"], "median": r["median"],
                "median_ci95": r["median_ci95"], "mean": r["mean"], "mean_ci95": r["mean_ci95"]}

    def describe(values):
        return {"min": float(values.min()), "q05": float(np.quantile(values, 0.05)),
                "q25": float(np.quantile(values, 0.25)), "median": float(np.median(values)),
                "q75": float(np.quantile(values, 0.75)), "max": float(values.max())}

    pooled_labels = np.concatenate([loaded[h]["query_gene"] for h in HELD])
    summary = {"status": "top20_overlap", "k": K, "bootstrap_replicates": 10000,
               "bootstrap_seed": 20260916, "gate": {h: json.loads((output / f"gate_{h}.json").read_text())["passes"]
                                                    for h in HELD},
               "pairs": {}}
    for pair in ("FULL_vs_EVAL", "BASE_vs_FULL", "BASE_vs_EVAL"):
        entry = {"pooled": {}, "by_context": {h: {} for h in HELD}}
        for stat in STATS:
            key = f"{pair}|{stat}"
            pooled = np.concatenate([loaded[h][key] for h in HELD])
            entry["pooled"][stat] = block(pooled, pooled_labels)
            for h in HELD:
                entry["by_context"][h][stat] = block(loaded[h][key], loaded[h]["query_gene"])
        overlap = np.concatenate([loaded[h][f"{pair}|overlap"] for h in HELD])
        entry["pooled"]["overlap_distribution"] = describe(overlap)
        entry["pooled"]["share_overlap_at_least_0.9"] = float((overlap >= 0.9).mean())
        entry["pooled"]["share_overlap_at_least_0.8"] = float((overlap >= 0.8).mean())
        summary["pairs"][pair] = entry
    ratio = np.concatenate([loaded[h]["lambda_ratio"] for h in HELD])
    summary["lambda_ratio_eval_over_full"] = {
        **describe(ratio), "share_within_5pct_of_1": float((np.abs(ratio - 1) <= 0.05).mean()),
        "by_context_median": {h: float(np.median(loaded[h]["lambda_ratio"])) for h in HELD}}
    summary["rows"] = int(pooled_labels.size)
    p0._write_new_json(target, summary)
    for pair, entry in summary["pairs"].items():
        print(pair)
        for stat in STATS:
            b = entry["pooled"][stat]
            print(f"  {stat}: median {b['median']:.4f} mean {b['mean']:.4f} "
                  f"[{b['mean_ci95'][0]:.4f}, {b['mean_ci95'][1]:.4f}]",
                  {h: round(entry["by_context"][h][stat]["mean"], 4) for h in HELD})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("run", "summarize"), required=True)
    parser.add_argument("--held", choices=HELD)
    parser.add_argument("--packs")
    parser.add_argument("--c018")
    parser.add_argument("--p0-run", dest="p0_run")
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    args = parser.parse_args()
    if args.stage == "run":
        if not (args.held and args.packs and args.c018 and args.p0_run):
            parser.error("--stage run needs --held, --packs, --c018 and --p0-run")
        stage_run(args)
    else:
        summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
