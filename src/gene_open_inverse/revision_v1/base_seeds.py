#!/usr/bin/env python3
"""Base-scorer seed sensitivity of the masked headline.

The published base scorer is one training run, seed 20260916, checkpoint chosen on the
K562 development split (epoch 8). The masked CED effects do not depend on the base
scorer, so a seed variant needs only: retrain the base under the identical recipe with a
new seed, choose its checkpoint with the identical rule, re-score the three held
contexts, and fuse with the unchanged effects.

Stages, in order:
    train    the frozen ``final_clean_model_v1.train.run`` with only ``SEED`` changed.
    select   run ``final_clean_model_v1.select`` directly (no wrapper is needed).
    rescore  base scores for the held contexts from one checkpoint, built by the frozen
             ``four_context_v1.harness.pack_context``. Run first with the published
             checkpoint: it must reproduce the cached pack base scores.
    grade    BU@20 of BASE and BASE+CED per seed, pooled with the query-gene bootstrap.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HELD = ("RPE1", "HepG2", "Jurkat")
REPRODUCTION_TOLERANCE = 1e-4


def stage_train(args):
    from ..final_clean_model_v1 import train as tr
    tr.SEED = int(args.seed)
    manifest = tr.run(argparse.Namespace(config=args.config, output=args.output, device=args.device))
    if manifest["recipe"]["seed"] != int(args.seed):
        raise AssertionError("the seed override did not reach the training run")
    print(f"trained seed {args.seed}: checkpoints {sorted(manifest['checkpoints'], key=int)}")


def stage_rescore(args):
    import torch

    from ..final_clean_model_v1.model import CleanAttributionModel
    from ..final_clean_model_v1.scoring import strict_legal_dims
    from ..four_context_v1 import contexts as cx
    from ..four_context_v1 import harness as hn
    from ..model.decision_alignment_v1.assets import AuditConfig
    from ..model.global_objective_knowledge_attribution_v1.assets import GlobalAttributionAssets

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    config = AuditConfig.load(Path(args.config))
    assets = GlobalAttributionAssets(modalities=("STRING", "MAPKG", "TEXT"), **config.asset_arguments())
    genes = np.asarray([str(v) for v in np.load(args.genes, allow_pickle=True)])
    anchor_genes = np.asarray([str(v) for v in np.load(args.anchor_genes, allow_pickle=True)])
    bridge = hn.anchor_bridge(genes, anchor_genes)
    model = CleanAttributionModel(strict_legal_dims(assets)).to(device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()

    record = {"checkpoint": str(args.checkpoint), "contexts": {}}
    for item in args.context:
        name, directory = item.split("=", 1)
        pack = hn.pack_context(cx.load_built(name, directory, genes), assets, model, bridge, device)
        with (output / f"base_{name}.npz").open("xb") as stream:
            np.savez(stream, ids=pack.ids, self_positions=pack.self_positions,
                     base_0=pack.base[0], base_1=pack.base[1])
        entry = {"pool": int(pack.ids.size), "queries": int(pack.self_positions.size)}
        if args.reference_packs:
            cached = hn.load_pack(name, args.reference_packs)
            if not np.array_equal(cached.ids, pack.ids):
                raise AssertionError(f"{name}: pool differs from the cached pack")
            error = max(float(np.abs(cached.base[v] - pack.base[v]).max()) for v in (0, 1))
            same_order = all(np.array_equal(np.argsort(-cached.base[v], axis=1, kind="stable"),
                                            np.argsort(-pack.base[v], axis=1, kind="stable"))
                             for v in (0, 1))
            entry.update({"max_abs_error_vs_cached": error, "same_order_as_cached": same_order})
        record["contexts"][name] = entry
        print(name, entry, flush=True)
    if args.reference_packs:
        record["reproduces_cached"] = all(
            entry["max_abs_error_vs_cached"] <= REPRODUCTION_TOLERANCE
            for entry in record["contexts"].values())
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    (output / "rescore.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    if args.reference_packs and not record["reproduces_cached"]:
        raise AssertionError("re-scoring with the published checkpoint does not reproduce the packs")


def stage_grade(args):
    from ..decision_consistent_effect_v1 import stats as st
    from ..four_context_v1 import evaluate as ev
    from ..four_context_v1 import harness as hn
    from . import p0_strict as p0

    output = Path(args.output)
    target = output / "seed_summary.json"
    if target.exists():
        raise FileExistsError(target)
    variants = dict(item.split("=", 1) for item in args.base)
    rows, labels = {}, {}
    for held in HELD:
        pack = hn.load_pack(held, args.packs)
        labels[held] = p0.query_labels(pack)
        effects = {}
        with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
            effects["FROZEN"] = store["unit_cross"]
            eligible = store["eligible"].astype(bool)
        if args.p0_run:
            with np.load(Path(args.p0_run) / f"effects_GROUPED_{held}.npz", allow_pickle=False) as store:
                effects["GROUPED"] = store["unit_cross"]
        cosine = {fit: [ev.effect_cosine(pack.query_responses, effect, v) for v in (0, 1)]
                  for fit, effect in effects.items()}
        for variant, directory in variants.items():
            with np.load(Path(directory) / f"base_{held}.npz", allow_pickle=False) as store:
                if not np.array_equal(store["ids"].astype(str), np.asarray(pack.ids, dtype=str)):
                    raise AssertionError(f"{variant}/{held}: pool differs from the pack")
                base = [store["base_0"], store["base_1"]]
            graded = {"BASE": p0.grade(pack, base, eligible)}
            for fit, values in cosine.items():
                graded[f"{fit}|FULL"] = p0.grade(
                    pack, [ev.fuse(base[v], values[v]) for v in (0, 1)], eligible)
                graded[f"{fit}|EVAL"] = p0.grade(
                    pack, [p0.fuse_on(base[v], values[v], eligible) for v in (0, 1)], eligible)
            rows[(variant, held)] = graded

    summary = {"status": "revision_P0_base_seed_sensitivity", "metric": "BU@20",
               "regime": "MASKED, eligible pool, unit-direction CED", "variants": {}}
    all_labels = np.concatenate([labels[h] for h in HELD])
    for variant in variants:
        block = {"BASE_level_median": float(np.median(np.concatenate(
            [rows[(variant, h)]["BASE"] for h in HELD])))}
        for arm in rows[(variant, HELD[0])]:
            if arm == "BASE":
                continue
            values = np.concatenate([rows[(variant, h)][arm] - rows[(variant, h)]["BASE"]
                                     for h in HELD])
            result = st.cluster_bootstrap_labels(values, all_labels)
            result["by_context_median"] = {
                h: float(np.median(rows[(variant, h)][arm] - rows[(variant, h)]["BASE"]))
                for h in HELD}
            block[f"{arm} - BASE"] = result
        summary["variants"][variant] = block
    output.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for variant, block in summary["variants"].items():
        print(variant, "BASE", round(block["BASE_level_median"], 4),
              {k: [round(v["median"], 4), [round(x, 4) for x in v["median_ci95"]]]
               for k, v in block.items() if k != "BASE_level_median"})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    train = sub.add_parser("train")
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--config", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--device", default="cuda")
    rescore = sub.add_parser("rescore")
    rescore.add_argument("--checkpoint", required=True)
    rescore.add_argument("--context", action="append", required=True, help="NAME=build_directory")
    rescore.add_argument("--config", required=True)
    rescore.add_argument("--genes", required=True)
    rescore.add_argument("--anchor-genes", dest="anchor_genes", required=True)
    rescore.add_argument("--reference-packs", dest="reference_packs", default=None)
    rescore.add_argument("--output", required=True)
    rescore.add_argument("--device", default="cuda")
    grade = sub.add_parser("grade")
    grade.add_argument("--base", action="append", required=True, help="VARIANT=rescore_directory")
    grade.add_argument("--packs", required=True)
    grade.add_argument("--c018", required=True)
    grade.add_argument("--p0-run", dest="p0_run", default=None)
    grade.add_argument("--output", required=True)
    args = parser.parse_args()
    {"train": stage_train, "rescore": stage_rescore, "grade": stage_grade}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
