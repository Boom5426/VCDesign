#!/usr/bin/env python3
"""The vocabulary-size curve under Eq. 5 as written.

``open_vocab_generalization_v1.poolsize`` fuses over the whole K562-fold pool and then
restricts each subsample, so no subsample is re-standardized. This is
not Eq. 5, which standardizes over the pool being ranked. This rerun keeps every input
of the published curve (pack, predictor recipe, classes, sizes, subsample seeds) and adds
the per-subsample normalization, for both the frozen and the gene-grouped fit.

Gate: FROZEN x FULL must reproduce every recorded draw of the published curve exactly.
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..four_context_v1 import contract as fc
from ..four_context_v1 import evaluate as ev
from ..four_context_v1 import harness as hn
from ..four_context_v1 import predictors as pd
from ..open_vocab_generalization_v1 import contract as ov
from ..open_vocab_generalization_v1 import poolsize as ps
from . import grouped_fit as gf
from . import p0_strict as p0

TOLERANCE = 1e-12


def run(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    recorded = json.loads(Path(args.recorded).read_text())
    packs = {name: hn.load_pack(name, args.packs) for name in fc.CONTEXTS}
    pack = packs[ov.NATURAL_FOLD]
    pool = hn.training_pool(packs, ov.NATURAL_TRAINING)
    fitted = {"FROZEN": pd.fit(pool["features"], pool["responses"], pool["present"],
                               pool["keys"], ov.NATURAL_TRAINING),
              "GROUPED": gf.fit_grouped(pool["features"], pool["responses"], pool["present"],
                                        pool["keys"], ov.NATURAL_TRAINING)}
    if fitted["FROZEN"].penalty != recorded["predictor"]["penalty"]:
        raise AssertionError("the frozen fit does not reproduce the recorded penalty")
    cosine = {}
    for fit, model in fitted.items():
        effect = model.effect(pack.features, pack.present)
        cosine[fit] = [ev.effect_cosine(pack.query_responses, effect, view) for view in (0, 1)]

    supervised = np.unique(gf.row_identities(pool["keys"]))
    seen_mask = np.isin(np.asarray(pack.ids, dtype=str), supervised)
    classes = {"SEEN_CANDIDATE": np.flatnonzero(seen_mask),
               "UNSEEN_CANDIDATE": np.flatnonzero(~seen_mask),
               "ALL": np.arange(pack.ids.size)}
    arms_full = {"BASE": pack.base}
    for fit in fitted:
        arms_full[f"{fit}|FULL"] = [ev.fuse(pack.base[v], cosine[fit][v]) for v in (0, 1)]

    curve, mismatches = {}, []
    for name, rows in classes.items():
        curve[name] = {}
        for size in ps.SIZES:
            if size > rows.size:
                continue
            draws = []
            for seed in ps.SEEDS:
                chosen = ps.subsample(rows, size, seed)
                mask = np.zeros(pack.ids.size, dtype=bool)
                mask[chosen] = True
                arms = dict(arms_full)
                for fit in fitted:
                    arms[f"{fit}|EVAL"] = [p0.fuse_on(pack.base[v], cosine[fit][v], mask)
                                           for v in (0, 1)]
                block = ev.evaluate_arms(arms, pack.utility, pack.ids, pack.self_positions, mask)
                if "skipped" in block:
                    continue
                vectors = block.pop("_vectors")
                entry = {"seed": seed, "count": int(chosen.size)}
                for arm in arms:
                    if arm != "BASE":
                        entry[arm] = float(np.median(vectors[arm]["MBRU"] - vectors["BASE"]["MBRU"]))
                draws.append(entry)
                if size >= rows.size:
                    break
            published = recorded["curve"][name][str(size)]["draws"]
            for mine, theirs in zip(draws, published):
                if mine["seed"] != theirs["seed"] or abs(mine["FROZEN|FULL"] - theirs["delta_MBRU"]) > TOLERANCE:
                    mismatches.append({"class": name, "size": size, "seed": mine["seed"],
                                       "rebuilt": mine["FROZEN|FULL"],
                                       "recorded": theirs["delta_MBRU"]})
            if len(draws) != len(published):
                mismatches.append({"class": name, "size": size, "draw_count": [len(draws), len(published)]})
            curve[name][str(size)] = {
                "draws": draws,
                "median_over_draws": {arm: float(np.median([d[arm] for d in draws]))
                                      for arm in draws[0] if arm not in ("seed", "count")}}
            print(name, size, {k: round(v, 4) for k, v in curve[name][str(size)]["median_over_draws"].items()},
                  flush=True)

    record = {"schema": "VCDESIGN_REBUTTAL_POOLSIZE_EVAL", "metric": "paired MBRU median vs BASE",
              "reproduces_published": not mismatches, "mismatches": mismatches,
              "penalties": {fit: model.penalty for fit, model in fitted.items()},
              "class_sizes": {name: int(rows.size) for name, rows in classes.items()},
              "curve": curve,
              "runtime": {"timestamp": datetime.now(timezone.utc).isoformat(),
                          "python": platform.python_version(), "numpy": np.__version__}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if mismatches:
        raise AssertionError(f"{len(mismatches)} draws do not reproduce the published curve")
    print(f"reproduces published curve; penalties {record['penalties']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--packs", required=True)
    parser.add_argument("--recorded", required=True, help="published pool_size_curve.json")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
