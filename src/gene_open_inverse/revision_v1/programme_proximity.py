#!/usr/bin/env python3
"""P1-6B: STRING-to-programme proximity baseline for the P1-6 programme targets (post-hoc diagnostic).

Rules: ``Paper/notes/P1-6B_PROGRAMME_PROXIMITY_POSTHOC_2026-11-11.md``, hashed before any score was
computed. The proximity score reads only STRING embeddings and Hallmark gene lists; grading reuses the
P1-6 utilities, eligible pools, views and base scores, and the gates assert that the rebuilt P1-6 rows
match the stored ones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HELD = ("RPE1", "HepG2", "Jurkat")
TOP_M = 20
TOLERANCE = 1e-12


def member_embeddings(packs: dict) -> dict:
    """Gene -> unit STRING embedding, from every pack that has one; packs must agree."""
    from ..knowledge_baselines_v1 import string_knn as sk

    out = {}
    for pack in packs.values():
        x, present = sk.string_unit(pack.features)
        for row in np.flatnonzero(present):
            gene = str(pack.ids[row])
            if gene in out:
                if not np.allclose(out[gene], x[row], atol=1e-5, rtol=1e-5):
                    raise ValueError(f"STRING embedding differs across packs: {gene}")
            else:
                out[gene] = np.asarray(x[row], dtype=np.float64)
    return out


def proximity(x: np.ndarray, present: np.ndarray, ids: np.ndarray, members, embeddings: dict,
              top_m: int = TOP_M) -> tuple[np.ndarray, np.ndarray]:
    """(top-m mean cosine, centroid cosine) of each candidate to one programme, own gene left out."""
    genes = [g for g in dict.fromkeys(members) if g in embeddings]
    matrix = np.stack([embeddings[g] for g in genes])
    position = {g: i for i, g in enumerate(genes)}
    total = matrix.sum(axis=0)
    top, centroid = np.zeros(ids.size), np.zeros(ids.size)
    for row in np.flatnonzero(present):
        sims = matrix @ np.asarray(x[row], dtype=np.float64)
        own = position.get(str(ids[row]), -1)
        mean = total
        if own >= 0:
            sims = np.delete(sims, own)
            mean = total - matrix[own]
        if sims.size == 0:
            continue
        m = min(top_m, sims.size)
        top[row] = float(np.mean(np.sort(sims)[::-1][:m]))
        norm = np.linalg.norm(mean)
        centroid[row] = float(mean @ np.asarray(x[row], dtype=np.float64) / norm) if norm > 0 else 0.0
    return top, centroid


def _write(path: Path, value: dict) -> None:
    value["runtime"] = {"timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                        "numpy": np.__version__}
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=float)
        stream.write("\n")


def run(args) -> None:
    from ..four_context_v1 import contract as fc
    from ..four_context_v1 import evaluate as ev
    from ..four_context_v1 import harness as hn
    from ..knowledge_baselines_v1 import string_knn as sk
    from . import programme_targets as pt
    from .readonly_analyses import _stat

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    note = Path(args.note)
    recorded = Path(args.note_sha256).read_text().split()[0]
    if hashlib.sha256(note.read_bytes()).hexdigest() != recorded:
        raise AssertionError("the P1-6B note differs from its recorded hash")
    p16 = Path(args.p16)
    registry = json.loads((p16 / "registry.json").read_text())
    if pt._sha256(Path(registry["gmt"])) != pt.GMT_SHA256:
        raise AssertionError("Hallmark GMT is not the P1-6 file")
    sets = pt.parse_gmt(Path(registry["gmt"]))
    with np.load(p16 / "targets.npz", allow_pickle=False) as store:
        vectors, labels, genes = store["vectors"], store["labels"].astype(str), store["genes"].astype(str)
    names = labels[0::2]
    skpacks = {name: sk.load_pack(Path(args.packs) / f"{name}.npz", False) for name in fc.CONTEXTS}
    embeddings = member_embeddings(skpacks)
    groups = json.loads((Path(args.readonly) / "programme.json").read_text())["groups"]
    group_of = {name: g for g, members in groups.items() for name in members}

    rows, gates, coverage = {}, {}, {}
    sets_all, signs_all, context_all = [], [], []
    for held in HELD:
        pack = hn.load_pack(held, args.packs)
        ids = np.asarray(pack.ids, dtype=str)
        with np.load(Path(args.c018) / f"effects_{held}.npz", allow_pickle=False) as store:
            eligible = store["eligible"].astype(bool)
            ced_unit = store["unit_cross"]
        with np.load(p16 / f"base_{held}.npz", allow_pickle=False) as store:
            if not np.array_equal(store["ids"].astype(str), ids):
                raise AssertionError(f"{held}: base scores on another axis")
            base = [store[f"base_1.0_{v}"] for v in (0, 1)]
        x, present = sk.string_unit(pack.features)
        own = pt.own_columns(ids, genes)
        utility = [pt.own_removed_cosine(vectors, pack.responses[1 - v], own) for v in (0, 1)]
        nobody = np.full(vectors.shape[0], -1, dtype=np.int64)
        queries = np.stack([vectors, vectors])

        def grade(scores):
            return pt.grade_views(scores, utility, ids, eligible, nobody)

        top = np.zeros((vectors.shape[0], ids.size))
        cen = np.zeros_like(top)
        for index, name in enumerate(names):
            t, c = proximity(x, present, ids, sets[name], embeddings)
            top[2 * index] = top[2 * index + 1] = t       # unsigned: identical for + and -
            cen[2 * index] = cen[2 * index + 1] = c
            coverage[name] = sum(g in embeddings for g in dict.fromkeys(sets[name]))
        ced = [ev.effect_cosine(queries, ced_unit, v) for v in (0, 1)]
        built = {"BASE|s1.0": grade(base), "CED|EFFECT": grade(ced),
                 "CED|FULL|s1.0": grade([ev.fuse(base[v], ced[v]) for v in (0, 1)]),
                 "MEASURED": grade([pt.own_removed_cosine(vectors, pack.responses[v], own) for v in (0, 1)])}
        with np.load(p16 / f"rows_{held}.npz", allow_pickle=False) as store:
            for key, value in built.items():
                error = float(np.abs(value - store[key]).max())
                gates[f"{held}|{key}"] = error
                if error > TOLERANCE:
                    raise AssertionError(f"{held} {key}: rebuilt rows differ from P1-6 by {error}")
            stored = {key: store[key] for key in ("KNN|20|EFFECT", "KNN|20|FULL|s1.0")}
            sets_all.append(store["set"].astype(str))
            signs_all.append(store["sign"])
        context_all.append(np.full(sets_all[-1].size, held))
        new = {"PROX|EFFECT": grade([top, top]), "PROXC|EFFECT": grade([cen, cen]),
               "PROX|FULL|s1.0": grade([ev.fuse(base[v], top) for v in (0, 1)]),
               "PROXC|FULL|s1.0": grade([ev.fuse(base[v], cen) for v in (0, 1)])}
        for key, value in {**built, **stored, **new}.items():
            rows.setdefault(key, []).append(value)
        with (output / f"rows_{held}.npz").open("xb") as stream:
            np.savez(stream, set=sets_all[-1], sign=signs_all[-1], **new)
        print(held, {k: round(float(np.median(v)), 4) for k, v in new.items()}, flush=True)

    rows = {k: np.concatenate(v) for k, v in rows.items()}
    sets_all, signs_all, context_all = (np.concatenate(sets_all), np.concatenate(signs_all),
                                        np.concatenate(context_all))
    group_labels = np.asarray([group_of[s] for s in sets_all])
    contrasts = {}
    for tag, arm in (("PROX", "PROX"), ("PROX-CENTROID", "PROXC")):
        contrasts.update({
            f"BASE+CED - BASE+{tag}": rows["CED|FULL|s1.0"] - rows[f"{arm}|FULL|s1.0"],
            f"CED alone - {tag} alone": rows["CED|EFFECT"] - rows[f"{arm}|EFFECT"],
            f"BASE+{tag} - BASE": rows[f"{arm}|FULL|s1.0"] - rows["BASE|s1.0"],
            f"BASE+KNN20 - BASE+{tag}": rows["KNN|20|FULL|s1.0"] - rows[f"{arm}|FULL|s1.0"]})
    summary = {}
    for name, values in contrasts.items():
        summary[name] = {"set_clusters": _stat(values, sets_all), "group_clusters": _stat(values, group_labels),
                         "by_sign": {s: _stat(values[signs_all == v], sets_all[signs_all == v])
                                     for s, v in (("up", 1), ("down", -1))},
                         "by_context_median": {h: float(np.median(values[context_all == h])) for h in HELD}}
    levels = {arm: {"all": _stat(rows[arm], sets_all),
                    "up": _stat(rows[arm][signs_all == 1], sets_all[signs_all == 1]),
                    "down": _stat(rows[arm][signs_all == -1], sets_all[signs_all == -1])}
              for arm in ("BASE|s1.0", "CED|EFFECT", "CED|FULL|s1.0", "KNN|20|EFFECT", "KNN|20|FULL|s1.0",
                          "MEASURED", "PROX|EFFECT", "PROXC|EFFECT", "PROX|FULL|s1.0", "PROXC|FULL|s1.0")}
    _write(output / "summary.json", {
        "status": "POST-HOC DIAGNOSTIC (P1-6B), rules hashed before computing", "note_sha256": recorded,
        "gates_max_abs_error": gates, "member_embeddings_per_set": coverage, "top_m": TOP_M,
        "contrasts": summary, "levels": levels})
    for name, value in summary.items():
        s, g = value["set_clusters"], value["group_clusters"]
        print(f"{name:32s} {s['median']:+.4f} set {[round(v, 4) for v in s['median_ci95']]} "
              f"group {[round(v, 4) for v in g['median_ci95']]} up {value['by_sign']['up']['median']:+.4f} "
              f"down {value['by_sign']['down']['median']:+.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--packs", required=True)
    parser.add_argument("--c018", required=True)
    parser.add_argument("--p16", required=True)
    parser.add_argument("--readonly", required=True, help="read-only analysis run (programme.json groups)")
    parser.add_argument("--note", required=True)
    parser.add_argument("--note-sha256", dest="note_sha256", required=True)
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
