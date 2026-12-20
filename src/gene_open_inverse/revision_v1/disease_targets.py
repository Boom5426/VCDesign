#!/usr/bin/env python3
"""P1-6D: disease-versus-control signature targets.

Preregistration: ``Paper/notes/DISEASE_SIGNATURES_PREREG_2026-11-13.md`` (preregistered before the run).

P1-6 (``programme_targets``) is reused unchanged: its inclusion statistics, its base stage and its
run stage. Only the target registry and the query clusters are new.

Stages, in order:
    registry   gate G0a (this path reproduces the P1-6 Hallmark registry), then the disease
               registry, ``targets.npz`` in the P1-6 layout, and a GMT of signature members for
               the MEMBER arm. Reads the K562 pack and only the identity lists of the held packs.
    base       ``programme_targets.stage_base``, unchanged (gate G1).
    run        ``programme_targets.stage_run``, unchanged (gates G2 to G4).
    summarize  gate G0b (this summary path reproduces the P1-6 summary from the P1-6 rows), then
               the preregistered contrasts with disease clusters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import programme_targets as pt

UP_SHA256 = "1997c78043a8eb866d312990b54f8dd6bf0c212c0e1cb540d32b34c0bf78a9d9"
DOWN_SHA256 = "7e13f4260fabadf4b1615287bbf4644962f73930bb13bb3583358a1e8d9f2bc5"
SPECIES = "human"
REVERSAL, MIMIC = 1, -1          # pt.SIGNS order: +1 first
MIN_INCLUDED_CLUSTERS = pt.MIN_INCLUDED_SETS
COMPARED_KEYS = ("covered", "primary", "descriptive_all_k562", "included")
BY_SIGN_CONTRASTS = ("PRIMARY: BASE+CED (FULL) - BASE", "KEY SECONDARY: BASE+KNN20 (FULL) - BASE+CED (FULL)",
                     "BASE+KNN20 (FULL) - BASE", "MEASURED - BASE", "CED alone - BASE",
                     "KNN20 alone - CED alone")


# ----------------------------------------------------------------------------- pure functions

def parse_enrichr(path: Path) -> dict[str, list[str]]:
    """Enrichr text library: term, empty field, then genes (``gene`` or ``gene,weight``)."""
    library: dict[str, list[str]] = {}
    for line in Path(path).read_text().splitlines():
        fields = line.rstrip("\n").split("\t")
        if len(fields) < 3 or not fields[0]:
            continue
        if fields[0] in library:
            raise ValueError(f"duplicate term {fields[0]}")
        library[fields[0]] = [g.split(",")[0] for g in fields[2:] if g and g.split(",")[0]]
    return library


def parse_term(term: str) -> dict:
    """``<disease name> <disease id> <species> <GSE> sample <n>``."""
    tokens = term.split()
    if len(tokens) < 6 or tokens[-2] != "sample" or not tokens[-3].startswith("GSE"):
        raise ValueError(f"unparsed term {term!r}")
    return {"name": " ".join(tokens[:-5]), "disease_id": tokens[-5], "species": tokens[-4],
            "series": tokens[-3], "sample": tokens[-1]}


def symbol_matcher(genes: np.ndarray):
    """Exact symbol, else the unique G_4 symbol with the same upper-case form, else None."""
    exact = set(np.asarray(genes, dtype=str).tolist())
    folded: dict[str, list[str]] = {}
    for name in sorted(exact):
        folded.setdefault(name.upper(), []).append(name)

    def match(symbol: str):
        if symbol in exact:
            return symbol, "exact"
        candidates = folded.get(symbol.upper(), [])
        if len(candidates) == 1:
            return candidates[0], "casefold"
        return None, "ambiguous" if candidates else "absent"
    return match


def signature_sets(up: list, down: list, match) -> tuple[set, set, dict]:
    """Covered up and down genes on G_4; a gene listed both ways is dropped from both."""
    counts = {"exact": 0, "casefold": 0, "absent": 0, "ambiguous": 0}
    sides = []
    for listed in (up, down):
        covered = set()
        for symbol in listed:
            name, kind = match(symbol)
            counts[kind] += 1
            if name is not None:
                covered.add(name)
        sides.append(covered)
    both = sides[0] & sides[1]
    counts["dropped_both"] = len(both)
    return sides[0] - both, sides[1] - both, counts


def disease_direction(up: set, down: set, genes: np.ndarray) -> np.ndarray:
    """(1_U - 1_W) / sqrt(|U| + |W|); for W empty this is ``pt.programme_vector`` bit for bit."""
    genes = np.asarray(genes, dtype=str)
    u = np.isin(genes, np.asarray(sorted(up), dtype=str)).astype(np.float64)
    w = np.isin(genes, np.asarray(sorted(down), dtype=str)).astype(np.float64)
    count = int(np.count_nonzero(u) + np.count_nonzero(w))
    vector = u - w
    return vector / np.sqrt(count) if count else vector


def registry_entry(vector: np.ndarray, k562_responses: np.ndarray, own: np.ndarray,
                   in_library: np.ndarray) -> dict:
    """``pt.build_registry``'s per-set entry for an arbitrary target vector."""
    covered = int(np.count_nonzero(vector))
    entry = {"covered": covered}
    if covered >= pt.MIN_COVERED:
        entry["primary"] = pt.inclusion_statistics(vector, k562_responses[:, in_library], own[in_library])
        entry["descriptive_all_k562"] = pt.inclusion_statistics(vector, k562_responses, own)
        entry["included"] = bool(entry["primary"]["split_half_spearman"] >= pt.MIN_SPLIT_HALF
                                 and entry["primary"]["generic_abs_spearman"] < pt.GENERIC_MAX)
    else:
        entry["included"] = False
    return entry


def cluster_labels(terms: list) -> dict[str, str]:
    """Connected components over shared disease id, case-folded disease name or GEO series.

    The label of a component is its lexicographically smallest term.
    """
    parent: dict[str, str] = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for term in terms:
        meta = parse_term(term)
        node = "term:" + term
        for key in ("id:" + meta["disease_id"], "name:" + meta["name"].casefold(), "gse:" + meta["series"]):
            union(node, key)
    members: dict[str, list] = {}
    for term in terms:
        members.setdefault(find("term:" + term), []).append(term)
    return {term: min(group) for group in members.values() for term in group}


def p16_contrasts(rows: dict) -> dict:
    """The contrasts of ``pt.stage_summarize``, in its order (checked exactly by gate G0b)."""
    k = pt.PRIMARY_K
    contrasts = {
        "PRIMARY: BASE+CED (FULL) - BASE": rows["CED|FULL|s1.0"] - rows["BASE|s1.0"],
        "KEY SECONDARY: BASE+KNN20 (FULL) - BASE+CED (FULL)": rows[f"KNN|{k}|FULL|s1.0"] - rows["CED|FULL|s1.0"],
        "BASE+KNN20 (FULL) - BASE": rows[f"KNN|{k}|FULL|s1.0"] - rows["BASE|s1.0"],
        "MEASURED - BASE": rows["MEASURED"] - rows["BASE|s1.0"],
        "KNN20 alone - CED alone": rows[f"KNN|{k}|EFFECT"] - rows["CED|EFFECT"],
        "CED alone - BASE": rows["CED|EFFECT"] - rows["BASE|s1.0"],
        "MEASURED - CED alone": rows["MEASURED"] - rows["CED|EFFECT"],
        "MEASURED - KNN20 alone": rows["MEASURED"] - rows[f"KNN|{k}|EFFECT"],
        "robustness EVAL: BASE+CED - BASE": rows["CED|EVAL|s1.0"] - rows["BASE|s1.0"],
        "robustness EVAL: BASE+KNN20 - BASE+CED": rows[f"KNN|{k}|EVAL|s1.0"] - rows["CED|EVAL|s1.0"],
    }
    for scale in (0.5, 2.0):
        contrasts[f"robustness s{scale}: BASE+CED - BASE"] = rows[f"CED|FULL|s{scale}"] - rows[f"BASE|s{scale}"]
        contrasts[f"robustness s{scale}: BASE+KNN20 - BASE+CED"] = (rows[f"KNN|{k}|FULL|s{scale}"]
                                                                     - rows[f"CED|FULL|s{scale}"])
    for kk in pt.KS:
        contrasts[f"curve: BASE+KNN{kk} (FULL) - BASE+CED (FULL)"] = (rows[f"KNN|{kk}|FULL|s1.0"]
                                                                       - rows["CED|FULL|s1.0"])
        contrasts[f"curve: KNN{kk} alone - CED alone"] = rows[f"KNN|{kk}|EFFECT"] - rows["CED|EFFECT"]
    return contrasts


def load_rows(output: Path) -> dict:
    """Pooled rows of the three held contexts, in ``pt.HELD`` order."""
    loaded = {}
    for held in pt.HELD:
        with np.load(Path(output) / f"rows_{held}.npz", allow_pickle=False) as store:
            loaded[held] = {key: store[key] for key in store.files}
    arms = [key for key in loaded[pt.HELD[0]] if key not in ("set", "sign", "view")]
    return {"labels": np.concatenate([loaded[h]["set"].astype(str) for h in pt.HELD]),
            "signs": np.concatenate([loaded[h]["sign"] for h in pt.HELD]),
            "context": np.concatenate([np.full(loaded[h]["set"].size, h) for h in pt.HELD]),
            "rows": {arm: np.concatenate([loaded[h][arm] for h in pt.HELD]) for arm in arms}}


def statistic(values: np.ndarray, clusters: np.ndarray, context: np.ndarray, signs: np.ndarray) -> dict:
    """``pt.stage_summarize``'s per-contrast record, with the clusters passed in."""
    from ..decision_consistent_effect_v1 import stats as st

    r = st.cluster_bootstrap_labels(values, clusters)
    return {"median": r["median"], "median_ci95": r["median_ci95"], "mean": r["mean"],
            "by_context_median": {h: float(np.median(values[context == h])) for h in pt.HELD},
            "by_sign_median": {str(s): float(np.median(values[signs == s])) for s in pt.SIGNS}}


def summarize_pooled(pooled: dict, clusters: np.ndarray) -> tuple[dict, dict]:
    """Contrasts and levels exactly as ``pt.stage_summarize`` computes them."""
    context, signs = pooled["context"], pooled["signs"]
    contrasts = p16_contrasts(pooled["rows"])
    results = {name: statistic(v, clusters, context, signs) for name, v in contrasts.items()}
    levels = {arm: statistic(v, clusters, context, signs) for arm, v in pooled["rows"].items()}
    return results, levels


def _canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, default=float))


# ----------------------------------------------------------------------------- stages

def stage_registry(args):
    from ..four_context_v1 import harness as hn

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "registry.json").exists():
        raise FileExistsError(output / "registry.json")
    recorded = Path(args.prereg_sha256).read_text().split()[0]
    if pt._sha256(Path(args.prereg)) != recorded:
        raise AssertionError("the preregistration differs from its recorded hash")
    for path, expected in ((args.up, UP_SHA256), (args.down, DOWN_SHA256)):
        if pt._sha256(Path(path)) != expected:
            raise AssertionError(f"{path} is not the preregistered library file")
    if pt._sha256(Path(args.hallmark_gmt)) != pt.GMT_SHA256:
        raise AssertionError("the Hallmark GMT is not the P1-6 file")

    genes = np.asarray([str(v) for v in np.load(args.genes, allow_pickle=True)])
    match = symbol_matcher(genes)
    k562 = hn.load_pack(pt.ANCHOR, args.packs)
    k562_ids = np.asarray(k562.ids, dtype=str)
    own = pt.own_columns(k562_ids, genes)
    library = pt.library_ids(Path(args.packs), pt.HELD)
    in_library = np.isin(k562_ids, np.asarray(sorted(library), dtype=str))

    # G0a: the Hallmark sets through this path give the P1-6 registry exactly.
    p16 = json.loads((Path(args.p16_dir) / "registry.json").read_text())
    hallmark = pt.parse_gmt(Path(args.hallmark_gmt))
    mismatched = []
    included_here = []
    for name in sorted(hallmark):
        up, down, _ = signature_sets(hallmark[name], [], match)
        entry = _canonical(registry_entry(disease_direction(up, down, genes), k562.responses, own, in_library))
        reference = p16["sets"][name]
        if any(entry.get(key) != reference.get(key) for key in COMPARED_KEYS):
            mismatched.append(name)
        if entry["included"]:
            included_here.append(name)
    gate = {"G0a_mismatched_sets": mismatched, "G0a_included_equal": included_here == p16["included"],
            "G0a_k562_candidates_primary_equal": int(in_library.sum()) == p16["k562_candidates_primary"]}
    gate["G0a_passes"] = bool(not mismatched and gate["G0a_included_equal"]
                              and gate["G0a_k562_candidates_primary_equal"])
    pt._write_json(output / "gate_G0a.json", gate)
    if not gate["G0a_passes"]:
        raise AssertionError(f"G0a failed: {gate}")

    up_library, down_library = parse_enrichr(Path(args.up)), parse_enrichr(Path(args.down))
    if set(up_library) != set(down_library):
        raise AssertionError("the up and down libraries carry different terms")
    terms = sorted(t for t in up_library if parse_term(t)["species"] == SPECIES)
    clusters = cluster_labels(terms)
    entries, members, matching = {}, {}, {"exact": 0, "casefold": 0, "absent": 0, "ambiguous": 0,
                                          "dropped_both": 0}
    for term in terms:
        up, down, counts = signature_sets(up_library[term], down_library[term], match)
        for key, value in counts.items():
            matching[key] += value
        entry = registry_entry(disease_direction(up, down, genes), k562.responses, own, in_library)
        entry.update(parse_term(term))
        entry.update({"listed_up": len(up_library[term]), "listed_down": len(down_library[term]),
                      "covered_up": len(up), "covered_down": len(down), "matching": counts,
                      "cluster": clusters[term]})
        entries[term] = entry
        listed = set(up_library[term]) | set(down_library[term])
        members[term] = sorted(listed | up | down | {match(s)[0] for s in listed if match(s)[0]})
    included = [t for t in terms if entries[t]["included"]]
    reversal = {t: -disease_direction(*signature_sets(up_library[t], down_library[t], match)[:2], genes)
                for t in included}
    vectors, labels, signs = [], [], []
    for term in included:
        for sign in pt.SIGNS:
            vectors.append(sign * reversal[term])
            labels.append(term)
            signs.append(sign)
    with (output / "targets.npz").open("xb") as stream:
        np.savez(stream, vectors=np.asarray(vectors), labels=np.asarray(labels, dtype=str),
                 signs=np.asarray(signs, dtype=np.int64), genes=genes)
    with (output / "signatures.gmt").open("x") as stream:
        for term in included:
            stream.write("\t".join([term, "na", *members[term]]) + "\n")
    included_clusters = sorted({clusters[t] for t in included})
    registry = {"signatures": entries, "included": included, "clusters_all_human": len(set(clusters.values())),
                "clusters_included": len(included_clusters),
                "disease_ids_included": len({entries[t]["disease_id"] for t in included}),
                "outcome_R0_fewer_than_min_clusters": len(included_clusters) < MIN_INCLUDED_CLUSTERS,
                "k562_candidates_primary": int(in_library.sum()), "k562_candidates_all": int(k562_ids.size),
                "matching_totals": matching, "species": SPECIES, "terms_total": len(up_library),
                "terms_human": len(terms), "genes": int(genes.size), "targets": len(labels),
                "up_sha256": UP_SHA256, "down_sha256": DOWN_SHA256, "gate": gate,
                "sign_convention": {"1": "reversal, disease to control", "-1": "mimic, control to disease"},
                "rule": {"min_covered": pt.MIN_COVERED, "min_split_half_spearman": pt.MIN_SPLIT_HALF,
                         "generic_max_abs_spearman": pt.GENERIC_MAX, "source": "P1-6, unchanged"},
                "runtime": pt._runtime()}
    pt._write_json(output / "registry.json", registry)
    print(json.dumps({"G0a": gate["G0a_passes"], "human": len(terms), "included": len(included),
                      "clusters_included": len(included_clusters), "matching": matching,
                      "R0": registry["outcome_R0_fewer_than_min_clusters"]}, indent=1))


def stage_summarize(args):
    output = Path(args.output_dir)
    if (output / "summary.json").exists():
        raise FileExistsError(output / "summary.json")

    # G0b: the P1-6 rows through this summary path give the P1-6 summary exactly.
    p16_dir = Path(args.p16_dir)
    p16_summary = json.loads((p16_dir / "summary.json").read_text())
    p16_pooled = load_rows(p16_dir)
    p16_results, p16_levels = summarize_pooled(p16_pooled, p16_pooled["labels"])
    gate = {"G0b_contrasts_equal": _canonical(p16_results) == p16_summary["contrasts"],
            "G0b_levels_equal": _canonical(p16_levels) == p16_summary["levels"]}
    gate["G0b_passes"] = bool(gate["G0b_contrasts_equal"] and gate["G0b_levels_equal"])
    pt._write_json(output / "gate_G0b.json", gate)
    if not gate["G0b_passes"]:
        raise AssertionError(f"G0b failed: {gate}")

    registry = json.loads((output / "registry.json").read_text())
    pooled = load_rows(output)
    labels, signs, context = pooled["labels"], pooled["signs"], pooled["context"]
    clusters = np.asarray([registry["signatures"][t]["cluster"] for t in labels.tolist()], dtype=str)
    disease_ids = np.asarray([registry["signatures"][t]["disease_id"] for t in labels.tolist()], dtype=str)
    results, levels = summarize_pooled(pooled, clusters)
    contrasts = p16_contrasts(pooled["rows"])
    by_sign = {}
    for name in BY_SIGN_CONTRASTS:
        for sign, tag in ((REVERSAL, "reversal"), (MIMIC, "mimic")):
            keep = signs == sign
            by_sign[f"{name} | {tag} only"] = statistic(contrasts[name][keep], clusters[keep], context[keep],
                                                        signs[keep])
    sensitivity = {name: statistic(contrasts[name], disease_ids, context, signs) for name in BY_SIGN_CONTRASTS[:2]}

    def above(name):
        return results[name]["median_ci95"][0] > 0

    outcome = {"n_included_signatures": len(registry["included"]),
               "n_included_clusters": registry["clusters_included"],
               "R0_reachability_only": registry["outcome_R0_fewer_than_min_clusters"],
               "R1_resolvable": above("MEASURED - BASE"),
               "R2_primary_above_zero": above("PRIMARY: BASE+CED (FULL) - BASE"),
               "R4_key_secondary_ci": results["KEY SECONDARY: BASE+KNN20 (FULL) - BASE+CED (FULL)"]["median_ci95"],
               "R5_base_no_better_than_random": levels["BASE|s1.0"]["median"] <= 0}
    summary = {"status": "revision_P1-6D_disease_signatures", "metric": "BU@20 (nRU@20) on E_h",
               "clusters": "connected components over disease id, case-folded name and GEO series",
               "rows": int(labels.size), "gate": gate, "outcome": outcome, "contrasts": results,
               "levels": levels, "by_sign": by_sign, "sensitivity_cluster_disease_id": sensitivity,
               "runtime": pt._runtime()}
    pt._write_json(output / "summary.json", summary)
    print(json.dumps(outcome, indent=1, default=float))
    for block in (results, by_sign, sensitivity):
        for name, value in block.items():
            if name.startswith("curve") or name.startswith("robustness"):
                continue
            print(f"{name}: {value['median']:+.4f} [{value['median_ci95'][0]:+.4f}, {value['median_ci95'][1]:+.4f}]",
                  {h: round(v, 4) for h, v in value["by_context_median"].items()})
    for arm in ("BASE|s1.0", "CED|FULL|s1.0", f"KNN|{pt.PRIMARY_K}|FULL|s1.0", "CED|EFFECT",
                f"KNN|{pt.PRIMARY_K}|EFFECT", "MEASURED", "MEMBER"):
        value = levels[arm]
        print(f"level {arm}: {value['median']:+.4f} [{value['median_ci95'][0]:+.4f}, {value['median_ci95'][1]:+.4f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("registry", "base", "run", "summarize"), required=True)
    parser.add_argument("--output-dir", dest="output_dir", required=True)
    parser.add_argument("--packs")
    parser.add_argument("--genes")
    parser.add_argument("--up")
    parser.add_argument("--down")
    parser.add_argument("--hallmark-gmt", dest="hallmark_gmt")
    parser.add_argument("--p16-dir", dest="p16_dir")
    parser.add_argument("--prereg")
    parser.add_argument("--prereg-sha256", dest="prereg_sha256")
    parser.add_argument("--config")
    parser.add_argument("--anchor-genes", dest="anchor_genes")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--held", choices=pt.HELD)
    parser.add_argument("--c018")
    parser.add_argument("--p0-rows", dest="p0_rows")
    parser.add_argument("--det4")
    args = parser.parse_args()
    if args.stage == "run":
        args.gmt = str(Path(args.output_dir) / "signatures.gmt")
    {"registry": stage_registry, "base": pt.stage_base, "run": pt.stage_run,
     "summarize": stage_summarize}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
