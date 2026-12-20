#!/usr/bin/env python3
"""Are the gains concentrated in queries from large complexes?

Definition fixed before any stratified number was computed (2026-11-06):

- Annotation: Complex Portal human complexes (``9606.tsv``), participants taken from the
  expanded participant list when present, else the identifier column. UniProt accessions
  are mapped to gene symbols through the GO annotation file (UniProtKB rows, column 2 to
  column 3). Isoform and chain suffixes are dropped. Non-protein participants are ignored.
- Complex size: number of distinct mapped gene symbols.
- Primary strata of a query gene: LARGE if it belongs to any complex with at least 10 genes,
  SMALL if it belongs only to smaller complexes, NONE if it belongs to no complex.
  Secondary threshold: 20 genes. Named families (descriptive only): complexes whose name
  contains "ribosom", "mediator" or "proteasome".
- Statistic: per stratum, pooled paired median BU@20 of each contrast with the query-gene
  cluster bootstrap; and LARGE minus NONE as a difference of stratum medians, with groups
  resampled independently by query gene.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..decision_consistent_effect_v1 import stats as st

HELD = ("RPE1", "HepG2", "Jurkat")
THRESHOLDS = (10, 20)
FAMILIES = {"ribosome": "ribosom", "mediator": "mediator", "proteasome": "proteasome"}
ACCESSION = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})")
REPLICATES = 10000
SEED = 20260916


def symbol_map(gaf: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with gzip.open(gaf, "rt") as stream:
        for line in stream:
            if line.startswith("!"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) > 2 and fields[0] == "UniProtKB":
                mapping.setdefault(fields[1], fields[2])
    return mapping


def complexes(tsv: Path, mapping: dict[str, str]) -> list[dict]:
    result = []
    with tsv.open() as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        name_at = header.index("Recommended name")
        ident_at = header.index("Identifiers (and stoichiometry) of molecules in complex")
        expanded_at = header.index("Expanded participant list")
        for fields in reader:
            source = fields[expanded_at] if len(fields) > expanded_at and fields[expanded_at] not in ("", "-") \
                else fields[ident_at]
            genes = set()
            for token in source.split("|"):
                match = ACCESSION.match(token.strip())
                if match and match.group(1) in mapping:
                    genes.add(mapping[match.group(1)])
            if genes:
                result.append({"id": fields[0], "name": fields[name_at], "genes": genes})
    return result


def strata(genes: np.ndarray, annotated: list[dict], threshold: int) -> np.ndarray:
    largest = {}
    for entry in annotated:
        for gene in entry["genes"]:
            largest[gene] = max(largest.get(gene, 0), len(entry["genes"]))
    return np.asarray(["LARGE" if largest.get(g, 0) >= threshold else ("SMALL" if g in largest else "NONE")
                       for g in genes.tolist()])


def median_draws(values: np.ndarray, labels: np.ndarray, generator) -> np.ndarray:
    clusters = np.unique(labels)
    members = [np.flatnonzero(labels == c) for c in clusters]
    draws = np.empty(REPLICATES)
    for index in range(REPLICATES):
        chosen = generator.integers(0, clusters.size, clusters.size)
        draws[index] = np.median(values[np.concatenate([members[c] for c in chosen])])
    return draws


def run(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    mapping = symbol_map(Path(args.gaf))
    annotated = complexes(Path(args.complexes), mapping)
    rows: dict[str, dict] = {}
    for held in HELD:
        merged = {}
        for directory in args.rows:
            with np.load(Path(directory) / f"rows_{held}.npz", allow_pickle=False) as store:
                labels = store["query_gene"].astype(str)
                if "query_gene" in merged and not np.array_equal(merged["query_gene"], labels):
                    raise AssertionError(f"{held}: row files disagree on query order")
                merged.update({key: store[key] for key in store.files})
                merged["query_gene"] = labels
        rows[held] = merged
    labels = np.concatenate([rows[h]["query_gene"] for h in HELD])
    contexts = np.concatenate([[h] * rows[h]["query_gene"].size for h in HELD])

    contrasts = {"CED|FULL - BASE": ("CED|FULL", "BASE"), "CED|EVAL - BASE": ("CED|EVAL", "BASE")}
    for k in (5, 20, 200):
        contrasts[f"KNN|raw|{k}|FULL - BASE"] = (f"KNN|raw|{k}|FULL", "BASE")
        contrasts[f"KNN|raw|{k}|FULL - CED|FULL"] = (f"KNN|raw|{k}|FULL", "CED|FULL")
    for m in (1, 5, 20):
        key = f"PROX|{m}|FULL"
        if key in rows[HELD[0]]:
            contrasts[f"{key} - BASE"] = (key, "BASE")

    unique_genes = np.unique(labels)
    record = {"schema": "VCDESIGN_REBUTTAL_COMPLEX_STRATA", "metric": "BU@20",
              "annotation": {"complexes_with_mapped_genes": len(annotated),
                             "query_genes": int(unique_genes.size),
                             "query_genes_in_any_complex": int(sum(
                                 any(g in e["genes"] for e in annotated) for g in unique_genes))},
              "thresholds": {}}
    for threshold in THRESHOLDS:
        group = strata(labels, annotated, threshold)
        block = {"query_genes": {s: int(np.unique(labels[group == s]).size) for s in ("LARGE", "SMALL", "NONE")},
                 "rows": {s: int((group == s).sum()) for s in ("LARGE", "SMALL", "NONE")},
                 "contrasts": {}}
        for name, (first, second) in contrasts.items():
            values = np.concatenate([rows[h][first] - rows[h][second] for h in HELD])
            entry = {}
            for s in ("LARGE", "SMALL", "NONE"):
                mask = group == s
                result = st.cluster_bootstrap_labels(values[mask], labels[mask])
                entry[s] = {"median": result["median"], "median_ci95": result["median_ci95"],
                            "by_context_median": {h: float(np.median(values[mask & (contexts == h)]))
                                                  for h in HELD if (mask & (contexts == h)).any()}}
            generator = np.random.default_rng(SEED)
            large = median_draws(values[group == "LARGE"], labels[group == "LARGE"], generator)
            none = median_draws(values[group == "NONE"], labels[group == "NONE"], generator)
            difference = large - none
            entry["LARGE_minus_NONE"] = {
                "point": float(np.median(values[group == "LARGE"]) - np.median(values[group == "NONE"])),
                "ci95": [float(np.quantile(difference, 0.025)), float(np.quantile(difference, 0.975))]}
            block["contrasts"][name] = entry
        record["thresholds"][str(threshold)] = block
        print("threshold", threshold, block["query_genes"], flush=True)
        for name, entry in block["contrasts"].items():
            print("  ", name, {s: round(entry[s]["median"], 4) for s in ("LARGE", "SMALL", "NONE")},
                  "L-N", round(entry["LARGE_minus_NONE"]["point"], 4),
                  [round(v, 4) for v in entry["LARGE_minus_NONE"]["ci95"]], flush=True)

    families = {}
    for family, pattern in FAMILIES.items():
        members = set().union(*[e["genes"] for e in annotated if pattern in e["name"].lower()] or [set()])
        mask = np.isin(labels, sorted(members))
        values = np.concatenate([rows[h]["CED|FULL"] - rows[h]["BASE"] for h in HELD])
        families[family] = {"query_genes": int(np.unique(labels[mask]).size), "rows": int(mask.sum()),
                            "CED|FULL - BASE median": float(np.median(values[mask])) if mask.any() else None}
    record["named_families_descriptive"] = families
    record["runtime"] = {"timestamp": datetime.now(timezone.utc).isoformat(),
                         "python": platform.python_version(), "numpy": np.__version__}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print("families", families)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--complexes", required=True, help="Complex Portal 9606.tsv")
    parser.add_argument("--gaf", required=True, help="goa_human.gaf.gz")
    parser.add_argument("--rows", action="append", required=True, help="directory with rows_<held>.npz")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
