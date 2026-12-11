"""Why composition separates the species: amino-acid usage follows genome GC content.

Codons of Phe, Tyr, Met, Ile, Asn and Lys (FYMINK) are AT-rich; codons of Gly, Ala, Arg and Pro (GARP) are GC-rich.
An AT-rich genome therefore makes proteins richer in FYMINK and poorer in GARP residues.

    python -m protein_gnn.analysis --work data/work --out results
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from .data import AA, GENOME_GC, SPECIES
from .features import composition, kept

FYMINK, GARP = set("FYMINK"), set("GARP")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    proteins = pickle.load(open(Path(args.work) / "proteins.pkl", "rb"))

    rows = []
    for p in proteins:
        s = p["sequence"].replace("X", "")
        rows.append({"accession": p["accession"], "species": p["species"], "length": len(p["sequence"]),
                     "mean_plddt": float(p["plddt"].mean()), "share_plddt_ge_70": float(len(kept(p)) / len(p["sequence"])),
                     "fymink": sum(a in FYMINK for a in s) / len(s), "garp": sum(a in GARP for a in s) / len(s),
                     **{f"f_{a}": v for a, v in zip(AA, composition(s))}})
    df = pd.DataFrame(rows)
    df["garp_minus_fymink"] = df["garp"] - df["fymink"]
    df.to_csv(out / "composition.csv", index=False, float_format="%.5f")

    per = df.groupby("species").agg(n=("accession", "size"), length_median=("length", "median"),
                                    mean_plddt=("mean_plddt", "mean"), fymink=("fymink", "mean"), garp=("garp", "mean"),
                                    garp_minus_fymink=("garp_minus_fymink", "mean")).reindex(SPECIES)
    per["genome_gc"] = [GENOME_GC[s] for s in per.index]
    y = df["species"].map({s: i for i, s in enumerate(SPECIES)}).to_numpy()
    freq = df[[f"f_{a}" for a in AA]].to_numpy()
    mi = mutual_info_classif(freq, y, random_state=0)
    top = sorted(zip(AA, mi), key=lambda t: -t[1])
    result = {"per_species": per.round(4).reset_index().to_dict(orient="records"),
              "spearman_gc_vs_garp_minus_fymink": float(per[["genome_gc", "garp_minus_fymink"]].corr("spearman").iloc[0, 1]),
              "mutual_information_frequency": [{"aa": a, "mi": round(float(v), 4)} for a, v in top],
              "species_mean_frequency": df.groupby("species")[[f"f_{a}" for a in AA]].mean().reindex(SPECIES)
                                          .round(4).to_dict(orient="index")}
    (out / "analysis.json").write_text(json.dumps(result, indent=1))
    print(per.round(3).to_string())
    print("top MI:", ", ".join(f"{a} {v:.3f}" for a, v in top[:8]))


if __name__ == "__main__":
    main()
