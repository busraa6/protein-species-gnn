"""Download the AlphaFold structures of the 2,000 proteins and parse them into one table.

    python -m protein_gnn.data --out data/work            # download from the AlphaFold DB
    python -m protein_gnn.data --pdb-dir <folder> --out data/work   # use PDB files already on disk

Writes data/work/proteins.pkl: one dict per protein with the accession, species, label, the full
sequence, per-residue pLDDT and C-alpha coordinates.
"""

import argparse
import json
import pickle
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SPECIES = ["P_falciparum", "K_pneumoniae", "M_tuberculosis", "H_pylori"]
LABEL = {s: i for i, s in enumerate(SPECIES)}
# Strain of each reference proteome (from the PDB headers) and the approximate GC content of its genome in percent,
# as published with the genome sequences (rounded; used only to order the species in the composition analysis).
STRAIN = {"P_falciparum": "Plasmodium falciparum 3D7", "K_pneumoniae": "Klebsiella pneumoniae HS11286",
          "M_tuberculosis": "Mycobacterium tuberculosis H37Rv", "H_pylori": "Helicobacter pylori 26695"}
GENOME_GC = {"P_falciparum": 19.4, "K_pneumoniae": 57.5, "M_tuberculosis": 65.6, "H_pylori": 38.9}

AA = "ACDEFGHIKLMNPQRSTVWY"
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
         "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
         "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
API = "https://alphafold.ebi.ac.uk/api/prediction/{}"
FILES = "https://alphafold.ebi.ac.uk/files/{}"
MODEL_VERSION = "v6"  # the version of the original 2,000 files
ROOT = Path(__file__).resolve().parents[2]


def read_accessions(path: Path = ROOT / "data" / "accessions.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    assert set(df["species"]) <= set(SPECIES), set(df["species"]) - set(SPECIES)
    return df


def _get(url: str, tries: int = 8) -> bytes | None:
    """GET with backoff; honours Retry-After on HTTP 429. Returns None on 404."""
    import urllib.error

    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            wait = float(e.headers.get("Retry-After") or 0) if e.code == 429 else 0
            time.sleep(max(wait, 2.0 * 2 ** k) + random.random())
        except Exception:
            time.sleep(2.0 * 2 ** k + random.random())
    raise RuntimeError(f"gave up after {tries} tries: {url}")


def fetch(acc: str, out_dir: Path) -> Path | None:
    """Download the AlphaFold model of one UniProt accession; returns its path or None.
    Tries the direct file URL of the current model version first and asks the API only if that is missing."""
    have = sorted(out_dir.glob(f"AF-{acc}-F1-model_v*.pdb"))
    if have:
        return have[-1]
    try:
        name = f"AF-{acc}-F1-model_{MODEL_VERSION}.pdb"
        body = _get(FILES.format(name))
        if body is None:
            entries = json.loads(_get(API.format(acc)) or b"[]")
            if not entries:
                print(f"  {acc}: not in the AlphaFold DB", flush=True)
                return None
            url = entries[0]["pdbUrl"]
            name, body = url.rsplit("/", 1)[-1], _get(url)
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / name
        dest.write_bytes(body)
        return dest
    except Exception as e:
        print(f"  {acc}: download failed ({e})", flush=True)
        return None


def download(accs: list[str], out_dir: Path, workers: int = 3) -> dict[str, Path]:
    """Polite parallel download (the AlphaFold DB rate-limits), then one slow sequential pass over the failures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        paths = dict(zip(accs, pool.map(lambda a: fetch(a, out_dir), accs)))
    retry = [a for a, p in paths.items() if p is None]
    if retry:
        print(f"retrying {len(retry)} failed downloads one at a time", flush=True)
        for a in retry:
            time.sleep(1.0)
            paths[a] = fetch(a, out_dir)
    return {a: p for a, p in paths.items() if p is not None}


def parse_pdb(path: Path) -> dict:
    """C-alpha trace of a single-chain AlphaFold model: sequence, pLDDT (B-factor column) and coordinates."""
    seq, plddt, ca = [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            seq.append(THREE.get(line[17:20], "X"))
            ca.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            plddt.append(float(line[60:66]))
    return {"sequence": "".join(seq), "plddt": np.array(plddt, np.float32), "ca": np.array(ca, np.float32),
            "model": path.name.rsplit("model_", 1)[-1].removesuffix(".pdb")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accessions", default=str(ROOT / "data" / "accessions.csv"))
    ap.add_argument("--pdb-dir", default=None, help="folder that already holds AF-*.pdb files (searched recursively)")
    ap.add_argument("--out", default=str(ROOT / "data" / "work"))
    ap.add_argument("--limit", type=int, default=0, help="first N proteins per species (smoke tests)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    acc = read_accessions(Path(args.accessions))
    if args.limit:
        acc = acc.groupby("species", sort=False).head(args.limit).reset_index(drop=True)

    t0 = time.time()
    if args.pdb_dir:
        found = {p.name.split("-")[1]: p for p in Path(args.pdb_dir).rglob("AF-*-F1-model_v*.pdb")}
        paths = {a: found[a] for a in acc["accession"] if a in found}
    else:
        paths = download(list(acc["accession"]), out / "pdb")
    missing = sorted(set(acc["accession"]) - set(paths))
    print(f"structures: {len(paths)} of {len(acc)} ({time.time() - t0:.0f}s), missing {len(missing)}", flush=True)

    proteins = []
    for a, s in zip(acc["accession"], acc["species"]):
        if a not in paths:
            continue
        p = parse_pdb(paths[a])
        proteins.append({"accession": a, "species": s, "label": LABEL[s], **p})
    with open(out / "proteins.pkl", "wb") as f:
        pickle.dump(proteins, f)

    lengths = np.array([len(p["sequence"]) for p in proteins])
    mean_plddt = np.array([p["plddt"].mean() for p in proteins])
    summary = {"proteins": len(proteins), "missing": missing,
               "per_species": pd.Series([p["species"] for p in proteins]).value_counts().to_dict(),
               "model_versions": pd.Series([p["model"] for p in proteins]).value_counts().to_dict(),
               "length_median": float(np.median(lengths)), "length_range": [int(lengths.min()), int(lengths.max())],
               "mean_plddt_median": float(np.median(mean_plddt)),
               "share_mean_plddt_above_70": float((mean_plddt > 70).mean()),
               "unknown_residues": int(sum(p["sequence"].count("X") for p in proteins))}
    (out / "data_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "missing"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
