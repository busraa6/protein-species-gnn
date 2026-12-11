"""Train/validation/test splits.

random    stratified by species, as in the original project
homology  MMseqs2 clusters at 30% sequence identity are kept on one side of the split, so no test protein
          has a close relative in training (StratifiedGroupKFold keeps the species balance roughly equal)
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

TEST, VAL = 0.15, 0.15


def random_split(y: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=TEST, stratify=y, random_state=seed)
    train, val = train_test_split(rest, test_size=VAL / (1 - TEST), stratify=y[rest], random_state=seed)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def group_split(y: np.ndarray, groups: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    idx = np.arange(len(y))
    outer = StratifiedGroupKFold(n_splits=round(1 / TEST), shuffle=True, random_state=seed)
    rest, test = next(outer.split(idx, y, groups))
    inner = StratifiedGroupKFold(n_splits=round((1 - TEST) / VAL), shuffle=True, random_state=seed)
    tr, va = next(inner.split(rest, y[rest], groups[rest]))
    return {"train": np.sort(rest[tr]), "val": np.sort(rest[va]), "test": np.sort(test)}


def mmseqs_binary() -> str | None:
    """Path of the MMseqs2 program: on PATH, or the static build unpacked by the Kaggle notebook."""
    if shutil.which("mmseqs"):
        return shutil.which("mmseqs")
    local = Path("/kaggle/working/mmseqs/bin/mmseqs")
    return str(local) if local.is_file() else None


def write_fasta(path: Path, ids: list[str], seqs: list[str]) -> None:
    path.write_text("".join(f">{i}\n{s}\n" for i, s in zip(ids, seqs)))


def clusters(ids: list[str], seqs: list[str], work: Path, min_id: float = 0.3, cov: float = 0.8) -> np.ndarray:
    """Cluster index of every protein (easy-cluster, coverage of both sequences >= cov)."""
    mm = mmseqs_binary()
    work.mkdir(parents=True, exist_ok=True)
    write_fasta(work / "all.fasta", ids, seqs)
    subprocess.run([mm, "easy-cluster", str(work / "all.fasta"), str(work / "clu"), str(work / "tmp"),
                    "--min-seq-id", str(min_id), "-c", str(cov), "--cov-mode", "0", "-v", "1"], check=True)
    tab = pd.read_csv(work / "clu_cluster.tsv", sep="\t", header=None, names=["rep", "member"])
    rep = dict(zip(tab["member"], tab["rep"]))
    codes = {r: k for k, r in enumerate(sorted(set(rep.values())))}
    return np.array([codes[rep[i]] for i in ids])


def max_identity_to_train(ids: list[str], seqs: list[str], split: dict, work: Path) -> np.ndarray:
    """Highest sequence identity of each test protein to any training protein (0 when MMseqs2 finds no hit)."""
    mm = mmseqs_binary()
    work.mkdir(parents=True, exist_ok=True)
    te, tr = split["test"], split["train"]
    write_fasta(work / "test.fasta", [ids[i] for i in te], [seqs[i] for i in te])
    write_fasta(work / "train.fasta", [ids[i] for i in tr], [seqs[i] for i in tr])
    out = work / "hits.m8"
    subprocess.run([mm, "easy-search", str(work / "test.fasta"), str(work / "train.fasta"), str(out), str(work / "tmp"),
                    "-e", "1e-3", "-v", "1"], check=True)
    hits = pd.read_csv(out, sep="\t", header=None).iloc[:, :3] if out.stat().st_size else pd.DataFrame(columns=[0, 1, 2])
    best = hits.groupby(0)[2].max().to_dict()
    return np.array([best.get(ids[i], 0.0) for i in te], dtype=np.float32)
