"""Protein-level features for the baselines and residue graphs for the GNNs.

Graph nodes are residues with pLDDT >= 70 (the usual confidence cut-off for AlphaFold models); edges join residues whose C-alpha atoms
are closer than 8 Å. Graph variants:

  full       amino-acid one-hot + pLDDT, 8 Å contact edges              (the base setup)
  no_edges   same node features, no edges                               (a GNN that can only see composition)
  chain      same node features, edges only between sequence neighbours (chain order without 3D contacts)
  geometry   no amino-acid identity: pLDDT and rotation-invariant geometry, 8 Å contact edges
  full_geo   amino-acid one-hot + pLDDT + geometry, 8 Å contact edges
"""

import numpy as np
import torch

from .data import AA

PLDDT_MIN = 70.0
CUTOFF = 8.0
VARIANTS = ["full", "no_edges", "chain", "geometry", "full_geo"]
AA_INDEX = {a: i for i, a in enumerate(AA)}
DIPEPTIDES = [a + b for a in AA for b in AA]
GEO_NAMES = ["plddt", "degree_8A", "neighbours_12A", "dist_to_centroid_rg", "cos_angle", "sin_dihedral",
             "cos_dihedral", "relative_position"]


def onehot(seq: str) -> np.ndarray:
    x = np.zeros((len(seq), 20), np.float32)
    for i, a in enumerate(seq):
        if a in AA_INDEX:
            x[i, AA_INDEX[a]] = 1.0
    return x


def composition(seq: str) -> np.ndarray:
    x = onehot(seq)
    return x.sum(0) / max(1.0, x.sum())


def dipeptide(seq: str) -> np.ndarray:
    v = np.zeros(400, np.float32)
    for a, b in zip(seq, seq[1:]):
        if a in AA_INDEX and b in AA_INDEX:
            v[AA_INDEX[a] * 20 + AA_INDEX[b]] += 1
    return v / max(1.0, v.sum())


def kept(p: dict) -> np.ndarray:
    return np.flatnonzero(p["plddt"] >= PLDDT_MIN)


def protein_table(proteins: list[dict]) -> dict[str, np.ndarray]:
    """Feature matrices of the sequence baselines. Composition uses the graph nodes (pLDDT >= 70), so the
    composition baseline sees exactly the residues the GNNs see; dipeptides use the full sequence."""
    comp, dip, glob = [], [], []
    for p in proteins:
        k = kept(p)
        node_seq = "".join(p["sequence"][i] for i in k)
        comp.append(composition(node_seq))
        dip.append(dipeptide(p["sequence"]))
        glob.append([np.log(len(p["sequence"])), np.log(max(1, len(k))), p["plddt"].mean() / 100, len(k) / len(p["sequence"])])
    comp, dip, glob = np.array(comp), np.array(dip), np.array(glob, np.float32)
    return {"composition": np.hstack([comp, glob]), "dipeptide": np.hstack([comp, dip, glob])}


def geometry(ca: np.ndarray, plddt: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Rotation- and translation-invariant per-residue features of the full C-alpha trace."""
    n = len(ca)
    deg8 = ((dist < CUTOFF).sum(1) - 1) / 20.0
    nb12 = ((dist < 12.0).sum(1) - 1) / 40.0
    centre = ca.mean(0)
    rg = np.sqrt(((ca - centre) ** 2).sum(1).mean()) + 1e-6
    dcen = np.linalg.norm(ca - centre, axis=1) / rg
    cos_a = np.zeros(n, np.float32)  # virtual bond angle at residue i (i-1, i, i+1)
    sin_d, cos_d = np.zeros(n, np.float32), np.zeros(n, np.float32)  # virtual dihedral (i-1, i, i+1, i+2)
    if n >= 3:
        u, v = ca[:-2] - ca[1:-1], ca[2:] - ca[1:-1]
        cos_a[1:-1] = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-6)
    if n >= 4:
        b0, b1, b2 = ca[1:-2] - ca[:-3], ca[2:-1] - ca[1:-2], ca[3:] - ca[2:-1]
        n0, n1 = np.cross(b0, b1), np.cross(b1, b2)
        m = np.cross(n0, b1 / (np.linalg.norm(b1, axis=1, keepdims=True) + 1e-6))
        ang = np.arctan2((m * n1).sum(1), (n0 * n1).sum(1))
        sin_d[1:-2], cos_d[1:-2] = np.sin(ang), np.cos(ang)
    pos = np.arange(n) / max(1, n - 1)
    return np.stack([plddt / 100.0, deg8, nb12, dcen, cos_a, sin_d, cos_d, pos], 1).astype(np.float32)


def graph_arrays(p: dict) -> dict:
    """Everything the graph variants need for one protein, computed once."""
    ca = p["ca"].astype(np.float64)
    dist = np.sqrt(((ca[:, None, :] - ca[None, :, :]) ** 2).sum(-1))
    geo = geometry(ca, p["plddt"], dist)
    k = kept(p)
    sub = dist[np.ix_(k, k)]
    src, dst = np.nonzero((sub < CUTOFF) & (sub > 0))
    seqpos = k
    chain = np.flatnonzero(np.diff(seqpos) == 1)
    chain_src = np.concatenate([chain, chain + 1])
    chain_dst = np.concatenate([chain + 1, chain])
    aa = onehot("".join(p["sequence"][i] for i in k))
    pl = (p["plddt"][k] / 100.0)[:, None].astype(np.float32)
    return {"aa": aa, "plddt": pl, "geo": geo[k], "contact": np.stack([src, dst]).astype(np.int64),
            "chain": np.stack([chain_src, chain_dst]).astype(np.int64), "label": p["label"]}


def to_data(g: dict, variant: str):
    from torch_geometric.data import Data

    if variant in ("full", "no_edges", "chain"):
        x = np.hstack([g["aa"], g["plddt"]])
    elif variant == "geometry":
        x = g["geo"]
    elif variant == "full_geo":
        x = np.hstack([g["aa"], g["geo"]])
    else:
        raise ValueError(variant)
    if variant == "no_edges":
        ei = np.zeros((2, 0), np.int64)
    elif variant == "chain":
        ei = g["chain"]
    else:
        ei = g["contact"]
    return Data(x=torch.from_numpy(np.ascontiguousarray(x)), edge_index=torch.from_numpy(np.ascontiguousarray(ei)),
                y=torch.tensor([g["label"]]))
