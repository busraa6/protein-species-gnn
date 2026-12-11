"""All experiments: sequence baselines, ESM-2, GNN variants, ensembles, on a random and a homology-aware split.

    python -m protein_gnn.run --work data/work --out results

Writes results/metrics.json (summary), results/runs.csv (one row per trained model), results/test_probs.npz
(seed-averaged test probabilities), results/splits.json and results/identity.json.
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import esm, features, gnn, splits
from .data import SPECIES

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def scores(y: np.ndarray, prob: np.ndarray) -> dict:
    pred = prob.argmax(1)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
            "recall": dict(zip(SPECIES, map(float, recall_score(y, pred, average=None, labels=range(4))))),
            "log_loss": float(log_loss(y, np.clip(prob, 1e-7, 1), labels=range(4)))}


def logistic(xtr, ytr, xva, yva, xte) -> tuple[np.ndarray, np.ndarray, float]:
    best = None
    for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(xtr, ytr)
        pv = m.predict_proba(xva)
        loss = log_loss(yva, pv, labels=range(4))
        if best is None or loss < best[0]:
            best = (loss, c, pv, m.predict_proba(xte))
    return best[2], best[3], best[1]


def fit_weights(probs_val: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Non-negative weights summing to one that minimise the validation log loss of the averaged probabilities."""
    stack = np.stack(probs_val)

    def loss(z):
        w = np.exp(z) / np.exp(z).sum()
        p = np.tensordot(w, stack, 1)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1)).mean()

    z = minimize(loss, np.zeros(len(stack)), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4}).x
    return np.exp(z) / np.exp(z).sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--variants", nargs="+", default=features.VARIANTS)
    ap.add_argument("--archs", nargs="+", default=gnn.ARCHS)
    ap.add_argument("--esm", nargs="*", default=list(esm.MODELS))
    args = ap.parse_args()
    work, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device {device}")

    proteins = pickle.load(open(work / "proteins.pkl", "rb"))
    ids = [p["accession"] for p in proteins]
    seqs = [p["sequence"].replace("X", "") for p in proteins]
    y = np.array([p["label"] for p in proteins])
    log(f"{len(proteins)} proteins")

    # ---- splits
    split_sets = {"random": splits.random_split(y)}
    info = {}
    if splits.mmseqs_binary():
        clu = splits.clusters(ids, seqs, work / "mmseqs")
        sizes = pd.Series(clu).value_counts()
        mixed = pd.DataFrame({"c": clu, "y": y}).groupby("c")["y"].nunique()
        info["clusters"] = {"n": int(len(sizes)), "singletons": int((sizes == 1).sum()), "largest": int(sizes.max()),
                            "proteins_in_multi_member_clusters": int(sizes[sizes > 1].sum()),
                            "clusters_with_two_or_more_species": int((mixed > 1).sum())}
        split_sets["homology"] = splits.group_split(y, clu)
        for name, sp in split_sets.items():
            ident = splits.max_identity_to_train(ids, seqs, sp, work / f"mmseqs_{name}")
            info[name] = {"test_with_train_hit": float((ident > 0).mean()), "test_identity_ge_0.3": float((ident >= 0.3).mean()),
                          "test_identity_ge_0.5": float((ident >= 0.5).mean()), "median_identity_of_hits":
                          float(np.median(ident[ident > 0])) if (ident > 0).any() else 0.0}
            np.save(out / f"identity_{name}.npy", ident)
    else:
        log("MMseqs2 not found: homology split skipped")
    (out / "identity.json").write_text(json.dumps(info, indent=1))
    (out / "splits.json").write_text(json.dumps({n: {k: [ids[i] for i in v] for k, v in sp.items()}
                                                 for n, sp in split_sets.items()}))
    for n, sp in split_sets.items():
        log(f"split {n}: " + ", ".join(f"{k} {len(v)} {np.bincount(y[v], minlength=4).tolist()}" for k, v in sp.items()))
    log(f"identity: {info}")

    # ---- sequence features and ESM-2 embeddings
    table = features.protein_table(proteins)
    for key in args.esm:
        f = work / f"emb_{key}.npy"
        if not f.exists():
            log(f"embedding {key}")
            np.save(f, esm.embed(seqs, esm.MODELS[key], device))
        table[key] = np.load(f)
    log("features: " + ", ".join(f"{k} {v.shape}" for k, v in table.items()))

    # ---- graphs
    arrays = [features.graph_arrays(p) for p in proteins]
    log(f"graphs: median {np.median([len(a['aa']) for a in arrays]):.0f} nodes, "
        f"median {np.median([a['contact'].shape[1] for a in arrays]):.0f} directed contact edges")

    runs, summary, test_probs = [], {}, {}

    def record(split, family, model, prob_val, prob_test, sp, seed=None, extra=None):
        s = scores(y[sp["test"]], prob_test)
        runs.append({"split": split, "family": family, "model": model, "seed": seed,
                     "val_accuracy": float(accuracy_score(y[sp["val"]], prob_val.argmax(1))),
                     "test_accuracy": s["accuracy"], "test_macro_f1": s["macro_f1"], **(extra or {})})

    def save():
        pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
        (out / "metrics.json").write_text(json.dumps(summary, indent=1))
        np.savez_compressed(out / "test_probs.npz", **test_probs)

    for split, sp in split_sets.items():
        tr, va, te = sp["train"], sp["val"], sp["test"]
        res = summary.setdefault(split, {})
        avg_val, avg_test = {}, {}

        def summarise(model, family, pv_list, pt_list, extra=None):
            pv, pt = np.mean(pv_list, 0), np.mean(pt_list, 0)
            accs = [accuracy_score(y[te], p.argmax(1)) for p in pt_list]
            f1s = [f1_score(y[te], p.argmax(1), average="macro") for p in pt_list]
            res[model] = {"family": family, "n_seeds": len(pt_list),
                          "test_accuracy_mean": float(np.mean(accs)), "test_accuracy_sd": float(np.std(accs)),
                          "test_macro_f1_mean": float(np.mean(f1s)), "test_macro_f1_sd": float(np.std(f1s)),
                          "seed_average": scores(y[te], pt),
                          "val_accuracy_mean": float(np.mean([accuracy_score(y[va], p.argmax(1)) for p in pv_list])),
                          **(extra or {})}
            avg_val[model], avg_test[model] = pv, pt
            test_probs[f"{split}|{model}"] = pt.astype(np.float32)
            log(f"{split:8s} {model:28s} test acc {np.mean(accs):.3f} ± {np.std(accs):.3f}")
            save()

        # baselines
        for feat in [k for k in ("composition", "dipeptide") if k in table] + [k for k in args.esm if k in table]:
            x = table[feat]
            pv, pt, c = logistic(x[tr], y[tr], x[va], y[va], x[te])
            record(split, "sequence", f"{feat} + logistic", pv, pt, sp, extra={"C": c})
            summarise(f"{feat} + logistic", "esm" if feat.startswith("esm") else "sequence", [pv], [pt], {"C": c})
        for feat in ("composition", "dipeptide"):
            x = table[feat]
            pvs, pts = [], []
            for seed in range(args.seeds):
                rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed).fit(x[tr], y[tr])
                pvs.append(rf.predict_proba(x[va]))
                pts.append(rf.predict_proba(x[te]))
                record(split, "sequence", f"{feat} + random forest", pvs[-1], pts[-1], sp, seed)
            summarise(f"{feat} + random forest", "sequence", pvs, pts)

        # GNNs
        for variant in args.variants:
            data = [features.to_data(a, variant) for a in arrays]
            dtr, dva, dte = [data[i] for i in tr], [data[i] for i in va], [data[i] for i in te]
            from torch_geometric.loader import DataLoader
            lva, lte = DataLoader(dva, batch_size=128), DataLoader(dte, batch_size=128)
            for arch in args.archs:
                pvs, pts, info_runs = [], [], []
                for seed in range(args.seeds):
                    model, h = gnn.train(arch, dtr, dva, seed, device, epochs=args.epochs, patience=args.patience)
                    pv, _ = gnn.predict(model, lva, device)
                    pt, _ = gnn.predict(model, lte, device)
                    pvs.append(pv)
                    pts.append(pt)
                    info_runs.append(h)
                    record(split, "gnn", f"{arch} {variant}", pv, pt, sp, seed,
                           {"arch": arch, "variant": variant, "epochs": h["epochs"], "best_epoch": h["best_epoch"],
                            "seconds": round(h["seconds"], 1)})
                summarise(f"{arch} {variant}", "gnn", pvs, pts,
                          {"arch": arch, "variant": variant,
                           "best_epoch_mean": float(np.mean([h["best_epoch"] for h in info_runs])),
                           "seconds_per_run": float(np.mean([h["seconds"] for h in info_runs]))})

        # ensembles: weights fitted on validation, all members trained on the training split only
        sets = {"GNN ensemble (GCN, GAT, GIN full)": [m for m in ("GCN full", "GAT full", "GIN full") if m in avg_val],
                "all-model ensemble": [m for m in ("composition + random forest", "esm2-650M + logistic",
                                                   "GCN full", "GAT full", "GIN full", "GIN full_geo") if m in avg_val]}
        for name, members in sets.items():
            if len(members) < 2:
                continue
            w = fit_weights([avg_val[m] for m in members], y[va])
            pv = np.tensordot(w, np.stack([avg_val[m] for m in members]), 1)
            pt = np.tensordot(w, np.stack([avg_test[m] for m in members]), 1)
            summarise(name, "ensemble", [pv], [pt], {"weights": dict(zip(members, map(float, w)))})

    summary["info"] = {"identity": info, "seeds": args.seeds, "device": device, "minutes": (time.time() - T0) / 60,
                       "species": SPECIES, "test_size": {n: int(len(sp["test"])) for n, sp in split_sets.items()}}
    save()
    log("done")


if __name__ == "__main__":
    main()
