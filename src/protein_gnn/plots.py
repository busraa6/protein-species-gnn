"""README figures.  python -m protein_gnn.plots --out results"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA, PURPLE, GRAY = "#257de0", "#f47230", "#00b894", "#8e5cd9", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})
SPLIT_COLOR = {"random": BLUE, "homology": ORANGE}
SPLIT_LABEL = {"random": "random split", "homology": "homology-aware split"}
SHORT = {"P_falciparum": "P. falciparum", "K_pneumoniae": "K. pneumoniae", "M_tuberculosis": "M. tuberculosis",
         "H_pylori": "H. pylori"}
MAIN = ["composition + logistic", "composition + random forest", "dipeptide + logistic", "esm2-35M + logistic",
        "esm2-650M + logistic", "GCN full", "GAT full", "GIN full", "GIN full_geo", "GNN ensemble (GCN, GAT, GIN full)",
        "all-model ensemble"]
NICE = {"composition + logistic": "amino-acid composition, logistic", "composition + random forest":
        "amino-acid composition, random forest", "dipeptide + logistic": "dipeptide composition, logistic",
        "esm2-35M + logistic": "ESM-2 35M embedding, logistic", "esm2-650M + logistic": "ESM-2 650M embedding, logistic",
        "GCN full": "GCN (original features)", "GAT full": "GAT (original features)", "GIN full": "GIN (original features)",
        "GIN full_geo": "GIN (+ geometry features)", "GNN ensemble (GCN, GAT, GIN full)": "ensemble of the three GNNs",
        "all-model ensemble": "ensemble of all model types"}
VARIANT_LABEL = {"no_edges": "no edges\n(composition only)", "chain": "chain edges\nonly", "full": "8 Å contacts\n(original)",
                 "full_geo": "8 Å contacts\n+ geometry", "geometry": "geometry only,\nno amino acids"}


def models(m: dict, fig_dir: Path) -> None:
    splits = [s for s in ("random", "homology") if s in m]
    names = [n for n in MAIN if all(n in m[s] for s in splits)]
    names = sorted(names, key=lambda n: m[splits[0]][n]["test_accuracy_mean"])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1.2))
    h = 0.8 / len(splits)
    for k, s in enumerate(splits):
        ys = np.arange(len(names)) + ((len(splits) - 1) / 2 - k) * h
        acc = [m[s][n]["test_accuracy_mean"] * 100 for n in names]
        sd = [m[s][n]["test_accuracy_sd"] * 100 for n in names]
        ax.barh(ys, acc, height=h * 0.9, color=SPLIT_COLOR[s], label=SPLIT_LABEL[s], xerr=sd,
                error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 0})
        for yv, a in zip(ys, acc):
            ax.text(a + 0.6, yv, f"{a:.1f}", va="center", fontsize=7.5, color=INK2)
    ax.axvline(25, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(np.arange(len(names)), [NICE.get(n, n) for n in names])
    ax.set_xlim(20, 100)
    ax.set_xlabel("test accuracy (%), mean over seeds; bar = one standard deviation; dotted line = chance")
    ax.set_title("Species classification of 2,000 AlphaFold structures", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=len(splits), fontsize=9)
    fig.savefig(fig_dir / "models.png")
    plt.close(fig)


def ablation(m: dict, fig_dir: Path) -> None:
    splits = [s for s in ("random", "homology") if s in m]
    variants = [v for v in VARIANT_LABEL if any(f"GCN {v}" in m[s] for s in splits)]
    archs = ["GCN", "GAT", "GIN"]
    colors = {"GCN": BLUE, "GAT": ORANGE, "GIN": AQUA}
    fig, axes = plt.subplots(1, len(splits), figsize=(6.4 * len(splits), 4.2), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], splits):
        w = 0.8 / len(archs)
        for k, a in enumerate(archs):
            xs = np.arange(len(variants)) + (k - 1) * w
            acc = [m[s].get(f"{a} {v}", {}).get("test_accuracy_mean", np.nan) * 100 for v in variants]
            sd = [m[s].get(f"{a} {v}", {}).get("test_accuracy_sd", np.nan) * 100 for v in variants]
            ax.bar(xs, acc, width=w * 0.9, color=colors[a], label=a, yerr=sd,
                   error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 0})
        ref = m[s].get("composition + random forest", {}).get("test_accuracy_mean")
        if ref:
            ax.axhline(ref * 100, color=INK, lw=1, ls="--")
            ax.text(-0.5, ref * 100 + 1.2, "composition, random forest", ha="left", fontsize=8, color=INK)
        ax.axhline(25, color=INK2, lw=0.8, ls=":")
        ax.set_xticks(np.arange(len(variants)), [VARIANT_LABEL[v] for v in variants], fontsize=7.5)
        ax.set_title(SPLIT_LABEL[s].capitalize(), loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(20, 100)
    axes[0][0].set_ylabel("test accuracy (%)")
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    fig.suptitle("What the GNNs use: graph variants", x=0.01, y=1.04, ha="left", fontweight="bold", color=INK)
    fig.savefig(fig_dir / "gnn_variants.png")
    plt.close(fig)


def composition_gc(out: Path, fig_dir: Path) -> None:
    from .data import GENOME_GC, SPECIES

    df = pd.read_csv(out / "composition.csv")
    order = sorted(SPECIES, key=lambda s: GENOME_GC[s])
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    data = [df.loc[df["species"] == s, "garp_minus_fymink"] * 100 for s in order]
    bp = ax.boxplot(data, positions=range(len(order)), widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": INK2}, capprops={"color": INK2})
    for b in bp["boxes"]:
        b.set(facecolor="#cfe3fa", edgecolor=BLUE)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(order)), [f"{SHORT[s]}\ngenome GC {GENOME_GC[s]:.0f}%" for s in order], fontsize=8.5)
    ax.set_ylabel("GARP minus FYMINK residues (% of protein)")
    ax.set_title("Amino-acid usage follows genome GC content", loc="left")
    ax.grid(axis="x", visible=False)
    fig.savefig(fig_dir / "composition_gc.png")
    plt.close(fig)


def confusion(out: Path, m: dict, fig_dir: Path) -> None:
    from .data import SPECIES

    probs = np.load(out / "test_probs.npz")
    splits = json.loads((out / "splits.json").read_text())
    comp = pd.read_csv(out / "composition.csv").set_index("accession")["species"]
    panels = [(s, n) for s, n in (("random", "all-model ensemble"), ("homology", "all-model ensemble"))
              if f"{s}|{n}" in probs.files]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.0), squeeze=False)
    for ax, (s, n) in zip(axes[0], panels):
        y = np.array([SPECIES.index(comp[a]) for a in splits[s]["test"]])
        pred = probs[f"{s}|{n}"].argmax(1)
        cm = np.zeros((4, 4), int)
        for t, p in zip(y, pred):
            cm[t, p] += 1
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] / cm[i].sum() > 0.55 else INK)
        labels = [SHORT[x] for x in SPECIES]
        ax.set_xticks(range(4), labels, rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(4), labels, fontsize=8)
        ax.set_xlabel("predicted")
        if ax is axes[0][0]:
            ax.set_ylabel("true")
        ax.grid(False)
        ax.set_title(f"{SPLIT_LABEL[s]}, accuracy {m[s][n]['test_accuracy_mean'] * 100:.1f}%", loc="left", fontsize=10)
    fig.subplots_adjust(wspace=0.45)
    fig.suptitle("Ensemble of all model types: test confusion matrix", x=0.01, y=1.04, ha="left", fontweight="bold", color=INK)
    fig.savefig(fig_dir / "confusion.png")
    plt.close(fig)


def identity(out: Path, fig_dir: Path) -> None:
    files = {s: out / f"identity_{s}.npy" for s in ("random", "homology")}
    files = {s: f for s, f in files.items() if f.exists()}
    if not files:
        return
    cats = ["no detectable hit", "below 30%", "30% to 50%", "50% or more"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    w = 0.8 / len(files)
    for k, (s, f) in enumerate(files.items()):
        v = np.load(f)
        share = np.array([(v == 0).mean(), ((v > 0) & (v < 0.3)).mean(), ((v >= 0.3) & (v < 0.5)).mean(),
                          (v >= 0.5).mean()]) * 100
        xs = np.arange(len(cats)) + (k - (len(files) - 1) / 2) * w
        ax.bar(xs, share, width=w * 0.9, color=SPLIT_COLOR[s], label=SPLIT_LABEL[s])
        for x, y in zip(xs, share):
            ax.text(x, y + 1.5, f"{y:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(cats)), cats)
    ax.set_ylim(0, 100)
    ax.set_xlabel("highest sequence identity of a test protein to any training protein (MMseqs2)")
    ax.set_ylabel("% of test proteins")
    ax.set_title("How close test proteins are to the training set", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.5)
    fig.savefig(fig_dir / "identity.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default=None, help="default: <out>/figures")
    args = ap.parse_args()
    out = Path(args.out)
    fig_dir = Path(args.figures) if args.figures else out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads((out / "metrics.json").read_text())
    models(m, fig_dir)
    ablation(m, fig_dir)
    if (out / "composition.csv").exists():
        composition_gc(out, fig_dir)
        confusion(out, m, fig_dir)
    identity(out, fig_dir)
    print(sorted(p.name for p in fig_dir.iterdir()))


if __name__ == "__main__":
    main()
