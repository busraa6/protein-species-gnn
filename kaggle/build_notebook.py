"""Build the self-contained Kaggle notebook from src/protein_gnn.

    python kaggle/build_notebook.py

Kaggle settings: GPU T4, internet on (the notebook downloads the AlphaFold structures, MMseqs2,
PyTorch Geometric and the ESM-2 weights). Output: protein_results.zip.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "protein_gnn"
WORK = "/kaggle/working"
MODULES = ["__init__.py", "data.py", "splits.py", "features.py", "esm.py", "gnn.py", "run.py", "analysis.py", "plots.py"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def writefile(rel: str, path: Path) -> dict:
    return code(f"%%writefile {WORK}/{rel}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# Species-level protein classification from AlphaFold structures

Downloads the 2,000 AlphaFold models listed in `data/accessions.csv`, then runs every experiment of the
repository: amino-acid composition and dipeptide baselines, ESM-2 embeddings, GCN/GAT/GIN on five graph
variants with 5 seeds, and validation-weighted ensembles, on a random and a homology-aware (MMseqs2) split.

Settings: **GPU T4**, **Internet on**. Output: `protein_results.zip`.
"""),
    code(f"""
!pip -q install torch_geometric
!cd {WORK} && wget -q https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz && tar xzf mmseqs-linux-avx2.tar.gz && rm mmseqs-linux-avx2.tar.gz
!{WORK}/mmseqs/bin/mmseqs version
import os
os.makedirs("{WORK}/src/protein_gnn", exist_ok=True)
os.makedirs("{WORK}/data", exist_ok=True)
"""),
    *[writefile(f"src/protein_gnn/{m}", SRC / m) for m in MODULES],
    writefile("data/accessions.csv", ROOT / "data" / "accessions.csv"),
    md("## 1. Download and parse the structures"),
    code(f"""
import os, subprocess
os.environ["PYTHONPATH"] = "{WORK}/src"
!cd {WORK} && python -m protein_gnn.data --out {WORK}/work
import json
summary = json.load(open("{WORK}/work/data_summary.json"))
assert summary["proteins"] == 2000, f"only {{summary['proteins']}} of 2000 structures downloaded"
!cd {WORK} && python -m protein_gnn.analysis --work {WORK}/work --out {WORK}/results
"""),
    md("## 2. All experiments"),
    code(f"""
p = subprocess.run(f"cd {WORK} && python -m protein_gnn.run --work {WORK}/work --out {WORK}/results 2>&1 | tee {WORK}/results/run_log.txt",
                   shell=True, executable="/bin/bash")
import json
m = json.load(open("{WORK}/results/metrics.json"))
assert "info" in m, "run did not finish, see run_log.txt"
"""),
    md("## 3. Figures and the result zip"),
    code(f"""
!cd {WORK} && python -m protein_gnn.plots --out {WORK}/results
import zipfile, pathlib, shutil
shutil.copy("{WORK}/work/data_summary.json", "{WORK}/results/data_summary.json")
with zipfile.ZipFile("{WORK}/protein_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in pathlib.Path("{WORK}/results").rglob("*"):
        if f.is_file():
            z.write(f, f.relative_to("{WORK}/results"))
for d in ("work", "mmseqs", "src", "data"):
    shutil.rmtree(f"{WORK}/{{d}}", ignore_errors=True)
!ls -lh {WORK}
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "kaggle" / "protein_gnn.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote kaggle/protein_gnn.ipynb")
