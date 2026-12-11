# Protein species classification from AlphaFold structures

Can a graph neural network tell which organism a protein comes from by looking at its predicted 3D structure?
This project classifies 2,000 AlphaFold structures from four pathogens (500 each) with GCN, GAT and GIN models,
and tests what the models actually use by comparing them with sequence-only baselines and with graphs that
remove either the 3D contacts or the amino-acid identities.

- Original project: fall 2025, YZV 413E Graph Theory and Algorithms, Istanbul Technical University,
  by Büşra Şahin and Gonca Kaplan.
- Rebuilt: December 2026. The rebuild adds sequence baselines and controls, a homology-aware split, and makes
  every number reproducible from this repository.

## Result in one paragraph

On a held-out test set of 300 proteins, single GNNs reach 84 to 86% accuracy (chance is 25%). A random forest on
the amino-acid composition of each protein (20 frequencies plus length and pLDDT summaries) reaches the same 85%,
and a logistic regression on dipeptide frequencies reaches 88%. Embeddings from the ESM-2 protein language model
(650M parameters, sequence only) reach 95%, which is the best result. Replacing the 3D contact graph with plain
sequence-neighbour edges costs the GNNs at most two points, and a GNN that sees only the geometry, with no
amino-acid identities, reaches 43%. The species signal in this dataset is therefore mostly in which amino acids a
protein uses, which follows the GC content of each genome, and not in its 3D fold.

![Test accuracy of all models](docs/figures/models.png)

## Data

| Species | Strain | Genome GC | Proteins | Median length | Mean pLDDT |
|---|---|---|---|---|---|
| *Plasmodium falciparum* | 3D7 | about 19% | 500 | 286 | 81.5 |
| *Helicobacter pylori* | 26695 | about 39% | 500 | 286 | 88.4 |
| *Klebsiella pneumoniae* | HS11286 | about 58% | 500 | 281 | 90.9 |
| *Mycobacterium tuberculosis* | H37Rv | about 66% | 500 | 269 | 89.2 |

- Structures are AlphaFold DB models, version 6 (`AF-<UniProt accession>-F1-model_v6.pdb`).
- [data/accessions.csv](data/accessions.csv) lists the 2,000 UniProt accessions and their species. The structure
  files are not stored in this repository; `protein_gnn.data` downloads them from the AlphaFold DB.
- Protein length ranges from 21 to 2,605 residues. 99.5% of the models have a mean pLDDT above 70.
- Genome GC values are approximate published values. They are used only to order the species in the analysis.

AlphaFold DB data is provided by DeepMind and EMBL-EBI under the
[CC-BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/). Reference: Varadi et al., *AlphaFold Protein
Structure Database in 2024*, Nucleic Acids Research 52 (2024).

## Method

### Graphs

- Each protein becomes a graph of its C-alpha atoms. As in the original project, only residues with pLDDT of 70
  or higher become nodes, so low-confidence regions (mostly disordered loops) are left out.
- Edges join residues whose C-alpha atoms are closer than 8 Å.
- Node features are a one-hot amino-acid vector (20) and pLDDT / 100.

Five graph variants test what the GNNs rely on. All variants use the same nodes and the same splits.

| Variant | Edges | Node features | Question it answers |
|---|---|---|---|
| `full` | 8 Å contacts | amino acid, pLDDT | the original setup |
| `no_edges` | none | amino acid, pLDDT | how far does composition alone get a GNN? |
| `chain` | sequence neighbours only | amino acid, pLDDT | do 3D contacts add anything over the chain? |
| `geometry` | 8 Å contacts | 8 geometric features, no amino acid | is there species signal in the shape alone? |
| `full_geo` | 8 Å contacts | amino acid, pLDDT and the 8 geometric features | do geometric features help the full model? |

The 8 geometric features do not depend on how the model is rotated or placed in space:
pLDDT, number of neighbours within 8 Å and within 12 Å, distance to the centroid divided by the radius of
gyration, cosine of the C-alpha virtual bond angle, sine and cosine of the virtual dihedral angle, and relative
position in the chain.

### Models

- **GNNs:** GCN, GAT (4 heads) and GIN, each with 3 message-passing layers of width 64, LayerNorm, residual
  connections, dropout 0.2 and mean plus max pooling. Adam (learning rate 1e-3, weight decay 1e-4), batch size
  32, up to 200 epochs with early stopping on validation loss (patience 25). Every configuration is trained with
  5 seeds.
- **Sequence baselines:**
  - amino-acid composition: frequencies of the 20 amino acids over the graph nodes, plus log length, log number
    of nodes, mean pLDDT and the share of residues kept;
  - dipeptide composition: 400 frequencies over the full sequence.
  Each feature set is used with logistic regression (regularisation chosen on validation log loss) and with a
  random forest (500 trees, 5 seeds).
- **ESM-2:** mean residue embeddings from `facebook/esm2_t12_35M_UR50D` and `facebook/esm2_t33_650M_UR50D`
  (first 1,022 residues; this truncates 23 proteins), followed by logistic regression.
- **Ensembles:** non-negative weights that sum to one, fitted on the validation log loss. All members are trained
  on the training set only. Two ensembles are reported: the three GNNs, and all model types (composition random
  forest, ESM-2 650M, the three GNNs and GIN with geometry features).

### Splits

- **Random split:** stratified, 1,400 train / 300 validation / 300 test.
- **Homology-aware split:** proteins are clustered with MMseqs2 at 30% sequence identity and 80% coverage, and
  whole clusters are assigned to one side (stratified group split, 1,468 / 265 / 267).
- For every test protein, MMseqs2 searches the training set and records the highest sequence identity.

The model numbers are the mean and standard deviation of test accuracy over the 5 seeds. With 300 test proteins,
the sampling error of one accuracy value is about 2 percentage points, so differences of 1 to 2 points between
models are not meaningful.

## Results

### All models

Test accuracy (%), mean ± standard deviation over 5 seeds. Models without a standard deviation are deterministic.

| Model | Random split | Homology-aware split |
|---|---|---|
| amino-acid composition, logistic regression | 84.3 | 86.1 |
| amino-acid composition, random forest | 85.2 ± 0.9 | 86.3 ± 1.0 |
| dipeptide composition, logistic regression | 88.3 | 90.6 |
| dipeptide composition, random forest | 88.9 ± 0.5 | 90.0 ± 0.7 |
| ESM-2 35M embedding, logistic regression | 93.0 | 93.3 |
| **ESM-2 650M embedding, logistic regression** | **95.3** | **95.9** |
| GCN, original features | 84.9 ± 1.3 | 85.8 ± 0.9 |
| GAT, original features | 86.1 ± 0.8 | 85.5 ± 0.6 |
| GIN, original features | 84.1 ± 0.4 | 83.5 ± 1.7 |
| GIN, with geometry features | 83.3 ± 1.1 | 85.3 ± 1.6 |
| ensemble of the three GNNs | 86.3 | 87.6 |
| ensemble of all model types | 95.3 | 95.9 |

Points to note:

- **The GNNs do not beat a composition model.** Every single GNN is within noise of the composition random
  forest, and all of them are below the dipeptide model.
- **ESM-2 is clearly best**, and the larger model is better (93 to 95%). It also uses only the sequence.
- **The all-model ensemble is ESM-2.** The fitted weights give ESM-2 650M 98% of the weight on the random split
  and 100% on the homology split, so the ensemble adds nothing over ESM-2 alone.
- **The GNN ensemble is mostly averaging over seeds.** It gives GCN 92 to 100% of the weight. Its gain over a
  single GCN comes from averaging the predictions of the 5 seeds, which already gives 86.3% (random) and 88.0%
  (homology) for GCN alone.

### What the GNNs use

![GNN accuracy for each graph variant](docs/figures/gnn_variants.png)

| Variant | GCN | GAT | GIN |
|---|---|---|---|
| no edges | 80.5 / 82.5 | 80.5 / 81.5 | 77.9 / 82.5 |
| sequence-neighbour edges | 84.1 / 85.5 | 83.8 / 84.8 | 81.8 / 84.4 |
| 8 Å contacts (original) | 84.9 / 85.8 | 86.1 / 85.5 | 84.1 / 83.5 |
| 8 Å contacts + geometry features | 84.5 / 86.1 | 84.3 / 85.8 | 83.3 / 85.3 |
| geometry only, no amino acids | 43.7 / 44.3 | 43.4 / 43.1 | 44.2 / 42.8 |

Values are random split / homology-aware split test accuracy (%), mean over 5 seeds.

- Without edges, a GNN is a pooled bag of residues and stays a few points below the composition random forest.
  Adding edges brings it up to the composition level, but sequence-neighbour edges already do almost all of that.
  The 3D contacts add 0.3 to 2.3 points over the chain on the random split and nothing on the homology-aware
  split, so their contribution is small and close to the noise level.
- Geometry features on top of the original features change nothing measurable.
- **Geometry alone does carry some signal**: 43% against 25% chance. Part of it is probably confidence rather
  than shape: pLDDT is one of the 8 features, and *P. falciparum* models have clearly lower pLDDT (81.5 against
  88 to 91), which is also the class the geometry-only models recognise best (61 to 70% recall).

### Homology

![Sequence identity of test proteins to the training set](docs/figures/identity.png)

| | Random split | Homology-aware split |
|---|---|---|
| test proteins with any MMseqs2 hit in training | 27% | 21% |
| test proteins with a hit at 30% identity or more | 21% | 12% |
| test proteins with a hit at 50% identity or more | 7% | 3% |

- MMseqs2 finds 1,845 clusters among the 2,000 proteins; 1,757 of them are single proteins. Only 27 clusters
  contain proteins from more than one species.
- Even on the random split, 73% of test proteins have no detectable relative in the training set, so the models
  cannot be memorising protein families.
- Accordingly, no model loses more than about one point on the homology-aware split, and several gain. The
  differences between the two columns of the results table are within the 2-point sampling error.

### Biology: amino-acid usage follows genome GC content

![GARP minus FYMINK residues per species](docs/figures/composition_gc.png)

Codons for Phe, Tyr, Met, Ile, Asn and Lys (FYMINK) are AT-rich, and codons for Gly, Ala, Arg and Pro (GARP) are
GC-rich. A genome with strong AT or GC pressure therefore shifts the amino-acid usage of all its proteins.

| Species | Genome GC | FYMINK share | GARP share | GARP minus FYMINK |
|---|---|---|---|---|
| *P. falciparum* | about 19% | 43.5% | 12.3% | -31.2 |
| *H. pylori* | about 39% | 34.0% | 18.7% | -15.3 |
| *K. pneumoniae* | about 58% | 22.7% | 28.0% | +5.3 |
| *M. tuberculosis* | about 66% | 15.7% | 36.2% | +20.6 |

The four species follow exactly the order of their genome GC content. The amino acids that carry the most
information about the species (mutual information between frequency and species) are Ala, Lys, Asn, Ile, Gly
and Arg, which are all FYMINK or GARP residues. This is the signal that the composition models, and most likely
the GNNs, use.

### Errors

![Confusion matrices of the all-model ensemble](docs/figures/confusion.png)

The remaining errors are mostly *K. pneumoniae* proteins predicted as another bacterium and the reverse.
*P. falciparum*, the only eukaryote and the most extreme genome, is almost never confused.

## Changes from the original project

| Original (fall 2025) | Rebuild (December 2026) |
|---|---|
| GCN, GAT and GIN with different depths and training lengths; models picked by last-epoch validation accuracy | Same depth, width, optimiser and early stopping for all three; 5 seeds each |
| GIN class and the evaluation and ensemble functions missing from every notebook | Full code in `src/protein_gnn` |
| Random forest on mean node features as the only baseline | Composition, dipeptide and ESM-2 baselines |
| Edge-removal ablation compared on different splits | All graph variants on the same splits, plus sequence-neighbour edges and a geometry-only variant |
| Random split only | Random and homology-aware splits, with measured identity to the training set |
| Conclusion: "spatial arrangement encodes critical evolutionary signals" | The signal is mostly amino-acid composition; 3D contacts add at most about two points over sequence-neighbour edges |
| Lysine density maps from raw coordinates, mutual information on residue counts | Raw AlphaFold coordinates are not in a common frame, and counts depend on length, so these analyses were dropped. Replaced by per-protein frequencies and the GC analysis above. |
| Report: proteins filtered to 15 < length < 1000 | The data contains 27 proteins longer than 1,000 residues; this filter was not applied. The rebuild keeps all 2,000 proteins. |

## Limitations

- The 500 proteins per species are contiguous blocks of sorted UniProt accessions, not random samples of each
  proteome. The accuracy may differ on a random sample.
- Four species with very different genome GC content make the task easier than "species from structure" suggests
  in general. Closely related species with similar GC content would be a harder and more interesting test.
- The geometry-only variant still includes pLDDT, so it does not fully separate shape from model confidence.
- Hyperparameters were not tuned per architecture; all GNNs share one reasonable setting.
- Each split scheme has one test set. Seeds cover training randomness but not the choice of test proteins.

## Reproduce

The full run takes about 95 minutes on a Kaggle T4 GPU. [kaggle/protein_gnn.ipynb](kaggle/protein_gnn.ipynb)
is a self-contained notebook generated from the source by `python kaggle/build_notebook.py`; it installs PyTorch
Geometric and MMseqs2, downloads the structures and runs every step below.

To run it elsewhere (MMseqs2 must be on the `PATH`; a GPU is strongly recommended):

```bash
pip install -r requirements.txt
pip install -e .
python -m protein_gnn.data --out data/work          # downloads 2,000 structures from the AlphaFold DB
python -m protein_gnn.analysis --work data/work --out results
python -m protein_gnn.run --work data/work --out results
python -m protein_gnn.plots --out results --figures docs/figures
```

### Repository layout

```text
data/accessions.csv        UniProt accessions and species of the 2,000 proteins
src/protein_gnn/
  data.py                  download AlphaFold models and parse C-alpha atoms
  features.py              graph variants, geometric features, composition and dipeptide tables
  splits.py                random and homology-aware splits (MMseqs2)
  esm.py                   ESM-2 mean embeddings
  gnn.py                   GCN, GAT, GIN and the training loop
  run.py                   all experiments and ensembles
  analysis.py              amino-acid usage, GC content, mutual information
  plots.py                 figures
kaggle/                    notebook used for the published run, and its generator
results/                   metrics.json, runs.csv (every trained model), splits, test probabilities, run log
docs/figures/              figures in this README
```

## Authors

[Büşra Şahin](https://github.com/busraa6) and [Gonca Kaplan](https://github.com/itu-itis23-kaplang22). The original project was a team assignment for YZV 413E at Istanbul Technical
University; the rebuild was done by Büşra Şahin.

## License

Code: MIT, see [LICENSE](LICENSE). AlphaFold DB structures and derived data in `results/`: CC-BY 4.0,
DeepMind and EMBL-EBI.
