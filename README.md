# CycPeptMMP

Code and data for **"Pairwise learning of cyclic peptide membrane permeability on a
matched-molecular-pair graph."**

The question the repository answers is *which formulation to train*, not which backbone wins.
Given two closely related cyclic peptides, is it better to predict each one's permeability
directly (**single mode**) or to predict the difference between them (**pair mode**)? Pair mode
cancels the calibration offset that a laboratory applies to both peptides, but it only helps
where close analogues exist. Every experiment here compares the two modes under identical
conditions, across five graph neural network backbones and ten data splits, so the comparison
isolates the formulation rather than the architecture or the amount of training data.

- **Single mode** — backbone → per-peptide feature → `ScalarHead` → predicted `PAMPA_norm`.
- **Pair mode** — backbone runs on both peptides → pair head → scored antisymmetrically as
  `0.5 * (head(f_A, f_B) - head(f_B, f_A))`, read as Δy.

---

## What is in the repository

**Dataset** (`data/`), curated from CycPeptMPDB (Li et al., *J. Chem. Inf. Model.* 2023):

| | |
|---|---|
| `CycPeptMPDB-4D_7sources.csv` | 5,674 peptides, seven publication sources, ten stratified splits |
| `CycPeptMPDB_Peptide_All.csv` | upstream CycPeptMPDB dump, the input to curation |
| `*_pair_graph.pkl` | the seven per-source MMP graphs |
| `wang_pair_graph_dist7.pkl` | Wang rebuilt at the wider `d <= 7` cutoff (SI Table S7) |
| `pna_degree_histogram.json` | in-degree histogram the PNA backbone needs |

Source sizes: Townsend 3,086 · Kelly 1,518 · Furukawa 670 · Faris 234 · Wang 62 ·
Naylor 54 · Taechalertpaisarn 50. Each split is 80/10/10 stratified by source and by
permeability quartile within that source, giving 4,539 / 567 / 568 peptides.

Two peptides form a valid matched pair when they come from the same source, have the same
sequence length, differ at no more than three ring positions, and — for lariat-shaped
peptides — share the same ring closure. The resulting graph holds 5,674 nodes and 344,139
edges across ten disjoint subgraphs.

**Models.** Five 2D graph backbones, each at its reference default, with feature width
`d = 128` and an `8d = 1024` readout MLP fixed across all of them:

| Backbone | Layers | Backbone dropout | Pooling |
|---|---|---|---|
| Chemprop (D-MPNN) | 3 | 0 | sum / 100 |
| GIN-VN | 4 | 0.2 | mean |
| AttentiveFP | 2 | 0.2 | sum + GRU |
| GraphGPS | 4 | 0.2 | mean |
| PNA | 4 | 0.2 | mean |

**Censored loss.** Measurements are clamped to `[-8, -4]` log P_app and mapped to a
zero-centred `[-1, 1]` scale. Both modes use a *leaky* censored MSE: on a clamped target, a
prediction beyond the bound has its residual scaled by `alpha = 0.1` instead of being
discarded, which keeps 5.9% of the data in the regression.

---

## Environment

The environment runs with Python 3.11, PyTorch (CUDA 12.8 runtime), Chemprop, and PyTorch Geometric.

Create the conda environment via:

```bash
# 1. Env with Python 3.11
conda create -n mmp-unified python=3.11 -y
conda activate mmp-unified

# 2. PyTorch with CUDA 12.8 runtime
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3. Graph libraries and chemistry
pip install torch_geometric ogb chemprop rdkit

# 4. Scientific stack and tests
pip install pandas scikit-learn scipy pyyaml tqdm matplotlib pytest
```

Or install from `environment.yaml`:

```bash
conda env create -f environment.yaml
conda activate mmp-unified
```

A CUDA GPU is assumed for training; analysis and plotting run on CPU.

```bash
pytest tests/ -v        # 222 tests, no GPU or trained model required
```

---

## Reproducing a run

Each sweep config trains one mode with one backbone across ten splits, then runs inference
and metrics. This is the unit of the paper's comparison:

```bash
# pair mode, Chemprop, all ten splits
python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml

# the matching single-mode run
python scripts/run_sweep.py --config config/sweeps/single_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml

# a subset of splits, training only
python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml \
    --splits 0 1 2 --skip-infer --skip-perf
```

`config/` holds exactly the 15 configs behind the paper: five backbones × two modes, plus the
five pair runs at Wang's wider cutoff. Single mode is not retrained there — its existing
predictions are rescored against the wider pair pool.

The four stages, if you would rather drive them by hand:

```text
config/sweeps/*.yaml
  -> scripts/main_train_{single,pair}.py --config <cfg>      -> best_epoch_ckpt.pth
  -> scripts/main_infer_{single,pair}.py --baseline-dir <d>  -> per_{peptide,pair}_predictions
  -> scripts/main_perf.py --mode {single,pair} --baseline-dir <d>  -> perf_metrics.csv
```

Everything lands in `experiments/<run_name>/split<k>/run_<v>/`, which is gitignored — the
checkpoints are not published, so the tables and figures have to be rebuilt from your own runs.

---

## Rebuilding the dataset

The committed graphs are reproducible, and deterministically so — rebuilding
`taechalertpaisarn_pair_graph.pkl` from the committed CSV gives a byte-identical file:

```bash
# seven MMP graphs from the curated table
python scripts/preprocessing/build_pair_graphs.py --out-dir data

# and, further back, the curated table from the upstream CycPeptMPDB dump
python scripts/preprocessing/generate_7sources_csv.py
```

Both read their inputs from `data/`. `generate_7sources_csv.py` takes no arguments — edit the
constants under `if __name__ == "__main__":` to change its behaviour, which is the convention
throughout this repository.

---

## Tables and figures

Once the runs in `experiments/` exist, these write straight into `manuscript/`:

| Script | Output |
|---|---|
| `scripts/analysis/build_single_vs_pair_tables.py` | Table 2 and five SI tables |
| `scripts/analysis/build_wang_dist7_table.py` | SI Table S7 |
| `scripts/figures/plot_fig1.py` | Fig 1, modification taxonomy and permeability shifts |
| `scripts/figures/plot_fig3_gain_by_source.py` | Fig 3, pair-minus-single gain per source |
| `scripts/figures/plot_fig4.py` | Fig 4, modification distance and type |
| `scripts/figures/plot_fig5_censored_accuracy.py` | Fig 5, accuracy near the assay bounds |
| `scripts/figures/plot_sfig1_error_vs_uncertainty.py` | SI Fig S1, uncertainty score |

They fail with a missing-`perf_metrics.csv` error if the corresponding run has not been
trained.

---

## Layout

```text
src/loss/          censored MSE, hard and leaky, for both modes
src/loaders/       featurizers, pair-edge and single-peptide datasets, samplers
src/networks/      the five backbones and the pair heads
src/metrics/       ranking, directional accuracy, subgroup stratification
src/data_paths.py  dataset paths and source constants
scripts/           training, inference, metrics, preprocessing, analysis, figures
config/            train.yaml plus the 15 paper sweeps
manuscript/        LaTeX source, figures, generated tables
tests/             222 tests
```

---

## Data availability

The curated dataset and the MMP graphs are in `data/`. The permeability measurements come
from CycPeptMPDB; the curation steps that select seven sources from it are in
`scripts/preprocessing/`. Measurement variability across the sources pooled in CycPeptMPDB is
characterised in our earlier benchmark (*J. Cheminform.* 2025, 17, 129).
