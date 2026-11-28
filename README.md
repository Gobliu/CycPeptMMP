# CycPeptMMP

Code and data for [*Pairwise learning of cyclic peptide membrane permeability on a matched-molecular-pair graph*](manuscript/main.tex).

## Setup

Run from the repository root.

```bash
conda env create -f environment.yaml
conda activate mmp-unified
```

Run the full test suite on a machine with a CUDA GPU.

```bash
python -m pytest tests -q
```

## Reproduce an experiment

Run Chemprop in single and pair mode on split 0.

```bash
bash scripts/sweeps/run_chemprop.sh --splits 0
```

Omit `--splits 0` to run all ten splits. Other backbones and individual modes have [launch scripts](scripts/sweeps/) and [sweep configs](config/sweeps/).

Each sweep writes checkpoints and predictions to `experiments/<run_name>/split<k>/run_<v>/` and metrics to `experiments/<run_name>/perf_metrics.csv`.

## Data and manuscript files

- The [curated CycPeptMPDB table](data/CycPeptMPDB-4D_7sources.csv) contains the permeability measurements and split assignments. The [data directory](data/) also contains the upstream CSV and prebuilt pair graphs. [Preprocessing scripts](scripts/preprocessing/)
- The manuscript includes the [tables](manuscript/tables/) and [figures](manuscript/figures/). To regenerate them, see the [table scripts](scripts/analysis/) and [plotting scripts](scripts/figures/).
