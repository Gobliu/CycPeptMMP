"""Predict permeability for arbitrary SMILES with the 10-split Single ensembles.

``main_infer_single.py`` scores the peptides that are already in the training
CSV. This one takes a table of new SMILES and runs every split's checkpoint over
it, so each molecule gets 10 predictions per backbone — one per independently
trained model.

The 10 splits are a genuine ensemble: each was trained on a different 80% of the
peptide pool with the same seed and hyperparameters, so they differ only in
which peptides they saw. Their mean is the ensemble prediction; their spread is
model disagreement.

All four 2D backbones are supported. ``chemprop2d`` gets the chemprop
``BatchMolGraph`` featurization; ``attentivefp``, ``gin_vn`` and ``graphgps``
get OGB ``smiles2graph`` PyG batches, with ``graphgps`` additionally carrying
the RWSE positional encoding its config asks for. Which featurizer to use is
read off each run's saved ``config.yaml``, so a baseline dir is never mismatched
with the wrong graph builder.

Read the spread as disagreement, NOT as a calibrated error bar. The splits share
a training pool, a featurization and an architecture, so they cannot express
uncertainty about anything all ten get wrong together — a molecule unlike
anything in the pool can draw a confident consensus that is confidently wrong.
It is still the useful triage signal: high spread means the models are relying
on different evidence, and those are the ones to measure first. Disagreement
*between* backbones is the stronger signal, since those ensembles share only the
training pool.

Output scale. The model's native target is ``PAMPA_norm``, the assay value
squashed onto [-1, +1] by ``clip(0.5 * PAMPA + 3, -1, 1)``. The inverse,
``PAMPA = 2 * PAMPA_norm - 6``, maps predictions back onto log10 Papp, the unit
a chemist reads.

Each split's prediction is clipped to [-1, +1] BEFORE the mean and SD are
taken. The head is an unbounded linear layer, so it happily emits -1.44 — but
the training target was censored at the detection limits, so nothing in the
loss ever taught it what lies beyond them. An unclipped value there asserts a
magnitude the model has no evidence for, and it drags the ensemble mean with
it. Clipping first says only what is supported: "at or below the floor".

Order matters, and only for this reason. The map back to log10 Papp is affine,
so mean-then-convert and convert-then-mean agree exactly; clip-then-mean and
mean-then-clip do not, because clipping is nonlinear. ``n_splits_clipped``
records how many of the ten hit a bound, so a mean sitting exactly at -1 can be
read as unanimous censoring rather than a coincidence.

Two files come out: a wide per-molecule summary carrying every backbone's mean
and SD, and a long per-split table holding the 40 raw head outputs behind them.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.config_validation import validate_config            # noqa: E402
from src.loaders.loader_factory import MODALITY_BY_BACKBONE  # noqa: E402
from src.single_model import SingleModel                     # noqa: E402

# PAMPA_norm = clip(0.5 * PAMPA + 3, -1, 1)  =>  PAMPA = 2 * PAMPA_norm - 6
_PAMPA_FROM_NORM_SLOPE = 2.0
_PAMPA_FROM_NORM_OFFSET = -6.0
_CLAMP = 1.0
_CKPT_NAMES = ("best_epoch_ckpt.pth", "best_ckpt.pth")


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------
def predict_smiles_single(
    *,
    input_table: pathlib.Path,
    smiles_column: str,
    baseline_dir_by_backbone: dict[str, pathlib.Path],
    run_version: int,
    n_splits: int,
    out_csv: pathlib.Path,
    per_split_csv: pathlib.Path,
    summary_csv: pathlib.Path,
    label_columns: list[str],
) -> pd.DataFrame:
    """Score every molecule with every backbone's 10-split ensemble."""
    df = _read_molecule_table(input_table)
    if smiles_column not in df.columns:
        raise KeyError(
            f"{input_table} has no {smiles_column!r} column; found {list(df.columns)}"
        )
    smiles = df[smiles_column].tolist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{len(smiles)} molecules from {input_table.name}, device={device}")

    out = df.copy()
    per_split_rows: list[pd.DataFrame] = []
    for backbone, baseline_dir in baseline_dir_by_backbone.items():
        print(f"\n{backbone}  <-  {baseline_dir.name}")
        raw = _predict_all_splits(baseline_dir, run_version, n_splits, smiles, device)
        _add_ensemble_columns(out, backbone, raw, n_splits)
        per_split_rows.append(_long_form(df, smiles_column, backbone, raw))

    backbones = list(baseline_dir_by_backbone)
    out.to_csv(out_csv, index=False)
    pd.concat(per_split_rows, ignore_index=True).to_csv(per_split_csv, index=False)
    summary = _readable_summary(out, backbones, label_columns)
    summary.to_csv(summary_csv, index=False)
    _report(out, summary, backbones, n_splits, out_csv, per_split_csv, summary_csv)
    return out


def _predict_all_splits(
    baseline_dir: pathlib.Path,
    run_version: int,
    n_splits: int,
    smiles: list[str],
    device: torch.device,
) -> np.ndarray:
    """Raw head outputs of one backbone's ensemble, shape ``(n_mols, n_splits)``."""
    columns = []
    for k in range(n_splits):
        run_dir = baseline_dir / f"split{k}" / f"run_{run_version}"
        preds = _predict_one_split(run_dir, smiles, device)
        print(f"  split{k}: mean {preds.mean():+.4f}")
        columns.append(preds)
    return np.column_stack(columns)


def _add_ensemble_columns(
    out: pd.DataFrame, backbone: str, raw: np.ndarray, n_splits: int,
) -> None:
    """Attach one backbone's clipped mean/SD on both scales, in place."""
    clipped = np.clip(raw, -_CLAMP, _CLAMP)
    norm_mean = clipped.mean(axis=1)
    # Population SD (ddof=0): these 10 models ARE the ensemble, not a sample
    # drawn from a larger population of models.
    norm_std = clipped.std(axis=1, ddof=0)
    n_clipped = (np.abs(raw) >= _CLAMP).sum(axis=1)

    out[f"{backbone}_pampa_norm_mean"] = norm_mean
    out[f"{backbone}_pampa_norm_std"] = norm_std
    out[f"{backbone}_pampa_mean"] = _PAMPA_FROM_NORM_SLOPE * norm_mean + _PAMPA_FROM_NORM_OFFSET
    out[f"{backbone}_pampa_std"] = _PAMPA_FROM_NORM_SLOPE * norm_std
    out[f"{backbone}_n_splits_clipped"] = n_clipped
    out[f"{backbone}_at_assay_limit"] = n_clipped == n_splits


def _readable_summary(
    out: pd.DataFrame, backbones: list[str], label_columns: list[str],
) -> pd.DataFrame:
    """One ``mean±SD`` cell per backbone, ranked most to least permeable.

    The companion to ``out_csv``: same numbers, but log10 Papp only and one
    column per backbone instead of six, so it reads as a table rather than a
    spreadsheet. ``spread`` is the gap between the highest and lowest backbone
    mean — disagreement across architectures, which is the louder warning of
    the two, since those four ensembles share only the training pool.
    """
    missing = [col for col in label_columns if col not in out.columns]
    if missing:
        raise KeyError(f"label_columns not in the input table: {missing}")

    table = out[label_columns].copy()
    for backbone in backbones:
        table[backbone] = [
            f"{mean:.2f}±{std:.2f}" for mean, std
            in zip(out[f"{backbone}_pampa_mean"], out[f"{backbone}_pampa_std"])
        ]
    means = out[[f"{b}_pampa_mean" for b in backbones]].to_numpy()
    table["all_backbone_mean"] = means.mean(axis=1).round(2)
    table["backbone_spread"] = (means.max(axis=1) - means.min(axis=1)).round(2)
    return table.sort_values("all_backbone_mean", ascending=False)


# ---------------------------------------------------------------------------
# Per-split inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def _predict_one_split(
    run_dir: pathlib.Path, smiles: list[str], device: torch.device
) -> np.ndarray:
    """Rebuild one split's model from its saved config + checkpoint, then score."""
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"missing {config_path}")
    ckpt_path = _resolve_checkpoint(run_dir)

    cfg = yaml.safe_load(config_path.read_text())
    validate_config(cfg)
    if cfg["mode"] != "single":
        raise ValueError(f"{run_dir}: expected mode 'single', got {cfg['mode']!r}")

    model = SingleModel(cfg["backbone"], cfg["head"]).to(device)
    model.load_state_dict(_model_weights(ckpt_path, device))
    model.eval()

    batch = _featurize(cfg, smiles, device)
    return model(batch).cpu().numpy()


def _featurize(cfg: dict, smiles: list[str], device: torch.device):
    """Build the batch the run's backbone expects, on ``device``."""
    kind = cfg["backbone"]["kind"]
    modality = MODALITY_BY_BACKBONE[kind]

    if modality == "chemprop":
        from src.loaders.chemprop_loader import featurize_smiles_to_bmg
        batch = featurize_smiles_to_bmg(smiles)
        batch.to(device)
        return batch

    if modality == "pyg":
        from torch_geometric.data import Batch
        from src.loaders.pyg_loader import smiles_to_pyg_data
        graphs = [smiles_to_pyg_data(smi) for smi in smiles]
        if kind == "graphgps":
            from torch_geometric.transforms import AddRandomWalkPE
            add_rwse = AddRandomWalkPE(
                walk_length=int(cfg["backbone"]["graphgps"]["rwse_walk_length"])
            )
            graphs = [add_rwse(g) for g in graphs]
        return Batch.from_data_list(graphs).to(device)

    raise ValueError(f"no featurizer registered for modality {modality!r}")


def _resolve_checkpoint(run_dir: pathlib.Path) -> pathlib.Path:
    """The run's best checkpoint, under either of the two historical names."""
    for name in _CKPT_NAMES:
        path = run_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"{run_dir}: none of {_CKPT_NAMES} present")


def _model_weights(ckpt_path: pathlib.Path, device: torch.device) -> dict:
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    for key in ("model_state_dict", "model"):
        if key in state:
            return state[key]
    raise KeyError(
        f"{ckpt_path}: expected 'model_state_dict' or 'model'; got {list(state.keys())}"
    )


# ---------------------------------------------------------------------------
# Input / long-form output
# ---------------------------------------------------------------------------
def _read_molecule_table(path: pathlib.Path) -> pd.DataFrame:
    """Read the input molecules from a .csv or an .xlsx."""
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        return pd.read_excel(path)
    raise ValueError(f"{path}: expected a .csv or .xlsx input table")


def _long_form(
    df: pd.DataFrame, smiles_column: str, backbone: str, raw: np.ndarray,
) -> pd.DataFrame:
    """One row per (molecule, split) holding the unclipped head output."""
    n_mols, n_splits = raw.shape
    return pd.DataFrame({
        "row": np.repeat(np.arange(n_mols), n_splits),
        "SMILES": np.repeat(df[smiles_column].to_numpy(), n_splits),
        "backbone": backbone,
        "split": np.tile(np.arange(n_splits), n_mols),
        "pampa_norm_raw": raw.reshape(-1),
    })


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------
def _report(
    out: pd.DataFrame,
    summary: pd.DataFrame,
    backbones: list[str],
    n_splits: int,
    out_csv: pathlib.Path,
    per_split_csv: pathlib.Path,
    summary_csv: pathlib.Path,
) -> None:
    print(f"\nwrote {out_csv}")
    print(f"      {per_split_csv}")
    print(f"      {summary_csv}")
    print(f"\n{summary.to_string(index=False)}")
    print(f"\n{len(backbones)} backbones x {n_splits} splits per molecule "
          "(assay range is log10 Papp [-8, -4])\n")
    print(f"{'backbone':<14}{'mean lo':>9}{'mean hi':>9}"
          f"{'med SD':>9}{'clipped':>9}{'all-clip':>10}")
    for backbone in backbones:
        mean = out[f"{backbone}_pampa_mean"]
        std = out[f"{backbone}_pampa_std"]
        n_clipped = int(out[f"{backbone}_n_splits_clipped"].sum())
        n_all = int(out[f"{backbone}_at_assay_limit"].sum())
        print(f"{backbone:<14}{mean.min():>9.2f}{mean.max():>9.2f}"
              f"{std.median():>9.2f}{n_clipped:>9}{n_all:>10}")
    print("\n'clipped' counts predictions hitting a detection limit out of "
          f"{len(out) * n_splits}; 'all-clip' counts molecules where all "
          f"{n_splits} splits agreed the value is past a bound.")


if __name__ == "__main__":
    INPUT_TABLE   = _REPO_ROOT / "data" / "input_peptides.csv"
    SMILES_COLUMN = "SMILES"
    # The four Single baselines behind Figure 3 (h1024 head, 1000-epoch cosine).
    EXPERIMENTS   = _REPO_ROOT / "experiments"
    BASELINE_DIR_BY_BACKBONE = {
        "chemprop":    EXPERIMENTS / "single_chemprop2d_7sources_h1024_cos1000",
        "gin_vn":      EXPERIMENTS / "single_gin_vn_7sources_h1024_cos1000",
        "attentivefp": EXPERIMENTS / "single_attentivefp_7sources_h1024_cos1000",
        "graphgps":    EXPERIMENTS / "single_graphgps_lr3e4_7sources_h1024_cos1000",
    }
    RUN_VERSION   = 0
    N_SPLITS      = 10
    # Input columns to carry into the readable summary, as row identifiers.
    LABEL_COLUMNS = ["index", "sequence", "ring", "MW", "HBD", "cLogP"]
    OUT_CSV       = _REPO_ROOT / "data" / "input_peptides_single_pred.csv"
    PER_SPLIT_CSV = _REPO_ROOT / "data" / "input_peptides_single_pred_per_split.csv"
    SUMMARY_CSV   = _REPO_ROOT / "data" / "input_peptides_single_pred_summary.csv"

    predict_smiles_single(
        input_table=INPUT_TABLE,
        smiles_column=SMILES_COLUMN,
        baseline_dir_by_backbone=BASELINE_DIR_BY_BACKBONE,
        run_version=RUN_VERSION,
        n_splits=N_SPLITS,
        out_csv=OUT_CSV,
        per_split_csv=PER_SPLIT_CSV,
        summary_csv=SUMMARY_CSV,
        label_columns=LABEL_COLUMNS,
    )
