"""MMP category-level diagnostic report for a trained model.

Loads a trained MMP checkpoint, forward-passes over the chosen split (test
by default), then groups the curated MMP pairs from each source's
``<source>_pairs.pkl`` by ``(category, n_changes)`` and reports per-group
metrics. This is **different from training-time evaluation** — the
training loop's `mmp_eval_loss` aggregates over every within-source pair;
this script restricts to the curated MMP pair set and groups by the
chemist-facing edit categories (D/L flip × n_changes, methylation × n_changes,
residue substitution × n_changes).

Per group, we report:
    - ``n_pairs`` — how many of these pairs sit in the eval split
    - ``pair_mse`` — mean (Δ_pred − Δ_true)² on raw PAMPA scale
    - ``sign_agreement`` — fraction with sign(Δ_pred) == sign(Δ_true)
    - ``bce`` — binary cross-entropy on
      ``P_improve = Φ(Δ_pred / 0.26)`` vs ``z = 1[Δ_true > 0]``

Output is a CSV with one row per ``(source, category, n_changes)`` plus
an ``ALL``-source summary row per ``(category, n_changes)``.

Usage::

    Edit the constants under ``if __name__ == "__main__":`` (run dir, split
    name, output path, decisive threshold) and run:

        python scripts/mmp_category_report.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.mmp_loader import MMPLoader, SOURCE_NAMES
from src.models_2d.dmpnn import DMPNN, DMPNNHead


_SOURCE_TO_PAIR_FILE = {
    "Townsend": "townsend_pairs.pkl",
    "Kelly":    "kelly_pairs.pkl",
    "Furukawa": "furukawa_pairs.pkl",
    "Wang":     "wang_pairs.pkl",
    "Naylor":   "naylor_pairs.pkl",
}

# Confidence sigma in raw PAMPA log units; matches validation doc.
CONFIDENCE_SIGMA_RAW = 0.26
_EPS = 1e-7


# -----------------------------------------------------------------------------
# Entrypoint
# -----------------------------------------------------------------------------

def main(
    run_dir: Path,
    pair_dir: Path,
    split_name: str,
    out_path: Path | None,
    decisive_threshold: float,
) -> None:
    cfg = _load_config(run_dir)
    loader = _build_loader(cfg)

    backbone_kind = _detect_backbone(cfg["model"])
    model = _build_model(cfg["model"], cfg["head"], loader.d_atom)
    ckpt_path = run_dir / "best_epoch_ckpt.pth"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    print(f"Loaded {backbone_kind} checkpoint @ epoch {state.get('epoch', '?')}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    pred_raw_by_id = _collect_predictions_raw(
        model, loader, split_name, device, backbone_kind,
    )
    print(f"Collected {len(pred_raw_by_id)} predictions on {split_name} split.")

    per_pair_df = _build_per_pair_dataframe(
        pred_raw_by_id, pair_dir, decisive_threshold,
    )
    print(f"Pairs in eval split (across all sources): {len(per_pair_df)}")
    print(f"Decisive threshold: |Δ_pred| > {decisive_threshold} raw → counts; "
          f"else marked as a tie.")

    out_df = _aggregate(per_pair_df)

    print("\n=== MMP category report ===")
    print(out_df.to_string(index=False))

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        print(f"\nWrote {out_path}")


# -----------------------------------------------------------------------------
# Per-pair construction (one row per pair across all sources)
# -----------------------------------------------------------------------------

def _build_per_pair_dataframe(
    pred_raw_by_id: dict[str, float],
    pair_dir: Path,
    decisive_threshold: float,
) -> pd.DataFrame:
    """For every curated MMP pair where both endpoints are in eval, return a row
    with source / category / n_changes / Δ_pred / Δ_true / sq_error / sign_match /
    bce_elem. Aggregations downstream just `groupby().mean()` these.
    """
    parts: list[pd.DataFrame] = []
    eval_ids = set(pred_raw_by_id.keys())
    for source in SOURCE_NAMES:
        path = pair_dir / _SOURCE_TO_PAIR_FILE[source]
        if not path.exists():
            raise FileNotFoundError(f"Pair file missing for source {source}: {path}")
        df = pd.read_pickle(path)
        df["id_i"] = df["id_i"].astype(str)
        df["id_j"] = df["id_j"].astype(str)
        in_eval = df[df["id_i"].isin(eval_ids) & df["id_j"].isin(eval_ids)].copy()
        if in_eval.empty:
            continue

        pred_i = in_eval["id_i"].map(pred_raw_by_id).to_numpy(dtype=np.float64)
        pred_j = in_eval["id_j"].map(pred_raw_by_id).to_numpy(dtype=np.float64)
        # Sign convention: the curated pair files store ``pampa_diff = pampa_i - pampa_j``
        # (parent minus child), so we match that convention on the prediction side too.
        # Δ > 0 ⇔ peptide ``i`` has higher PAMPA than peptide ``j`` (i.e., is more permeable).
        delta_pred = pred_i - pred_j
        delta_true = in_eval["pampa_diff"].to_numpy(dtype=np.float64)

        sq_error = (delta_pred - delta_true) ** 2
        sign_match = (np.sign(delta_pred) == np.sign(delta_true)).astype(np.float64)
        # Ties (|Δ_pred| ≤ threshold) are reported separately and excluded
        # from `sign_agreement`. The threshold defaults to 0.43 raw — i.e.
        # 90 % two-sided coverage of the pair-difference noise distribution
        # at SE_diff = 0.26. See docs/design/noise-floor-derivation.md.
        is_tie = (np.abs(delta_pred) <= decisive_threshold).astype(np.float64)
        # BCE per pair: −(z log p + (1-z) log(1-p))
        p_improve = 0.5 * (1.0 + _erf_np(delta_pred / (CONFIDENCE_SIGMA_RAW * math.sqrt(2.0))))
        p_improve = np.clip(p_improve, _EPS, 1.0 - _EPS)
        z = (delta_true > 0).astype(np.float64)
        bce_elem = -(z * np.log(p_improve) + (1.0 - z) * np.log(1.0 - p_improve))

        parts.append(pd.DataFrame({
            "source":     source,
            "category":   in_eval["category"].values,
            "n_changes":  in_eval["n_changes"].astype(int).values,
            "delta_pred": delta_pred,
            "delta_true": delta_true,
            "sq_error":   sq_error,
            "sign_match": sign_match,
            "is_tie":     is_tie,
            "bce_elem":   bce_elem,
        }))
    if not parts:
        raise RuntimeError("No curated MMP pairs landed in the eval split.")
    return pd.concat(parts, ignore_index=True)


def _aggregate(per_pair_df: pd.DataFrame) -> pd.DataFrame:
    """Per (source, category, n_changes) plus an ALL-source row per (category, n_changes).

    ``sign_agreement`` is computed on **non-tied** pairs only (Δ_pred ≠ 0); ``n_ties``
    is reported alongside so a high tie count visibly distinguishes "model has no
    signal here" from "model is decisively wrong."
    """
    def _group_metrics(g: pd.DataFrame) -> pd.Series:
        decided = g[g["is_tie"] == 0.0]
        if len(decided) == 0:
            sign_agreement = float("nan")
        else:
            sign_agreement = decided["sign_match"].mean()
        return pd.Series({
            "n_pairs":        int(len(g)),
            "n_ties":         int(g["is_tie"].sum()),
            "pair_mse":       g["sq_error"].mean(),
            "sign_agreement": sign_agreement,
            "bce":            g["bce_elem"].mean(),
        })

    by_src = (per_pair_df
        .groupby(["source", "category", "n_changes"], observed=True)
        .apply(_group_metrics, include_groups=False)
        .reset_index())

    by_cat = (per_pair_df
        .groupby(["category", "n_changes"], observed=True)
        .apply(_group_metrics, include_groups=False)
        .reset_index())
    by_cat.insert(0, "source", "ALL")

    out = pd.concat([by_src, by_cat], ignore_index=True)
    out = out.sort_values(["category", "n_changes", "source"]).reset_index(drop=True)
    # _group_metrics returns a Series mixing ints and floats; pandas upcasts the
    # int counts to float during apply. Restore int dtype on the count columns.
    for col in ("n_pairs", "n_ties"):
        out[col] = out[col].astype(int)
    return out


# -----------------------------------------------------------------------------
# Model + loader rebuild from saved config
# -----------------------------------------------------------------------------

def _build_loader(cfg: dict) -> MMPLoader:
    dc = cfg["data"]
    paths = cfg["paths"]
    return MMPLoader(
        csv_path=_resolve(paths["csv_path"]),
        cache_file=_resolve(paths["cache_file"]),
        env=dc["env"] if isinstance(dc["env"], list) else [dc["env"]],
        total_conformers=int(dc["total_conformers"]),
        conformers_per_env=int(dc["conformers_per_env"]),
        split=int(dc["split"]),
        train_sources=list(dc["train_sources"]),
        eval_sources=list(dc["eval_sources"]),
        k_large=int(dc["k_large"]),
        k_small=int(dc["k_small"]),
        num_train_batches_per_epoch=int(dc["num_train_batches_per_epoch"]),
        num_workers=int(dc["num_workers"]),
        seed=int(dc["seed"]),
    )


class _DMPNNWrapper(torch.nn.Module):
    """Same wrapper as in main_train_mmp.py — kept inline to avoid cross-script import."""

    def __init__(self, backbone: DMPNN, head: DMPNNHead):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, batch: dict) -> torch.Tensor:
        node_feat     = batch["node_feat"][:, 0]
        bond_features = batch["bond_features"]
        atom_mask     = batch["atom_mask"]
        h = self.backbone(node_feat, bond_features, atom_mask)
        return self.head(h)


def _detect_backbone(model_cfg: dict) -> str:
    """Infer backbone from saved config.

    - DMPNN run saves ``model.type: dmpnn`` and a nested ``model.dmpnn`` block.
    - Chemprop run saves a flat ``model`` block (no nested ``dmpnn``); chemprop
      keys (``d_hidden``, ``depth``, ``aggregation_norm``) live directly under
      ``model``. We match that pattern.
    """
    if "type" in model_cfg:
        return model_cfg["type"]
    if "dmpnn" in model_cfg:
        return "dmpnn"
    return "chemprop"


def _build_model(model_cfg: dict, head_cfg: dict, d_atom: int) -> torch.nn.Module:
    backbone_kind = _detect_backbone(model_cfg)
    if backbone_kind == "dmpnn":
        dc = model_cfg["dmpnn"]
        backbone = DMPNN(
            d_atom=d_atom,
            d_bond_feat=int(dc["d_bond_feat"]),
            d_hidden=int(dc["d_hidden"]),
            depth=int(dc["depth"]),
            dropout=float(dc["dropout"]),
            d_out=int(dc["d_out"]),
            aggregation_norm=float(dc["aggregation_norm"]),
        )
        head = DMPNNHead(
            d_in=int(dc["d_out"]),
            d_hidden=int(head_cfg["d_hidden"]),
            dropout=float(head_cfg["dropout"]),
        )
        return _DMPNNWrapper(backbone, head)
    if backbone_kind == "chemprop":
        # Lazy import — only required when evaluating a chemprop run.
        from chemprop.models import MPNN
        from chemprop.nn import BondMessagePassing, NormAggregation, RegressionFFN
        d_h = int(model_cfg["d_hidden"])
        # Atom + bond feature dims come from chemprop's featurizer (72 + 14).
        # Reproduce the same featurizer here so the input dims match the trained model.
        from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
        from rdkit import Chem
        feat = SimpleMoleculeMolGraphFeaturizer()
        probe = feat(Chem.MolFromSmiles("CC"))
        d_v, d_e = probe.V.shape[1], probe.E.shape[1]
        mp = BondMessagePassing(
            d_v=d_v, d_e=d_e, d_h=d_h,
            depth=int(model_cfg["depth"]), dropout=float(model_cfg["dropout"]),
            activation="relu",
        )
        agg = NormAggregation(norm=float(model_cfg["aggregation_norm"]))
        ffn = RegressionFFN(
            input_dim=d_h,
            hidden_dim=int(head_cfg["d_hidden"]),
            n_layers=int(head_cfg.get("n_layers", 1)),
            dropout=float(head_cfg["dropout"]),
            n_tasks=1,
        )
        # init_lr / max_lr / final_lr are constructor-required by chemprop's MPNN
        # but we only run inference here, so any positive values are fine.
        return MPNN(
            message_passing=mp, agg=agg, predictor=ffn, batch_norm=False,
            init_lr=1e-4, max_lr=1e-3, final_lr=1e-4,
        )
    raise NotImplementedError(
        f"Backbone {backbone_kind!r} not supported. Expected 'dmpnn' or 'chemprop'."
    )


# -----------------------------------------------------------------------------
# Forward pass + raw-PAMPA conversion
# -----------------------------------------------------------------------------

def _collect_predictions_raw(
    model: torch.nn.Module,
    loader: MMPLoader,
    split_name: str,
    device: torch.device,
    backbone_kind: str,
) -> dict[str, float]:
    """Forward over the chosen split; return ``{CycPeptMPDB_ID: raw_pampa_pred}``.

    Dispatches on ``backbone_kind`` because DMPNN consumes the standard
    ``conformer_collate_fn`` batch dict, while chemprop's MPNN consumes a
    ``BatchMolGraph`` built from per-peptide SMILES.
    """
    if split_name == "test":
        items = loader.ds_test.data_list
    elif split_name == "val":
        items = loader.ds_val.data_list
    elif split_name == "train":
        items = loader.ds_train.data_list
    else:
        raise ValueError(f"Unknown split-name {split_name!r}; expected test/val/train.")

    if backbone_kind == "dmpnn":
        return _collect_predictions_dmpnn(model, loader, split_name, device)
    if backbone_kind == "chemprop":
        return _collect_predictions_chemprop(model, items, loader, device)
    raise NotImplementedError(f"Unknown backbone_kind: {backbone_kind!r}")


def _collect_predictions_dmpnn(model, loader, split_name, device) -> dict[str, float]:
    if split_name == "test":
        dl = loader.test_dataloader()
    elif split_name == "val":
        dl = loader.val_dataloader()
    elif split_name == "train":
        from torch.utils.data import DataLoader
        from src.mol_dataset import conformer_collate_fn
        dl = torch.utils.data.DataLoader(
            loader.ds_train, batch_size=3 * loader._k_large + loader._k_small,
            shuffle=False, num_workers=loader._num_workers,
            collate_fn=conformer_collate_fn, pin_memory=True,
        )
    else:
        raise ValueError(split_name)

    model.eval()
    out: dict[str, float] = {}
    with torch.inference_mode():
        for batch in dl:
            batch_dev = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
            preds = model(batch_dev).flatten().detach().cpu().numpy()
            for cpmp_id, scaled in zip(batch["CycPeptMPDB_ID"], preds):
                out[str(cpmp_id)] = float(loader.inverse_transform_label(float(scaled)))
    return out


def _collect_predictions_chemprop(model, items, loader, device) -> dict[str, float]:
    """Build SMILES → chemprop MolGraph map for the eval items, batch into
    BatchMolGraphs, forward through chemprop's MPNN."""
    from chemprop.data import BatchMolGraph
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from rdkit import Chem

    featurizer = SimpleMoleculeMolGraphFeaturizer()
    s2g: dict = {}
    for m in items:
        if m.SMILES not in s2g:
            mol = Chem.MolFromSmiles(m.SMILES)
            if mol is None:
                raise ValueError(f"RDKit failed to parse SMILES for {m.CycPeptMPDB_ID}: {m.SMILES!r}")
            s2g[m.SMILES] = featurizer(mol)

    chunk = 32
    model.eval()
    out: dict[str, float] = {}
    with torch.inference_mode():
        for i in range(0, len(items), chunk):
            block = items[i:i + chunk]
            bmg = BatchMolGraph([s2g[m.SMILES] for m in block])
            bmg.to(device)
            preds = model(bmg).flatten().detach().cpu().numpy()
            for m, scaled in zip(block, preds):
                out[str(m.CycPeptMPDB_ID)] = float(loader.inverse_transform_label(float(scaled)))
    return out


# -----------------------------------------------------------------------------
# Plumbing
# -----------------------------------------------------------------------------

def _load_config(run_dir: Path) -> dict:
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not in run dir: {run_dir}")
    with cfg_path.open() as f:
        return yaml.safe_load(f)


def _resolve(p) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def _erf_np(x: np.ndarray) -> np.ndarray:
    # numpy's vectorized erf (via scipy not assumed; use math.erf elementwise via vectorize)
    return np.vectorize(math.erf, otypes=[np.float64])(x)


if __name__ == "__main__":
    # Edit these constants and rerun. No CLI flags by design — see
    # ~/CLAUDE.md "Script Argument Style".
    RUN_DIR = REPO_ROOT / "experiments/mmp/run_mmp_chemprop_long_lr1e4_split8"
    PAIR_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
    SPLIT_NAME = "test"  # one of: "test", "val", "train"
    # Default: print-only. Flip to True to also dump a CSV next to the run dir.
    SAVE_CSV = False
    OUT_PATH = RUN_DIR / f"category_report_{SPLIT_NAME}.csv" if SAVE_CSV else None
    # |Δ_pred| (raw PAMPA log-units) below which a pair is a "tie" and excluded
    # from sign_agreement. 0.43 = 90% two-sided coverage of the noise floor at
    # SE_diff = 0.26 (see docs/design/noise-floor-derivation.md).
    DECISIVE_THRESHOLD = 0.43

    main(
        run_dir=RUN_DIR,
        pair_dir=PAIR_DIR,
        split_name=SPLIT_NAME,
        out_path=OUT_PATH,
        decisive_threshold=DECISIVE_THRESHOLD,
    )
