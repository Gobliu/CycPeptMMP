"""Train matched-molecular-pair graph siamese-F model (any registered backbone).

Predicts ΔPAMPA between two peptides (regression) OR P(A>B) under a
Gaussian-CDF noise model (classification), via:

    f_A = backbone(batch_A)               # shared per-peptide encoder
    f_B = backbone(batch_B)
    pred = head(concat([f_A, f_B]))       # 2*hidden -> hidden -> 1

The (B, 1) head output is interpreted as Δy (regression, MSE loss) or as
a logit for P(A>B) (classification, BCE loss with Gaussian-CDF soft
labels). Selected by ``head.task_type`` in the YAML.

Backbone is selected by ``backbone.kind`` in the YAML and dispatched
through ``_BACKEND`` (see registry block below). Adding a new backbone =
write the model class + register an entry here. The shared train loop,
swap-aug logic, eval-by-regime, EarlyStopping, checkpointing are
backbone-agnostic.

Loss / labels by task_type:
    regression     — MSE on raw Δy = pampa(A) − pampa(B). Swap-aug
                     pairs (A, B, +Δ) with (B, A, −Δ).
    classification — BCE on soft target y = Φ(Δ_meas / σ_Δ), interpreted
                     as P(POS|A,B) under N(Δ_true, σ_Δ²) noise. Swap-aug
                     pairs (A, B, y) with (B, A, 1−y). σ_Δ from
                     ``head.sigma_delta`` (default 0.336 calibrates τ=0.43
                     to a 90% one-sided CI).

Eval regimes (kelly_data_split.csv per-component splits + the
kelly_pair_graph.pkl edge list; see
docs/design/mmp-architecture-and-sampling-design.md §6 for the regime
definitions and split rules):

    R1   both train             -> training pool, sampled for SGD (not reported)
    R2   one train + one held-out  -> headline lead-opt metric
    R3   both held-out          -> hardest-stress metric
    dropped (val/test cross)    -> unused

Run env: depends on ``backbone.kind``:
    chemprop2d -> conda activate chemprop  (chemprop 2.x + torch)
    painn3d    -> conda activate ensemformer  (no chemprop dependency)

Usage:
    python scripts/main_train_matched_molecular_pair_graph.py \\
        --config config/matched_molecular_pair_graph.yaml
"""

import argparse
import logging
import math
import pathlib
import sys

import numpy as np
import torch
import yaml
from torch import nn

# Anchor the repo root via __file__ — imports work from any cwd.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.matched_molecular_pair_graph_3d_loader import (
    PeptidePairGraph3DLoader,
    EdgeBatchSampler3D,
    collate_peptides_3d,
)
# matched_molecular_pair_graph_loader imports chemprop at module level —
# import it lazily inside the chemprop2d backend helpers so the painn3d
# path can run under the chemprop-free `ensemformer` env.
from src.matched_molecular_pair_graph_model import MatchedMolecularPairGraphModel
from src.config_validation import validate_matched_molecular_pair_graph_config
from src.callbacks import EarlyStoppingCallback
from src.loggers import LoggerCollection, CSVLogger, TensorBoardLogger
from src.utils import seed_everything, get_next_version, print_parameters_count


# ===========================================================================
# Backend registry
# ---------------------------------------------------------------------------
# Each entry adapts one backbone family to the otherwise-shared train/eval
# loop via four callables:
#   build_loader(cfg, repo_root)        -> loader (exposes .edge_pools and
#                                          a per-peptide feature lookup attr)
#   build_train_sampler(loader,
#                       edges_R1,
#                       training_cfg)   -> sampler that yields
#                                          (batch_combined, idx_A, idx_B, delta_y)
#   collate_eval(loader, rows)          -> (batch_combined, idx_A, idx_B)
#                                          for a slice of edges (eval-side)
#   to_device(batch, device)            -> batch moved to device (chemprop's
#                                          BMG mutates in place; the 3D dict
#                                          returns a new dict)
#
# Adding a new backbone (e.g. egnn3d, se3t3d): add the four helpers and a
# registry entry. No other changes to this file.
# ===========================================================================


def _resolve_sources(cfg: dict, repo_root: pathlib.Path) -> dict[str, dict]:
    """Resolve `data.sources` graph_pkl paths against repo_root (so YAML can use relative paths)."""
    out = {}
    for name, src_cfg in cfg["data"]["sources"].items():
        graph_pkl = pathlib.Path(src_cfg["graph_pkl"])
        if not graph_pkl.is_absolute():
            graph_pkl = repo_root / graph_pkl
        out[name] = {"graph_pkl": graph_pkl, "pair_dist_cutoff": src_cfg["pair_dist_cutoff"]}
    return out


def _build_loader_chemprop2d(cfg: dict, repo_root: pathlib.Path):
    from src.matched_molecular_pair_graph_loader import PeptidePairGraphLoader
    return PeptidePairGraphLoader(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        sources=_resolve_sources(cfg, repo_root),
        split_k=cfg["data"]["split_k"],
    )


def _build_loader_painn3d(cfg: dict, repo_root: pathlib.Path):
    return PeptidePairGraph3DLoader(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        sources=_resolve_sources(cfg, repo_root),
        cache_pt=repo_root  / cfg["paths"]["cache_pt"],
        frame_envs=cfg["data"]["frame_envs"],
        cutoff=cfg["data"]["cutoff"],
        split_k=cfg["data"]["split_k"],
        frame_seed=cfg["training"]["seed"],
    )


def _build_train_sampler_chemprop2d(loader, edges_R1, training_cfg: dict):
    from src.matched_molecular_pair_graph_loader import EdgeBatchSampler
    return EdgeBatchSampler(
        edges=edges_R1,
        molgraph_lookup=loader.molgraph_lookup,
        batch_size=training_cfg["batch_size"],
        balance_by_zone=training_cfg["balance_by_zone"],
        seed=training_cfg["seed"],
        sampler=training_cfg.get("sampler"),
        peptide_source=getattr(loader, "peptide_source", None),
        target_source=training_cfg.get("target_source"),
    )


def _build_train_sampler_painn3d(loader, edges_R1, training_cfg: dict):
    return EdgeBatchSampler3D(
        edges=edges_R1,
        peptide_3d_lookup=loader.peptide_3d_lookup,
        batch_size=training_cfg["batch_size"],
        balance_by_zone=training_cfg["balance_by_zone"],
        seed=training_cfg["seed"],
    )


def _collate_eval_chemprop2d(loader, rows):
    """rows: DataFrame slice with id_i, id_j. Returns (bmg, idx_A, idx_B).

    Pack A peptides at [0, n) then B peptides at [n, 2n) so the backbone
    runs once over 2n peptides; the head picks A vs B via idx_A / idx_B.
    """
    from chemprop.data import BatchMolGraph
    pids = (
        [int(p) for p in rows["id_i"]]
        + [int(p) for p in rows["id_j"]]
    )
    bmg = BatchMolGraph([loader.molgraph_lookup[p] for p in pids])
    n = len(rows)
    return bmg, torch.arange(0, n), torch.arange(n, 2 * n)


def _collate_eval_painn3d(loader, rows):
    pids = (
        [int(p) for p in rows["id_i"]]
        + [int(p) for p in rows["id_j"]]
    )
    batch = collate_peptides_3d(loader.peptide_3d_lookup, pids)
    n = len(rows)
    return batch, torch.arange(0, n), torch.arange(n, 2 * n)


def _to_device_chemprop2d(batch, device):
    batch.to(device)  # chemprop BMG: in-place
    return batch


def _to_device_painn3d(batch: dict, device) -> dict:
    return {
        "h":               batch["h"].to(device),
        "x":               batch["x"].to(device),
        "edges":           [e.to(device) for e in batch["edges"]],
        "atom_to_peptide": batch["atom_to_peptide"].to(device),
        "n_peptides":      batch["n_peptides"],
    }


def _set_train_mode_noop(loader):
    pass


def _set_eval_mode_noop(loader):
    pass


def _build_loader_attentivefp(cfg: dict, repo_root: pathlib.Path):
    from src.matched_molecular_pair_graph_pyg_loader import PeptidePairGraphPyGLoader
    return PeptidePairGraphPyGLoader(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        sources=_resolve_sources(cfg, repo_root),
        split_k=cfg["data"]["split_k"],
    )


def _build_loader_graphgps(cfg: dict, repo_root: pathlib.Path):
    """PyG loader with RWSE precomputed per peptide (graphgps backbone)."""
    from src.matched_molecular_pair_graph_pyg_loader import PeptidePairGraphPyGLoader
    return PeptidePairGraphPyGLoader(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        sources=_resolve_sources(cfg, repo_root),
        split_k=cfg["data"]["split_k"],
        rwse_walk_length=int(cfg["backbone"]["graphgps"]["rwse_walk_length"]),
    )


def _build_train_sampler_attentivefp(loader, edges_R1, training_cfg: dict):
    from src.matched_molecular_pair_graph_pyg_loader import EdgeBatchSamplerPyG
    return EdgeBatchSamplerPyG(
        edges=edges_R1,
        pyg_lookup=loader.pyg_lookup,
        batch_size=training_cfg["batch_size"],
        balance_by_zone=training_cfg["balance_by_zone"],
        seed=training_cfg["seed"],
        sampler=training_cfg.get("sampler"),
    )


def _collate_eval_attentivefp(loader, rows):
    from src.matched_molecular_pair_graph_pyg_loader import collate_peptides_pyg
    pids = (
        [int(p) for p in rows["id_i"]]
        + [int(p) for p in rows["id_j"]]
    )
    batch = collate_peptides_pyg(loader.pyg_lookup, pids)
    n = len(rows)
    return batch, torch.arange(0, n), torch.arange(n, 2 * n)


def _to_device_attentivefp(batch, device):
    return batch.to(device)


def _set_train_mode_painn3d(loader):
    """Switch the per-epoch frame sampler back to random-sampling mode."""
    loader.peptide_3d_lookup.set_mode("random")


def _set_eval_mode_painn3d(loader):
    """Switch the per-epoch frame sampler to deterministic rep-frame mode."""
    loader.peptide_3d_lookup.set_mode("rep")


_BACKEND = {
    "chemprop2d": {
        "build_loader":        _build_loader_chemprop2d,
        "build_train_sampler": _build_train_sampler_chemprop2d,
        "collate_eval":        _collate_eval_chemprop2d,
        "to_device":           _to_device_chemprop2d,
        "set_train_mode":      _set_train_mode_noop,
        "set_eval_mode":       _set_eval_mode_noop,
    },
    "attentivefp": {
        "build_loader":        _build_loader_attentivefp,
        "build_train_sampler": _build_train_sampler_attentivefp,
        "collate_eval":        _collate_eval_attentivefp,
        "to_device":           _to_device_attentivefp,
        "set_train_mode":      _set_train_mode_noop,
        "set_eval_mode":       _set_eval_mode_noop,
    },
    # gin_vn shares the OGB-featurized PyG data path with attentivefp;
    # only the backbone class (built by `MatchedMolecularPairGraphModel`)
    # differs.
    "gin_vn": {
        "build_loader":        _build_loader_attentivefp,
        "build_train_sampler": _build_train_sampler_attentivefp,
        "collate_eval":        _collate_eval_attentivefp,
        "to_device":           _to_device_attentivefp,
        "set_train_mode":      _set_train_mode_noop,
        "set_eval_mode":       _set_eval_mode_noop,
    },
    "painn3d": {
        "build_loader":        _build_loader_painn3d,
        "build_train_sampler": _build_train_sampler_painn3d,
        "collate_eval":        _collate_eval_painn3d,
        "to_device":           _to_device_painn3d,
        "set_train_mode":      _set_train_mode_painn3d,
        "set_eval_mode":       _set_eval_mode_painn3d,
    },
    # graphgps shares the OGB-featurized PyG data path with attentivefp;
    # only the loader differs (RWSE precompute) and the backbone class.
    "graphgps": {
        "build_loader":        _build_loader_graphgps,
        "build_train_sampler": _build_train_sampler_attentivefp,
        "collate_eval":        _collate_eval_attentivefp,
        "to_device":           _to_device_attentivefp,
        "set_train_mode":      _set_train_mode_noop,
        "set_eval_mode":       _set_eval_mode_noop,
    },
}


# ---------------------------------------------------------------------------
# Config + run dir
# ---------------------------------------------------------------------------
def load_config(config_path: pathlib.Path) -> dict:
    """Load YAML and validate against the matched-molecular-pair-graph schema."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    validate_matched_molecular_pair_graph_config(cfg)
    return cfg


def make_run_dir(cfg: dict) -> pathlib.Path:
    """Create run_<version>/, refuse to clobber, save resolved config copy."""
    log_base = _REPO_ROOT / cfg["paths"]["experiments_dir"]
    version = cfg["training"].get("version") or get_next_version(log_base)
    run_dir = log_base / f"run_{version}"
    resuming = cfg["paths"].get("load_checkpoint") is not None
    if not resuming and run_dir.exists() and any(run_dir.glob("*.pth")):
        raise FileExistsError(
            f"Run directory already contains checkpoints: {run_dir}\n"
            "Set training.version to a fresh value or remove the old run."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    return run_dir


def setup_logging(run_dir: pathlib.Path, cfg: dict) -> None:
    """Stream + file logger; echo CLI command and resolved config to the log."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "train.log"),
        ],
    )
    logging.info("CLI command: %s", " ".join(sys.argv))
    logging.info(
        "Resolved config:\n%s",
        yaml.dump(cfg, default_flow_style=False, sort_keys=False),
    )


# ---------------------------------------------------------------------------
# Training step (backbone-agnostic; only `to_device` is backend-specific)
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: MatchedMolecularPairGraphModel,
    sampler,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_swap_aug: bool,
    to_device,
    grad_clip_max_norm: float,
    task_type: str,
    sigma_delta: float,
) -> dict[str, float]:
    """One pass over R1 training-pool edges via ``sampler``.

    ``sampler`` yields ``(batch_combined, idx_A, idx_B, delta_y)`` per batch
    where ``delta_y`` is the raw measured pampa_diff. The backbone runs
    ONCE on the 2*B-peptide combined batch; the head runs once on
    ``(f_A, f_B)`` and (if ``use_swap_aug``) again on ``(f_B, f_A)`` — no
    extra backbone pass.

    Loss target depends on ``task_type``:
      regression     — target_fwd = +Δ;  target_swap = −Δ.
      classification — target_fwd = Φ(Δ / σ_Δ);  target_swap = 1 − target_fwd.
    """
    model.train()
    sum_loss, sum_abs_err, n_total = 0.0, 0.0, 0
    sqrt2 = math.sqrt(2.0)
    for batch_combined, idx_A, idx_B, delta_y in sampler:
        batch_combined = to_device(batch_combined, device)
        idx_A   = idx_A.to(device)
        idx_B   = idx_B.to(device)
        delta_y = delta_y.to(device)

        if task_type == "classification":
            # Gaussian CDF: Φ(x) = 0.5 * (1 + erf(x / sqrt(2)))
            target_fwd  = 0.5 * (1.0 + torch.erf(delta_y / (sigma_delta * sqrt2)))
            target_swap = 1.0 - target_fwd
        else:
            target_fwd  = delta_y
            target_swap = -delta_y

        optimizer.zero_grad()
        features = model.backbone(batch_combined)      # (2*B, hidden)
        f_A      = features[idx_A]                     # (B, hidden)
        f_B      = features[idx_B]                     # (B, hidden)
        pred     = model.head(f_A, f_B).squeeze(-1)    # (B,)  -- Δy or logit
        loss_fwd = criterion(pred, target_fwd)
        if use_swap_aug:
            pred_swap = model.head(f_B, f_A).squeeze(-1)   # head only — no extra backbone pass
            loss = 0.5 * (loss_fwd + criterion(pred_swap, target_swap))
        else:
            loss = loss_fwd
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
        optimizer.step()

        bs = delta_y.size(0)
        sum_loss += loss.item() * bs
        # Diagnostic: |raw Δ_pred − Δ_true| for regression; for classification
        # we report the equivalent on the soft target (|sigmoid(logit) − target|).
        if task_type == "classification":
            sum_abs_err += (pred.detach().sigmoid() - target_fwd).abs().sum().item()
        else:
            sum_abs_err += (pred.detach() - delta_y).abs().sum().item()
        n_total += bs

    return {
        "train/loss": sum_loss / n_total,
        "train/MAE":  sum_abs_err / n_total,
        "train/n":    n_total,
    }


# ---------------------------------------------------------------------------
# Eval step (one pool at a time; backbone-agnostic via collate_eval/to_device)
# ---------------------------------------------------------------------------
def evaluate_pool(
    model: MatchedMolecularPairGraphModel,
    edges,                              # pd.DataFrame with id_i, id_j, pampa_diff, zone, events
    *,
    loader,
    collate_eval,
    to_device,
    device: torch.device,
    symmetrize: bool,
    regime_name: str,
    task_type: str,
    sigma_delta: float,
    batch_size: int = 256,
) -> dict[str, float]:
    """Run the model over ``edges`` and return regime-prefixed metrics.

    Regression task_type:
      - ``regime/MAE``, ``regime/RMSE`` on raw Δy.
      - per zone and per single-axis modification type: MAE.
      - ``symmetrize=True`` antisymmetrizes the prediction:
        ``0.5 * (head(f_A, f_B) − head(f_B, f_A))``.

    Classification task_type:
      - ``regime/BCE``: binary cross-entropy on soft target Φ(Δ/σ_Δ).
      - ``regime/F1_directional``: F1 with positive class = "directional"
        (true |Δ| > τ where τ = z_{0.9} * σ_Δ ≈ 0.43). Predicted
        directional iff |sigmoid(logit) − 0.5| > 0.4 (i.e. P(POS) > 0.9 or
        < 0.1) — same calibration the soft-label scheme uses.
      - ``regime/accuracy_3class``: hard NEG/HARD/POS accuracy against the
        ``zone`` column.
      - ``symmetrize=True`` antisymmetrizes the LOGIT:
        ``0.5 * (logit_AB − logit_BA)``.

    Multi-axis or multi-position edges are bucketed as ``"multi"``. All
    returned keys are prefixed with ``regime_name + "/"``.
    """
    model.eval()
    edges = edges.reset_index(drop=True)
    if len(edges) == 0:
        # Empty regime pool (can happen when the held-out source is small
        # enough that e.g. R3_val has zero within-val pairs). Skip eval but
        # populate placeholder keys so downstream code that pulls e.g.
        # R3_val/MAE for logging doesn't KeyError.
        if task_type == "regression":
            return {f"{regime_name}/n": 0, f"{regime_name}/MAE": float("nan"), f"{regime_name}/RMSE": float("nan")}
        return {f"{regime_name}/n": 0, f"{regime_name}/BCE": float("nan"), f"{regime_name}/F1_directional": float("nan")}
    preds_chunks, truths_chunks, zones_all, types_all = [], [], [], []

    with torch.no_grad():
        for start in range(0, len(edges), batch_size):
            rows = edges.iloc[start:start + batch_size]
            batch_combined, idx_A, idx_B = collate_eval(loader, rows)
            batch_combined = to_device(batch_combined, device)
            idx_A = idx_A.to(device)
            idx_B = idx_B.to(device)
            delta_y = torch.tensor(
                rows["pampa_diff"].values, dtype=torch.float32, device=device
            )

            features = model.backbone(batch_combined)        # (2n, hidden)
            f_A = features[idx_A]
            f_B = features[idx_B]
            pred = model.head(f_A, f_B).squeeze(-1)
            if symmetrize:
                pred_swap = model.head(f_B, f_A).squeeze(-1)
                # For both regression (Δ) and classification (logit):
                # antisymmetric quantity is 0.5 * (pred_AB − pred_BA).
                pred = 0.5 * (pred - pred_swap)

            preds_chunks.append(pred.cpu())
            truths_chunks.append(delta_y.cpu())
            zones_all.extend(rows["zone"].tolist())
            for events in rows["events"]:
                if len(events) == 1 and len(events[0]["axes"]) == 1:
                    types_all.append(events[0]["axes"][0])
                else:
                    types_all.append("multi")

    preds  = torch.cat(preds_chunks)            # raw Δ_pred (regression) or logit (classification)
    truths = torch.cat(truths_chunks)           # raw Δ_meas
    metrics: dict = {f"{regime_name}/n": int(len(preds))}

    if task_type == "regression":
        abs_err = (preds - truths).abs()
        sq_err  = (preds - truths) ** 2
        metrics[f"{regime_name}/MAE"]  = abs_err.mean().item()
        metrics[f"{regime_name}/RMSE"] = sq_err.mean().sqrt().item()
        zones_arr = np.array(zones_all)
        for zone in ("NEG", "HARD", "POS"):
            mask = zones_arr == zone
            n_zone = int(mask.sum())
            if n_zone:
                metrics[f"{regime_name}/{zone}/MAE"] = float(abs_err[mask].mean())
                metrics[f"{regime_name}/{zone}/n"] = n_zone
        types_arr = np.array(types_all)
        for typ in np.unique(types_arr):
            mask = types_arr == typ
            n_typ = int(mask.sum())
            if n_typ:
                metrics[f"{regime_name}/type/{typ}/MAE"] = float(abs_err[mask].mean())
                metrics[f"{regime_name}/type/{typ}/n"] = n_typ
        return metrics

    # ---- classification metrics ----
    sqrt2 = math.sqrt(2.0)
    soft_target = 0.5 * (1.0 + torch.erf(truths / (sigma_delta * sqrt2)))
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        preds, soft_target, reduction="mean"
    ).item()
    metrics[f"{regime_name}/BCE"] = bce

    probs = torch.sigmoid(preds)
    # Hard 3-class prediction: P>0.9 → POS, P<0.1 → NEG, else HARD.
    pred_class = np.where(probs.numpy() > 0.9, "POS",
                  np.where(probs.numpy() < 0.1, "NEG", "HARD"))
    zones_arr = np.array(zones_all)
    metrics[f"{regime_name}/accuracy_3class"] = float((pred_class == zones_arr).mean())

    # F1 with positive class = directional (|true Δ| > τ).
    true_dir = (zones_arr != "HARD")
    pred_dir = (pred_class != "HARD")
    tp = int((true_dir &  pred_dir).sum())
    fp = int((~true_dir & pred_dir).sum())
    fn = int((true_dir & ~pred_dir).sum())
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec  = tp / (tp + fn) if (tp + fn) else float("nan")
    f1   = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    metrics[f"{regime_name}/F1_directional"]        = f1
    metrics[f"{regime_name}/precision_directional"] = prec
    metrics[f"{regime_name}/recall_directional"]    = rec
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(config_path: pathlib.Path) -> None:
    torch.set_float32_matmul_precision("high")          # TF32 on RTX 5090 (Ada)

    cfg = load_config(config_path)
    run_dir = make_run_dir(cfg)
    setup_logging(run_dir, cfg)
    seed_everything(cfg["training"]["seed"])

    # 0. Backend dispatch — single source of truth for backbone-specific code.
    kind = cfg["backbone"]["kind"]
    backend = _BACKEND[kind]
    logging.info("Backend kind: %s", kind)

    # 1. Data — peptide table + edge graph; bucket edges per regime for split_k.
    loader = backend["build_loader"](cfg, _REPO_ROOT)
    pools = loader.edge_pools
    logging.info(
        "Edge pools (split %d): %s",
        cfg["data"]["split_k"],
        {k: len(v) for k, v in pools.items()},
    )

    # 2. Sampler — R1 only, optionally zone-balanced. Swap-aug is applied in
    #    train_one_epoch (post-batch), not in the sampler.
    train_sampler = backend["build_train_sampler"](loader, pools["R1"], cfg["training"])

    # 3. Model — backbone (registry-dispatched) + concat-MLP head.
    device = torch.device("cuda")
    model = MatchedMolecularPairGraphModel(
        backbone_cfg=cfg["backbone"],
        head_cfg=cfg["head"],
    ).to(device)
    print_parameters_count(model)

    # 4. Optim + loss + scheduler. AdamW (decoupled weight decay) is used so
    #    `training.weight_decay` actually pulls weights toward zero each step
    #    rather than being absorbed into Adam's gradient adaptation. With
    #    weight_decay=0 it's identical to Adam.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    task_type   = cfg["head"].get("task_type", "regression")
    sigma_delta = float(cfg["head"]["sigma_delta"]) if task_type == "classification" else 1.0
    if task_type == "regression":
        criterion = nn.MSELoss()
        val_metric_key  = "R2_val/MAE"
        val_metric_dir  = "min"
    elif task_type == "classification":
        criterion = nn.BCEWithLogitsLoss()
        val_metric_key  = "R2_val/BCE"
        val_metric_dir  = "min"
    else:
        raise ValueError(f"head.task_type must be regression or classification; got {task_type!r}")
    logging.info("task_type=%s, val_metric_key=%s (sigma_delta=%.4f if classification)",
                 task_type, val_metric_key, sigma_delta)
    # LR scheduler. Default = plain CosineAnnealingLR(eta_min=0). If
    # training.warmup_epochs > 0, switch to chemprop-style Noam:
    # LinearLR warmup from init_lr to lr (the peak), then CosineAnnealingLR
    # from lr to final_lr.
    warmup_epochs = int(cfg["training"].get("warmup_epochs", 0))
    init_lr       = float(cfg["training"].get("init_lr",  cfg["training"]["lr"]))
    final_lr      = float(cfg["training"].get("final_lr", 0.0))
    max_lr        = float(cfg["training"]["lr"])
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=max(init_lr / max_lr, 1e-12),
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, cfg["training"]["max_epochs"] - warmup_epochs),
            eta_min=final_lr,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, decay], milestones=[warmup_epochs],
        )
        logging.info(
            "LR schedule: noam-like — warmup (%d ep, %.1e -> %.1e) then cosine to %.1e over %d ep",
            warmup_epochs, init_lr, max_lr, final_lr,
            cfg["training"]["max_epochs"] - warmup_epochs,
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["training"]["max_epochs"], eta_min=final_lr,
        )
        logging.info(
            "LR schedule: cosine — %.1e -> %.1e over %d ep (no warmup)",
            max_lr, final_lr, cfg["training"]["max_epochs"],
        )

    # 5. Logger + early stopping. Checkpointing is inline below.
    logger = LoggerCollection([
        CSVLogger(run_dir / "logs" / "csv"),
        TensorBoardLogger(run_dir / "logs" / "tsb"),
    ])
    logger.log_hyperparams(cfg)
    early_stop = EarlyStoppingCallback(
        patience=cfg["training"]["patience"],
        delta=cfg["training"]["delta"],
        direction="min",
    )

    best_val = float("inf")    # tracked metric is monotone-min for both task types
    best_ckpt_path = run_dir / "best_epoch_ckpt.pth"
    use_swap_aug = cfg["training"]["swap_aug"]

    # Eval helpers bound once for brevity.
    eval_kwargs = {
        "loader":       loader,
        "collate_eval": backend["collate_eval"],
        "to_device":    backend["to_device"],
        "device":       device,
        "symmetrize":   True,
        "task_type":    task_type,
        "sigma_delta":  sigma_delta,
    }

    # 6. Train + per-epoch val. Headline metric for early-stopping and
    #    checkpoint selection is val_metric_key (R2_val/MAE for regression,
    #    R2_val/BCE for classification — both lower-is-better).
    last_epoch = 0
    for epoch in range(cfg["training"]["max_epochs"]):
        backend["set_train_mode"](loader)
        train_m = train_one_epoch(
            model, train_sampler, optimizer, criterion, device,
            use_swap_aug=use_swap_aug,
            to_device=backend["to_device"],
            grad_clip_max_norm=cfg["training"]["gradient_clip_max_norm"],
            task_type=task_type,
            sigma_delta=sigma_delta,
        )
        backend["set_eval_mode"](loader)
        R2_val_m = evaluate_pool(
            model, pools["R2_val"], regime_name="R2_val", **eval_kwargs,
        )
        R3_val_m = evaluate_pool(
            model, pools["R3_val"], regime_name="R3_val", **eval_kwargs,
        )
        metrics = {**train_m, **R2_val_m, **R3_val_m, "epoch": epoch}
        logger.log_metrics(metrics, step=epoch)
        if task_type == "regression":
            logging.info(
                "epoch %d  train/loss=%.4g  R2_val/MAE=%.4f  R3_val/MAE=%.4f",
                epoch, train_m["train/loss"],
                R2_val_m["R2_val/MAE"], R3_val_m["R3_val/MAE"],
            )
        else:
            logging.info(
                "epoch %d  train/loss=%.4g  R2_val/BCE=%.4f  R2_val/F1_dir=%.4f  "
                "R3_val/BCE=%.4f  R3_val/F1_dir=%.4f",
                epoch, train_m["train/loss"],
                R2_val_m["R2_val/BCE"], R2_val_m["R2_val/F1_directional"],
                R3_val_m["R3_val/BCE"], R3_val_m["R3_val/F1_directional"],
            )

        val_metric = R2_val_m[val_metric_key]
        if val_metric < best_val:
            best_val = val_metric
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "metrics": metrics,
                },
                best_ckpt_path,
            )
            logging.info("New best %s %.4f — checkpoint saved.", val_metric_key, val_metric)

        scheduler.step()
        early_stop.on_validation_end(epoch_idx=epoch, metric=val_metric)
        last_epoch = epoch
        if early_stop.early_stop:
            logging.info("Early stopping at epoch %d.", epoch)
            break

    # Test eval is NOT done here. Run scripts/main_eval_matched_molecular_pair_graph.py
    # against this run's saved best checkpoint to produce per-regime / per-zone /
    # confusion-matrix reports — same convention as the chemprop baseline pipeline.
    logging.info("Done. Best %s: %.4f", val_metric_key, best_val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Matched-molecular-pair graph siamese-F training",
    )
    parser.add_argument("--config", type=pathlib.Path, required=True)
    args = parser.parse_args()
    main(args.config)
