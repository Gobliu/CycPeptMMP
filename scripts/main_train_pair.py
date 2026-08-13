"""Train pair graph siamese-F model (any registered backbone).

Predicts DeltaPAMPA between two peptides via:

    f_A = backbone(batch_A)               # shared per-peptide encoder
    f_B = backbone(batch_B)
    pred = head(f_A, f_B)                 # head.kind: concat | diff_mean_cos

Two loss modes, selected by ``loss.kind`` in the YAML:

  - ``mse`` (default): the (B, 1) head output is Delta_y; loss is
    swap-augmented MSE:
        0.5 * (MSE(head(f_A, f_B), +Delta) + MSE(head(f_B, f_A), -Delta))
    Requires noclip pair graphs. Early-stops on R2_val/MAE.

  - ``significance_bce``: the head output is a logit z; s = sigmoid(z) =
    P(A more permeable than B). Trained with the directional-significance
    loss (soft label t = Phi(Delta/se_diff), one-sided/censored for
    clamp-vs-interior edges) — see src/pair_significance_loss.py. Requires
    CLIP pair graphs + data.clamp_min_absdiff. Early-stops on R2_val/BCE
    (two-sided soft-label BCE over all kept val edges — see evaluate_pool_significance).

Backbone is selected by ``backbone.kind`` in the YAML and dispatched
through ``_BACKEND`` (see registry block below). Adding a new backbone =
write the model class + register an entry here. The shared train loop,
swap-aug logic, eval-by-regime, EarlyStopping, checkpointing are
backbone-agnostic.

Eval regimes (kelly_data_split.csv per-component splits + the
kelly_pair_graph.pkl edge list; see
docs/design/pair-architecture-and-sampling-design.md §6 for the regime
definitions and split rules):

    R1   both train             -> training pool, sampled for SGD (not reported)
    R2   one train + one held-out  -> headline lead-opt metric
    R3   both held-out          -> hardest-stress metric
    dropped (val/test cross)    -> unused

Run env: depends on ``backbone.kind``:
    chemprop2d -> conda activate chemprop  (chemprop 2.x + torch)
    painn3d    -> conda activate ensemformer  (no chemprop dependency)

Usage:
    python scripts/main_train_pair.py \\
        --config config/pair.yaml
"""

import argparse
import logging
import pathlib
import sys

import torch
import torch.nn.functional as F
import yaml
from torch import nn

# Anchor the repo root via __file__ — imports work from any cwd.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.three_d_loader import Loader3D
from src.pair_edge_sampler import PairEdgeSampler
from src.pair_model import PairModel
from src.config_validation import validate_config
from src.pair_significance_loss import (
    pair_significance_loss,
    soft_significance_label,
    combined_confidence,
)
from src.utils import seed_everything, get_next_version, print_parameters_count

import csv as _csv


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
#                                          (batch_combined, idx_A, idx_B, delta_y,
#                                           pampa_i, pampa_j)
#   collate_eval(loader, rows)          -> (batch_combined, idx_A, idx_B)
#                                          for a slice of edges (eval-side)
#   to_device(batch, device)            -> batch moved to device (chemprop's
#                                          BMG mutates in place; the 3D dict
#                                          returns a new dict)
#
# Adding a new backbone (e.g. another 2D or 3D variant): add the four helpers
# and a registry entry. No other changes to this file.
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
    from src.chemprop_loader import ChempropLoader
    return ChempropLoader(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        split_k=cfg["data"]["split_k"],
        sources=_resolve_sources(cfg, repo_root),
        clamp_min_absdiff=cfg["data"].get("clamp_min_absdiff"),
    )


def _build_loader_pyg(cfg: dict, repo_root: pathlib.Path):
    """PyG loader for attentivefp / gin_vn (no RWSE)."""
    from src.pyg_loader import PyGLoader
    return PyGLoader(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        split_k=cfg["data"]["split_k"],
        sources=_resolve_sources(cfg, repo_root),
        clamp_min_absdiff=cfg["data"].get("clamp_min_absdiff"),
    )


def _build_loader_graphgps(cfg: dict, repo_root: pathlib.Path):
    """PyG loader with RWSE precomputed per peptide (graphgps backbone)."""
    from src.pyg_loader import PyGLoader
    return PyGLoader(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        split_k=cfg["data"]["split_k"],
        sources=_resolve_sources(cfg, repo_root),
        rwse_walk_length=int(cfg["backbone"]["graphgps"]["rwse_walk_length"]),
        clamp_min_absdiff=cfg["data"].get("clamp_min_absdiff"),
    )


def _build_loader_painn3d(cfg: dict, repo_root: pathlib.Path):
    return Loader3D(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        split_k=cfg["data"]["split_k"],
        cache_pt=repo_root / cfg["paths"]["cache_pt"],
        frame_envs=cfg["data"]["frame_envs"],
        cutoff=cfg["data"]["cutoff"],
        frame_seed=cfg["training"]["seed"],
        sources=_resolve_sources(cfg, repo_root),
        clamp_min_absdiff=cfg["data"].get("clamp_min_absdiff"),
    )


def _build_train_sampler(loader, edges_R1, training_cfg: dict):
    """Single Pair edge sampler used by all backbones — featurization-agnostic.

    Hooks into ``loader.collate`` (chemprop BMG / PyG Batch / 3D dict, depending
    on the loader). The sampler builds 2*B-pid lists from R1 edges via
    node-uniform scheduling and calls collate to featurize.
    """
    return PairEdgeSampler(
        edges=edges_R1,
        collate_fn=loader.collate,
        batch_size=training_cfg["batch_size"],
        seed=training_cfg["seed"],
    )


def _collate_eval(loader, rows):
    """rows: DataFrame slice with id_i, id_j. Returns (batch, idx_A, idx_B).

    Pack A peptides at [0, n) then B peptides at [n, 2n) so the backbone runs
    once over 2n peptides; the head picks A vs B via idx_A / idx_B.
    """
    pids = (
        [int(p) for p in rows["id_i"]]
        + [int(p) for p in rows["id_j"]]
    )
    batch = loader.collate(pids)
    n = len(rows)
    return batch, torch.arange(0, n), torch.arange(n, 2 * n)


def _to_device_chemprop(batch, device):
    """chemprop BatchMolGraph.to() is in-place and returns None."""
    batch.to(device)
    return batch


def _to_device_pyg(batch, device):
    """PyG Batch.to() returns the moved batch."""
    return batch.to(device)


def _to_device_painn3d(batch: dict, device) -> dict:
    return {
        "h":               batch["h"].to(device),
        "x":               batch["x"].to(device),
        "edges":           [e.to(device) for e in batch["edges"]],
        "atom_to_peptide": batch["atom_to_peptide"].to(device),
        "n_peptides":      batch["n_peptides"],
    }


def _set_mode_noop(loader):
    pass


def _set_train_mode_painn3d(loader):
    loader.set_train_mode()


def _set_eval_mode_painn3d(loader):
    loader.set_eval_mode()


_BACKEND = {
    "chemprop2d": {
        "build_loader":        _build_loader_chemprop2d,
        "build_train_sampler": _build_train_sampler,
        "collate_eval":        _collate_eval,
        "to_device":           _to_device_chemprop,
        "set_train_mode":      _set_mode_noop,
        "set_eval_mode":       _set_mode_noop,
    },
    "attentivefp": {
        "build_loader":        _build_loader_pyg,
        "build_train_sampler": _build_train_sampler,
        "collate_eval":        _collate_eval,
        "to_device":           _to_device_pyg,
        "set_train_mode":      _set_mode_noop,
        "set_eval_mode":       _set_mode_noop,
    },
    # gin_vn shares the OGB-featurized PyG data path with attentivefp;
    # only the backbone class (built by `PairModel`) differs.
    "gin_vn": {
        "build_loader":        _build_loader_pyg,
        "build_train_sampler": _build_train_sampler,
        "collate_eval":        _collate_eval,
        "to_device":           _to_device_pyg,
        "set_train_mode":      _set_mode_noop,
        "set_eval_mode":       _set_mode_noop,
    },
    "painn3d": {
        "build_loader":        _build_loader_painn3d,
        "build_train_sampler": _build_train_sampler,
        "collate_eval":        _collate_eval,
        "to_device":           _to_device_painn3d,
        "set_train_mode":      _set_train_mode_painn3d,
        "set_eval_mode":       _set_eval_mode_painn3d,
    },
    # graphgps shares the OGB-featurized PyG data path with attentivefp;
    # only the loader differs (RWSE precompute) and the backbone class.
    "graphgps": {
        "build_loader":        _build_loader_graphgps,
        "build_train_sampler": _build_train_sampler,
        "collate_eval":        _collate_eval,
        "to_device":           _to_device_pyg,
        "set_train_mode":      _set_mode_noop,
        "set_eval_mode":       _set_mode_noop,
    },
}


# ---------------------------------------------------------------------------
# Config + run dir
# ---------------------------------------------------------------------------
def load_config(config_path: pathlib.Path) -> dict:
    """Load YAML, validate the schema, and enforce the graph/loss coupling.

    The clip/noclip requirement depends on ``loss.kind``:

      - ``mse`` (default): refuse clip pair graphs. Clipped-label edges pollute
        the Delta_y target (the difference of two censored measurements is
        meaningless), so every source's ``graph_pkl`` must be a
        ``*_noclip_pair_graph.pkl``.
      - ``significance_bce``: require CLIP pair graphs (the clamped/censored
        edges the loss exploits live only in the clip graphs; noclip drops
        them) and a non-null ``data.clamp_min_absdiff`` out-range filter.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)

    loss_kind = cfg.get("loss", {}).get("kind", "mse")
    if loss_kind not in ("mse", "significance_bce"):
        raise ValueError(
            "Pair training supports loss.kind in ('mse', 'significance_bce'); "
            f"got {loss_kind!r} (censored_mse is Single-only)."
        )
    if loss_kind == "significance_bce":
        _assert_clip_sources_for_significance(cfg["data"]["sources"])
        if cfg["data"].get("clamp_min_absdiff") is None:
            raise ValueError(
                "loss.kind == significance_bce requires a non-null "
                "data.clamp_min_absdiff (e.g. 0.21) to keep censored edges."
            )
    else:
        _assert_noclip_sources_for_pair(cfg["data"]["sources"])
    return cfg


def _assert_noclip_sources_for_pair(sources: dict) -> None:
    """Fast-fail if any source's graph_pkl is not a *_noclip_pair_graph.pkl."""
    bad = [
        f"  {name}: {cfg['graph_pkl']}"
        for name, cfg in sources.items()
        if "_noclip_pair_graph.pkl" not in cfg["graph_pkl"]
    ]
    if bad:
        raise ValueError(
            "Pair MSE training requires noclip pair graphs (clipped edges pollute "
            "the Delta_y target). The following data.sources entries do not "
            "match the *_noclip_pair_graph.pkl convention:\n"
            + "\n".join(bad)
        )


def _assert_clip_sources_for_significance(sources: dict) -> None:
    """Fast-fail if any source's graph_pkl is a noclip graph (significance_bce
    needs the clamped edges, which only the clip *_pair_graph.pkl carry)."""
    bad = [
        f"  {name}: {cfg['graph_pkl']}"
        for name, cfg in sources.items()
        if "_noclip_pair_graph.pkl" in cfg["graph_pkl"]
        or "_pair_graph.pkl" not in cfg["graph_pkl"]
    ]
    if bad:
        raise ValueError(
            "loss.kind == significance_bce requires CLIP pair graphs "
            "(*_pair_graph.pkl, NOT *_noclip_pair_graph.pkl); the censored edges "
            "the loss uses are absent from noclip graphs. Offending data.sources:\n"
            + "\n".join(bad)
        )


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
    model: PairModel,
    sampler,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    to_device,
    *,
    loss_mode: str,
    criterion: nn.Module | None,
    se_diff: float | None,
    label_eps: float | None,
) -> dict[str, float]:
    """One pass over R1 training-pool edges via ``sampler``.

    ``sampler`` yields ``(batch_combined, idx_A, idx_B, delta_y, pampa_i,
    pampa_j)`` per batch where ``delta_y`` is the raw measured pampa_diff. The
    backbone runs ONCE on the 2*B-peptide combined batch; the head runs on
    (f_A, f_B) and again on (f_B, f_A) for swap augmentation — no extra
    backbone pass.

    ``loss_mode``:
      - ``mse``:  head output = Delta_y; loss = 0.5 * (MSE(fwd, +Delta) +
                  MSE(swp, -Delta)). ``pampa_i/j`` unused. Reports train/MAE.
      - ``significance_bce``: head output = logit; loss = swap-augmented
                  directional-significance BCE (one-sided for clamp-vs-interior
                  edges), consuming ``pampa_i/j`` to locate clamped endpoints.
    """
    is_sig = loss_mode == "significance_bce"
    model.train()
    sum_loss, sum_abs_err, n_total = 0.0, 0.0, 0
    for batch_combined, idx_A, idx_B, delta_y, pampa_i, pampa_j in sampler:
        batch_combined = to_device(batch_combined, device)
        idx_A   = idx_A.to(device)
        idx_B   = idx_B.to(device)
        delta_y = delta_y.to(device)

        optimizer.zero_grad()
        features = model.backbone(batch_combined)      # (2*B, hidden)
        f_A      = features[idx_A]                     # (B, hidden)
        f_B      = features[idx_B]                     # (B, hidden)
        out_fwd = model.head(f_A, f_B).squeeze(-1)
        out_swp = model.head(f_B, f_A).squeeze(-1)
        if is_sig:
            pampa_i = pampa_i.to(device)
            pampa_j = pampa_j.to(device)
            loss = pair_significance_loss(
                out_fwd, out_swp, delta_y, pampa_i, pampa_j, se_diff, label_eps,
                assert_no_both_clamped=True,   # loader's clamp_min_absdiff filter guarantees this
            )
        else:
            loss = 0.5 * (criterion(out_fwd, delta_y) + criterion(out_swp, -delta_y))
        loss.backward()
        optimizer.step()

        bs = delta_y.size(0)
        sum_loss += loss.item() * bs
        if not is_sig:
            sum_abs_err += (out_fwd.detach() - delta_y).abs().sum().item()
        n_total += bs

    metrics = {"train/loss": sum_loss / n_total, "train/n": n_total}
    if not is_sig:
        metrics["train/MAE"] = sum_abs_err / n_total
    return metrics


# ---------------------------------------------------------------------------
# Eval step (one pool at a time; backbone-agnostic via collate_eval/to_device)
# ---------------------------------------------------------------------------
def evaluate_pool(
    model: PairModel,
    edges,                              # pd.DataFrame with id_i, id_j, pampa_diff
    *,
    loader,
    collate_eval,
    to_device,
    device: torch.device,
    symmetrize: bool,
    regime_name: str,
    batch_size: int = 256,
) -> dict[str, float]:
    """Run the model over ``edges`` and return regime-prefixed metrics.

    Returns ``{regime/n, regime/MAE, regime/RMSE}`` on raw Delta_y. With
    ``symmetrize=True`` the prediction is antisymmetrized:
    ``0.5 * (head(f_A, f_B) - head(f_B, f_A))``. Per-zone / per-type /
    classification breakdowns are computed offline by
    ``scripts/main_perf_pair.py`` from the predictions ``main_infer_pair.py``
    saves, so this in-training eval is intentionally minimal.
    """
    model.eval()
    edges = edges.reset_index(drop=True)
    if len(edges) == 0:
        # Empty regime pool (can happen when the held-out source is small
        # enough that e.g. R3_val has zero within-val pairs). Skip eval but
        # populate placeholder keys so downstream code that pulls e.g.
        # R3_val/MAE for logging doesn't KeyError.
        return {f"{regime_name}/n": 0,
                f"{regime_name}/MAE":  float("nan"),
                f"{regime_name}/RMSE": float("nan")}

    preds_chunks, truths_chunks = [], []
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
                pred = 0.5 * (pred - pred_swap)

            preds_chunks.append(pred.cpu())
            truths_chunks.append(delta_y.cpu())

    preds  = torch.cat(preds_chunks)
    truths = torch.cat(truths_chunks)
    abs_err = (preds - truths).abs()
    sq_err  = (preds - truths) ** 2
    return {
        f"{regime_name}/n":    int(len(preds)),
        f"{regime_name}/MAE":  abs_err.mean().item(),
        f"{regime_name}/RMSE": sq_err.mean().sqrt().item(),
    }


def evaluate_pool_significance(
    model: PairModel,
    edges,                              # DataFrame with id_i, id_j, pampa_diff, pampa_i, pampa_j
    *,
    loader,
    collate_eval,
    to_device,
    device: torch.device,
    se_diff: float,
    label_eps: float,
    regime_name: str,
    batch_size: int = 256,
) -> dict[str, float]:
    """Significance-mode eval over ``edges``. Early-stop metric = ``{regime}/BCE``.

    ``BCE`` is the **two-sided** swap-augmented soft-label BCE over ALL kept
    edges (in-range + clamp-vs-interior). It is intentionally two-sided even on
    clamp edges (unlike the one-sided *training* loss): after the
    clamp_min_absdiff filter every clamp edge has a near-saturated label
    (t ~ 0.95..0.98), so two-sided BCE toward it is a discriminative, un-gameable
    checkpoint signal, whereas the one-sided training residual is ~0 for any
    reasonable model and rewards extremeness (see the design discussion).

    Also reports directional accuracy (diagnostics, not used for selection):
      ``dir_acc``  over decisive edges (|Delta| > se_diff), and
      ``clamp_acc`` over the clamp-vs-interior subset — the out-range capability.
    Direction uses the order-symmetrized ``combined_confidence`` (P(i > j) > 0.5).
    """
    model.eval()
    edges = edges.reset_index(drop=True)
    if len(edges) == 0:
        return {f"{regime_name}/n": 0,
                f"{regime_name}/BCE":       float("nan"),
                f"{regime_name}/dir_acc":   float("nan"),
                f"{regime_name}/clamp_n":   0,
                f"{regime_name}/clamp_acc": float("nan")}

    bce_sum, n = 0.0, 0
    n_correct, n_decisive = 0, 0
    clamp_correct, clamp_n = 0, 0
    with torch.no_grad():
        for start in range(0, len(edges), batch_size):
            rows = edges.iloc[start:start + batch_size]
            batch_combined, idx_A, idx_B = collate_eval(loader, rows)
            batch_combined = to_device(batch_combined, device)
            idx_A = idx_A.to(device)
            idx_B = idx_B.to(device)
            delta_y = torch.tensor(rows["pampa_diff"].values, dtype=torch.float32, device=device)
            pampa_i = torch.tensor(rows["pampa_i"].values,    dtype=torch.float32, device=device)
            pampa_j = torch.tensor(rows["pampa_j"].values,    dtype=torch.float32, device=device)

            features = model.backbone(batch_combined)        # (2n, hidden)
            f_A = features[idx_A]
            f_B = features[idx_B]
            z_fwd = model.head(f_A, f_B).squeeze(-1)
            z_swp = model.head(f_B, f_A).squeeze(-1)

            # Two-sided swap-aug soft-label BCE (no censoring free-side).
            t = soft_significance_label(delta_y, se_diff, label_eps)
            bce = 0.5 * (
                F.binary_cross_entropy_with_logits(z_fwd, t,       reduction="none")
                + F.binary_cross_entropy_with_logits(z_swp, 1.0 - t, reduction="none")
            )
            bce_sum += bce.sum().item()
            n += bce.numel()

            # Directional accuracy via order-symmetrized confidence P(i > j).
            pred_pos = combined_confidence(z_fwd, z_swp) > 0.5
            true_pos = delta_y > 0
            decisive = delta_y.abs() > se_diff
            n_correct  += int((pred_pos[decisive] == true_pos[decisive]).sum().item())
            n_decisive += int(decisive.sum().item())

            clamp = (pampa_i.abs() == 1.0) ^ (pampa_j.abs() == 1.0)
            clamp_correct += int((pred_pos[clamp] == true_pos[clamp]).sum().item())
            clamp_n       += int(clamp.sum().item())

    return {
        f"{regime_name}/n":         n,
        f"{regime_name}/BCE":       bce_sum / n,
        f"{regime_name}/dir_acc":   (n_correct / n_decisive) if n_decisive else float("nan"),
        f"{regime_name}/clamp_n":   clamp_n,
        f"{regime_name}/clamp_acc": (clamp_correct / clamp_n) if clamp_n else float("nan"),
    }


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

    # 3. Model — backbone (registry-dispatched) + pair head (head.kind).
    device = torch.device("cuda")
    model = PairModel(
        backbone_cfg=cfg["backbone"],
        head_cfg=cfg["head"],
    ).to(device)
    print_parameters_count(model)

    # 4. Optim + loss + scheduler. AdamW with weight_decay=0 (identical to
    #    Adam, but kept on AdamW for future flexibility if non-zero wd ever
    #    becomes useful).
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["max_lr"],
        weight_decay=0.0,
    )
    loss_mode = cfg.get("loss", {}).get("kind", "mse")
    if loss_mode == "significance_bce":
        se_diff   = float(cfg["loss"]["se_diff"])
        label_eps = float(cfg["loss"]["label_eps"])
        criterion = None
        val_metric_key = "R2_val/BCE"
        logging.info(
            "loss=significance_bce (se_diff=%.3f, label_eps=%.3f, "
            "clamp_min_absdiff=%.3f), val_metric=%s",
            se_diff, label_eps, float(cfg["data"]["clamp_min_absdiff"]), val_metric_key,
        )
    else:
        se_diff = label_eps = None
        criterion = nn.MSELoss()
        val_metric_key = "R2_val/MAE"
        logging.info("loss=MSE on Delta_y, val_metric=%s", val_metric_key)
    # LR scheduler. Default = plain CosineAnnealingLR(eta_min=0). If
    # training.warmup_epochs > 0, switch to chemprop-style Noam:
    # LinearLR warmup from init_lr to max_lr (the peak), then CosineAnnealingLR
    # from max_lr to final_lr.
    #
    # `training.lr_cosine_epochs` (default = max_epochs) sets the cosine decay
    # HORIZON, decoupled from `max_epochs` (which is only the early-stop cap).
    # When lr_cosine_epochs < max_epochs, the cosine decays over lr_cosine_epochs
    # and the LR then HOLDS at final_lr for the remaining cap epochs (a
    # ConstantLR phase) — so raising the early-stop cap does NOT stretch or
    # revive the LR schedule. With the default (== max_epochs) the behavior is
    # identical to the plain warmup+cosine.
    warmup_epochs = int(cfg["training"].get("warmup_epochs", 0))
    init_lr       = float(cfg["training"].get("init_lr",  cfg["training"]["max_lr"]))
    final_lr      = float(cfg["training"].get("final_lr", 0.0))
    max_lr        = float(cfg["training"]["max_lr"])
    max_epochs    = int(cfg["training"]["max_epochs"])
    lr_cosine_epochs = int(cfg["training"].get("lr_cosine_epochs", max_epochs))
    hold = None
    if lr_cosine_epochs < max_epochs:
        # Constant final_lr for epochs [lr_cosine_epochs, max_epochs).
        hold = torch.optim.lr_scheduler.ConstantLR(
            optimizer, factor=max(final_lr / max_lr, 1e-12), total_iters=max_epochs,
        )
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=max(init_lr / max_lr, 1e-12),
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, lr_cosine_epochs - warmup_epochs),
            eta_min=final_lr,
        )
        if hold is not None:
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, decay, hold],
                milestones=[warmup_epochs, lr_cosine_epochs],
            )
            logging.info(
                "LR schedule: warmup (%d ep, %.1e -> %.1e), cosine to %.1e over %d ep, "
                "then HOLD %.1e to the %d-ep early-stop cap",
                warmup_epochs, init_lr, max_lr, final_lr,
                lr_cosine_epochs - warmup_epochs, final_lr, max_epochs,
            )
        else:
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, decay], milestones=[warmup_epochs],
            )
            logging.info(
                "LR schedule: noam-like — warmup (%d ep, %.1e -> %.1e) then cosine to %.1e over %d ep",
                warmup_epochs, init_lr, max_lr, final_lr, lr_cosine_epochs - warmup_epochs,
            )
    else:
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=lr_cosine_epochs, eta_min=final_lr,
        )
        if hold is not None:
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[decay, hold], milestones=[lr_cosine_epochs],
            )
            logging.info(
                "LR schedule: cosine %.1e -> %.1e over %d ep then HOLD %.1e to the %d-ep cap (no warmup)",
                max_lr, final_lr, lr_cosine_epochs, final_lr, max_epochs,
            )
        else:
            scheduler = decay
            logging.info(
                "LR schedule: cosine — %.1e -> %.1e over %d ep (no warmup)",
                max_lr, final_lr, lr_cosine_epochs,
            )

    # 5. CSV metrics + inline early stopping. (TensorBoard removed; analysis
    # downstream reads training_log.csv via pandas, same as the Single pipeline.)
    csv_path = run_dir / "training_log.csv"
    csv_fieldnames: list[str] | None = None  # determined from the first row.

    def _log_metrics_csv(metrics: dict, epoch: int) -> None:
        nonlocal csv_fieldnames
        row = {**{k: float(v) if hasattr(v, "__float__") else v
                  for k, v in metrics.items()},
               "epoch": int(epoch)}
        if csv_fieldnames is None:
            csv_fieldnames = ["epoch"] + sorted(k for k in row if k != "epoch")
            with csv_path.open("w", newline="") as f:
                _csv.DictWriter(f, fieldnames=csv_fieldnames).writeheader()
        with csv_path.open("a", newline="") as f:
            _csv.DictWriter(
                f, fieldnames=csv_fieldnames, extrasaction="ignore",
            ).writerow(row)

    patience      = cfg["training"]["patience"]
    best_val      = float("inf")
    epochs_since_best = 0
    best_ckpt_path = run_dir / "best_epoch_ckpt.pth"

    # Eval helpers bound once for brevity. Dispatched by loss mode: MSE mode
    # reports Delta_y MAE/RMSE (symmetrized); significance mode reports the
    # two-sided soft-label BCE + directional accuracy.
    if loss_mode == "significance_bce":
        eval_fn = evaluate_pool_significance
        eval_kwargs = {
            "loader":       loader,
            "collate_eval": backend["collate_eval"],
            "to_device":    backend["to_device"],
            "device":       device,
            "se_diff":      se_diff,
            "label_eps":    label_eps,
        }
    else:
        eval_fn = evaluate_pool
        eval_kwargs = {
            "loader":       loader,
            "collate_eval": backend["collate_eval"],
            "to_device":    backend["to_device"],
            "device":       device,
            "symmetrize":   True,
        }

    # 6. Train + per-epoch val. Headline metric for early-stopping and
    #    checkpoint selection is R2_val/MAE (lower-is-better).
    last_epoch = 0
    for epoch in range(cfg["training"]["max_epochs"]):
        backend["set_train_mode"](loader)
        train_m = train_one_epoch(
            model, train_sampler, optimizer, device,
            to_device=backend["to_device"],
            loss_mode=loss_mode, criterion=criterion,
            se_diff=se_diff, label_eps=label_eps,
        )
        backend["set_eval_mode"](loader)
        R2_val_m = eval_fn(
            model, pools["R2_val"], regime_name="R2_val", **eval_kwargs,
        )
        R3_val_m = eval_fn(
            model, pools["R3_val"], regime_name="R3_val", **eval_kwargs,
        )
        metrics = {**train_m, **R2_val_m, **R3_val_m, "epoch": epoch}
        _log_metrics_csv(metrics, epoch)
        r3_metric_key = val_metric_key.replace("R2_val", "R3_val")
        msg = (
            f"epoch {epoch}  train/loss={train_m['train/loss']:.4g}  "
            f"{val_metric_key}={R2_val_m[val_metric_key]:.4f}  "
            f"{r3_metric_key}={R3_val_m[r3_metric_key]:.4f}"
        )
        if loss_mode == "significance_bce":
            msg += f"  R2_val/clamp_acc={R2_val_m['R2_val/clamp_acc']:.3f}"
        logging.info(msg)

        val_metric = R2_val_m[val_metric_key]
        if val_metric < best_val:
            best_val = val_metric
            epochs_since_best = 0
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
        else:
            epochs_since_best += 1

        scheduler.step()
        last_epoch = epoch
        if epochs_since_best >= patience:
            logging.info("Early stopping at epoch %d (%d epochs without improvement).",
                         epoch, patience)
            break

    # Test eval is NOT done here. Run scripts/main_eval_pair.py
    # against this run's saved best checkpoint to produce per-regime / per-zone /
    # confusion-matrix reports — same convention as the chemprop baseline pipeline.
    logging.info("Done. Best %s: %.4f", val_metric_key, best_val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pair graph siamese-F training",
    )
    parser.add_argument("--config", type=pathlib.Path, required=True)
    args = parser.parse_args()
    main(args.config)
