"""Config validators for training entrypoints.

Fast-fail on missing or invalid YAML keys before any training setup runs.
"""

from typing import Any


# Mirror of `_BACKBONE_REGISTRY` in src/mmp_model.py.
# Kept inline (not imported) to avoid pulling torch / chemprop into validation.
_BACKBONE_KINDS = ("chemprop2d", "painn3d", "attentivefp", "gin_vn", "graphgps")

# Mirror of `_SP_MODEL_REGISTRY` in src/sp_models.py.
_SP_BACKBONE_KINDS = ("chemprop2d", "painn3d", "attentivefp", "gin_vn", "graphgps")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def validate_mmp_config(cfg: Any) -> None:
    """Validate config for `scripts/main_train_mmp.py`.

    Raises KeyError / TypeError / ValueError on the first problem found.

    Schema:
      paths:    split_csv, graph_pkl, experiments_dir [, cache_pt if painn3d]
      data:     split_k [, frame_envs, cutoff if painn3d]
      backbone: kind in {chemprop2d, painn3d} + matching per-kind block
      head:     hidden_dim, dropout
      training: seed, batch_size, lr, weight_decay, max_epochs, patience,
                delta, swap_aug, balance_by_zone
    """
    if not isinstance(cfg, dict):
        raise TypeError(f"Top-level config: expected mapping, got {type(cfg).__name__}")

    paths    = _require_mapping(cfg, "paths",    "config")
    data     = _require_mapping(cfg, "data",     "config")
    backbone = _require_mapping(cfg, "backbone", "config")
    head     = _require_mapping(cfg, "head",     "config")
    training = _require_mapping(cfg, "training", "config")

    kind = _require(backbone, "kind", "backbone", str)
    if kind not in _BACKBONE_KINDS:
        raise ValueError(
            f"backbone.kind must be one of {list(_BACKBONE_KINDS)}; got {kind!r}"
        )

    _validate_paths_common(paths)
    _validate_data_common(data)
    _validate_head(head)
    _validate_training(training)

    backbone_block = _require_mapping(backbone, kind, "backbone")
    if kind == "chemprop2d":
        _validate_chemprop2d(backbone_block)
    elif kind == "painn3d":
        _validate_painn3d(backbone_block)
        _validate_paths_painn3d(paths)
        _validate_data_painn3d(data)
    elif kind == "attentivefp":
        _validate_attentivefp(backbone_block)
    elif kind == "gin_vn":
        _validate_gin_vn(backbone_block)
    elif kind == "graphgps":
        _validate_graphgps(backbone_block)


def validate_sp_config(cfg: Any) -> None:
    """Validate config for `scripts/main_train_sp.py`.

    Schema:
      paths:    split_csv, experiments_dir
      data:     split_k
      backbone: kind in _SP_BACKBONE_KINDS + matching per-kind block
      training: seed, batch_size, target_col, warmup_epochs, init_lr,
                max_lr, final_lr, max_epochs, patience
    """
    if not isinstance(cfg, dict):
        raise TypeError(f"Top-level config: expected mapping, got {type(cfg).__name__}")

    paths    = _require_mapping(cfg, "paths",    "config")
    data     = _require_mapping(cfg, "data",     "config")
    backbone = _require_mapping(cfg, "backbone", "config")
    training = _require_mapping(cfg, "training", "config")

    kind = _require(backbone, "kind", "backbone", str)
    if kind not in _SP_BACKBONE_KINDS:
        raise ValueError(
            f"backbone.kind must be one of {list(_SP_BACKBONE_KINDS)}; got {kind!r}"
        )

    _require(paths, "split_csv",       "paths", str)
    _require(paths, "experiments_dir", "paths", str)

    split_k = _require(data, "split_k", "data", int)
    if not 0 <= split_k <= 9:
        raise ValueError(f"data.split_k must be in 0..9, got {split_k}")

    _validate_sp_training(training)

    backbone_block = _require_mapping(backbone, kind, "backbone")
    if kind == "chemprop2d":
        _validate_chemprop2d(backbone_block)
    elif kind == "attentivefp":
        _validate_attentivefp(backbone_block)
    elif kind == "gin_vn":
        _validate_gin_vn(backbone_block)
    elif kind == "graphgps":
        _validate_sp_graphgps(backbone_block)
    elif kind == "painn3d":
        _validate_painn3d(backbone_block)
        _validate_paths_painn3d(paths)
        _validate_data_painn3d(data)


def _validate_sp_training(t: dict) -> None:
    _require(t, "seed",          "training", int)
    _require(t, "batch_size",    "training", int)
    _require(t, "target_col",    "training", str)
    _require(t, "warmup_epochs", "training", int)
    _require(t, "init_lr",       "training", (int, float))
    _require(t, "max_lr",        "training", (int, float))
    _require(t, "final_lr",      "training", (int, float))
    _require(t, "max_epochs",    "training", int)
    _require(t, "patience",      "training", int)


# ---------------------------------------------------------------------------
# Schema-block validators
# ---------------------------------------------------------------------------
def _validate_paths_common(p: dict) -> None:
    _require(p, "split_csv",       "paths", str)
    _require(p, "experiments_dir", "paths", str)
    # paths.load_checkpoint is optional (only present when resuming).
    # paths.graph_pkl removed -- pair-graph PKL paths now live under
    #   data.sources.<src>.graph_pkl (multi-source loader).


def _validate_paths_painn3d(p: dict) -> None:
    _require(p, "cache_pt", "paths", str)


def _validate_data_common(d: dict) -> None:
    split_k = _require(d, "split_k", "data", int)
    if not 0 <= split_k <= 9:
        raise ValueError(f"data.split_k must be in 0..9, got {split_k}")
    sources = _require(d, "sources", "data", dict)
    if not sources:
        raise ValueError("data.sources must be a non-empty mapping")
    for name, cfg in sources.items():
        if not isinstance(cfg, dict):
            raise ValueError(
                f"data.sources[{name!r}] must be a mapping with keys "
                f"'graph_pkl' and 'pair_dist_cutoff'; got {type(cfg).__name__}"
            )
        if "graph_pkl" not in cfg or not isinstance(cfg["graph_pkl"], str):
            raise ValueError(
                f"data.sources[{name!r}].graph_pkl must be a string path"
            )
        if "pair_dist_cutoff" not in cfg or not isinstance(cfg["pair_dist_cutoff"], int):
            raise ValueError(
                f"data.sources[{name!r}].pair_dist_cutoff must be an int (1, 2, or 3)"
            )
        if cfg["pair_dist_cutoff"] not in (1, 2, 3):
            raise ValueError(
                f"data.sources[{name!r}].pair_dist_cutoff must be 1, 2, or 3; "
                f"got {cfg['pair_dist_cutoff']}"
            )


def _validate_data_painn3d(d: dict) -> None:
    frame_envs = _require(d, "frame_envs", "data", list)
    if not frame_envs:
        raise ValueError("data.frame_envs must be a non-empty list")
    for env in frame_envs:
        if env not in ("hexane", "water"):
            raise ValueError(
                f"data.frame_envs entries must be 'hexane' or 'water'; got {env!r}"
            )
    _require(d, "cutoff", "data", (int, float))


def _validate_chemprop2d(c: dict) -> None:
    _require(c, "hidden_dim", "backbone.chemprop2d", int)
    _require(c, "depth",      "backbone.chemprop2d", int)
    _require(c, "dropout",    "backbone.chemprop2d", (int, float))
    agg = _require(c, "aggregation", "backbone.chemprop2d", str)
    if agg not in ("mean", "sum", "norm"):
        raise ValueError(
            f"backbone.chemprop2d.aggregation must be one of 'mean' / 'sum' / 'norm'; "
            f"got {agg!r}"
        )
    _require(c, "batch_norm", "backbone.chemprop2d", bool)


def _validate_painn3d(c: dict) -> None:
    _require(c, "hidden_nf", "backbone.painn3d", int)
    _require(c, "n_layers",  "backbone.painn3d", int)
    _require(c, "n_rbf",     "backbone.painn3d", int)
    _require(c, "cutoff",    "backbone.painn3d", (int, float))


def _validate_attentivefp(c: dict) -> None:
    _require(c, "hidden_dim",    "backbone.attentivefp", int)
    _require(c, "num_layers",    "backbone.attentivefp", int)
    _require(c, "num_timesteps", "backbone.attentivefp", int)
    _require(c, "dropout",       "backbone.attentivefp", (int, float))


def _validate_gin_vn(c: dict) -> None:
    _require(c, "num_layers", "backbone.gin_vn", int)
    _require(c, "emb_dim",    "backbone.gin_vn", int)
    _require(c, "dropout",    "backbone.gin_vn", (int, float))
    pool = _require(c, "graph_pool", "backbone.gin_vn", str)
    if pool not in ("mean", "sum"):
        raise ValueError(
            f"backbone.gin_vn.graph_pool must be 'mean' or 'sum'; got {pool!r}"
        )


def _validate_graphgps(c: dict) -> None:
    hidden = _require(c, "hidden_dim",       "backbone.graphgps", int)
    _require(c, "num_layers",                "backbone.graphgps", int)
    heads  = _require(c, "attn_heads",       "backbone.graphgps", int)
    _require(c, "dropout",                   "backbone.graphgps", (int, float))
    walk   = _require(c, "rwse_walk_length", "backbone.graphgps", int)
    if walk <= 0:
        raise ValueError(
            f"backbone.graphgps.rwse_walk_length must be > 0; got {walk}"
        )
    if hidden % heads != 0:
        raise ValueError(
            f"backbone.graphgps.hidden_dim ({hidden}) must be divisible by "
            f"attn_heads ({heads})"
        )
    pool = _require(c, "graph_pool", "backbone.graphgps", str)
    if pool not in ("mean", "sum"):
        raise ValueError(
            f"backbone.graphgps.graph_pool must be 'mean' or 'sum'; got {pool!r}"
        )


# ---------------------------------------------------------------------------
# SP graphgps validator — separate from MMP graphgps because the SP class
# (src.sp_models.GraphGPSBaseline) uses a different hp signature:
# (channels, pe_dim, walk_length, num_layers, attn_heads, attn_dropout,
# graph_pool) — channels-includes-pe vs MMP's hidden_dim-plus-RWSE.
# ---------------------------------------------------------------------------
def _validate_sp_graphgps(c: dict) -> None:
    channels = _require(c, "channels",   "backbone.graphgps", int)
    pe_dim   = _require(c, "pe_dim",     "backbone.graphgps", int)
    walk     = _require(c, "walk_length","backbone.graphgps", int)
    _require(c, "num_layers",            "backbone.graphgps", int)
    heads    = _require(c, "attn_heads", "backbone.graphgps", int)
    _require(c, "attn_dropout",          "backbone.graphgps", (int, float))
    if pe_dim <= 0 or pe_dim >= channels:
        raise ValueError(
            f"backbone.graphgps.pe_dim must be in (0, channels); "
            f"got pe_dim={pe_dim}, channels={channels}"
        )
    if walk <= 0:
        raise ValueError(
            f"backbone.graphgps.walk_length must be > 0; got {walk}"
        )
    if channels % heads != 0:
        raise ValueError(
            f"backbone.graphgps.channels ({channels}) must be divisible by "
            f"attn_heads ({heads})"
        )
    pool = _require(c, "graph_pool", "backbone.graphgps", str)
    if pool not in ("mean", "sum"):
        raise ValueError(
            f"backbone.graphgps.graph_pool must be 'mean' or 'sum'; got {pool!r}"
        )


def _validate_head(h: dict) -> None:
    _require(h, "hidden_dim", "head", int)
    _require(h, "dropout",    "head", (int, float))
    # task_type defaults to regression when absent (backwards compatible)
    task_type = h.get("task_type", "regression")
    if task_type not in {"regression", "classification"}:
        raise ValueError(
            f"head.task_type must be 'regression' or 'classification'; got {task_type!r}"
        )
    if task_type == "classification":
        # sigma_delta calibrates Δ_meas -> P(POS) via Gaussian CDF; required for
        # soft-label generation. Default 0.336 corresponds to τ=0.43 at 90% CI.
        _require(h, "sigma_delta", "head", (int, float))
        if h["sigma_delta"] <= 0:
            raise ValueError(f"head.sigma_delta must be > 0; got {h['sigma_delta']}")


def _validate_training(t: dict) -> None:
    _require(t, "seed",            "training", int)
    _require(t, "batch_size",      "training", int)
    _require(t, "lr",              "training", (int, float))
    _require(t, "weight_decay",    "training", (int, float))
    _require(t, "max_epochs",      "training", int)
    _require(t, "patience",        "training", int)
    _require(t, "delta",           "training", (int, float))
    _require(t, "swap_aug",        "training", bool)
    _require(t, "gradient_clip_max_norm", "training", (int, float))
    # Optional LR-schedule fields (chemprop-style Noam: linear warmup + cosine
    # decay to a non-zero floor). When all three are absent or zero, the
    # train script falls back to plain CosineAnnealingLR(T_max=max_epochs).
    if "warmup_epochs" in t and not isinstance(t["warmup_epochs"], int):
        raise TypeError(f"training.warmup_epochs must be int; got {type(t['warmup_epochs']).__name__}")
    if "init_lr" in t and not isinstance(t["init_lr"], (int, float)):
        raise TypeError(f"training.init_lr must be number; got {type(t['init_lr']).__name__}")
    if "final_lr" in t and not isinstance(t["final_lr"], (int, float)):
        raise TypeError(f"training.final_lr must be number; got {type(t['final_lr']).__name__}")
    balance_by_zone = _require(t, "balance_by_zone", "training", bool)
    bs              = t["batch_size"]
    if balance_by_zone and bs % 2 != 0:
        raise ValueError(
            f"training.batch_size must be divisible by 2 when "
            f"training.balance_by_zone=True (sampler buckets are "
            f"directional vs HARD); got {bs}"
        )
    # Optional: training.sampler overrides balance_by_zone when set.
    if "sampler" in t:
        if not isinstance(t["sampler"], str):
            raise TypeError(
                f"training.sampler must be str; got {type(t['sampler']).__name__}"
            )
        if t["sampler"] not in ("node_uniform", "node_balanced_uniform"):
            raise ValueError(
                f"training.sampler={t['sampler']!r} not recognised; "
                f"supported: 'node_uniform', 'node_balanced_uniform' (or omit to use balance_by_zone)"
            )
        if t["sampler"] == "node_balanced_uniform":
            if "target_source" not in t or not isinstance(t["target_source"], str):
                raise ValueError(
                    "training.sampler='node_balanced_uniform' requires training.target_source (str)"
                )
    # training.version (str | int) is optional — auto-versioning falls back to
    # `get_next_version(experiments_dir)` if absent.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _require(cfg: dict, key: str, where: str, types) -> Any:
    if key not in cfg:
        raise KeyError(f"{where}: missing required key {key!r}")
    val = cfg[key]
    types_tuple = types if isinstance(types, tuple) else (types,)
    # bool is a subclass of int; reject bool when only int is expected.
    if int in types_tuple and bool not in types_tuple and isinstance(val, bool):
        raise TypeError(
            f"{where}.{key}: expected int (not bool), got bool"
        )
    if not isinstance(val, types_tuple):
        names = " or ".join(t.__name__ for t in types_tuple)
        raise TypeError(
            f"{where}.{key}: expected {names}, got {type(val).__name__}"
        )
    return val


def _require_mapping(cfg: dict, key: str, where: str) -> dict:
    if key not in cfg:
        raise KeyError(f"{where}: missing required key {key!r}")
    val = cfg[key]
    if not isinstance(val, dict):
        raise TypeError(
            f"{where}.{key}: expected mapping, got {type(val).__name__}"
        )
    return val
