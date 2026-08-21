"""Config validator for training entrypoints.

Fast-fail on missing or invalid YAML keys before any training setup runs.
Same validator covers both Pair and Single — the YAML schema is identical
across modes (the mode is selected by which train script you invoke,
not by the config).
"""

from typing import Any


# Mirror of `_BACKBONE_REGISTRY` in src/networks/backbones.py.
# Kept inline (not imported) to avoid pulling torch / chemprop into validation.
_BACKBONE_KINDS = ("chemprop2d", "painn3d", "attentivefp", "gin_vn", "graphgps")

# Pair-head parameterizations; mirrors _PAIR_HEAD_REGISTRY in src/pair_model.py.
# Single mode has one head (ScalarHead) and ignores this key.
_HEAD_KINDS = ("concat", "diff_mean_cos", "concat_hadamard", "concat_diff_hadamard")

# Loss kinds. `censored_mse` is valid in both modes; `significance_bce` is
# Pair-only and mirrors _PAIR_OBJECTIVE_REGISTRY in src/pair_objective.py.
# The former `mse` was removed — censored_mse subsumes it (see _validate_loss).
_LOSS_KINDS = ("censored_mse", "significance_bce")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def validate_config(cfg: Any) -> None:
    """Validate config for `scripts/main_train_{pair,single}.py`.

    Raises KeyError / TypeError / ValueError on the first problem found.

    Schema:
      paths:    split_csv, experiments_dir [, cache_pt if painn3d]
      data:     split_k, sources [, frame_envs, cutoff if painn3d]
      backbone: kind in _BACKBONE_KINDS + matching per-kind block
      head:     kind in _HEAD_KINDS, dropout
      training: seed, batch_size, warmup_epochs, init_lr, max_lr,
                final_lr, max_epochs, patience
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

    # `loss` is optional for backward compat (absent == plain MSE, the prior
    # behavior); validated strictly when present. The Single trainer requires
    # it explicitly. Pair ignores it (always swap-augmented MSE on Delta_y).
    if "loss" in cfg:
        _validate_loss(_require_mapping(cfg, "loss", "config"))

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


# ---------------------------------------------------------------------------
# Schema-block validators
# ---------------------------------------------------------------------------
def _validate_paths_common(p: dict) -> None:
    _require(p, "split_csv",       "paths", str)
    _require(p, "experiments_dir", "paths", str)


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
    # Optional out-range edge filter (Pair significance_bce). null/absent == off.
    if d.get("clamp_min_absdiff") is not None:
        v = d["clamp_min_absdiff"]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
            raise ValueError(
                f"data.clamp_min_absdiff must be a positive number or null; got {v!r}"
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


def _validate_loss(l: dict) -> None:
    kind = _require(l, "kind", "loss", str)
    if kind == "mse":
        raise ValueError(
            "loss.kind 'mse' was removed. Use 'censored_mse', which treats the "
            "PAMPA_norm clip bounds as one-sided constraints and is identical "
            "to plain MSE whenever nothing is censored (any noclip pool). "
            "Saved run configs from before the change were migrated; if you "
            "are reading an old one from elsewhere, change kind to censored_mse."
        )
    if kind not in _LOSS_KINDS:
        raise ValueError(
            f"loss.kind must be one of {list(_LOSS_KINDS)}; got {kind!r} "
            "(censored_mse is Single+Pair, significance_bce is Pair-only)"
        )
    if kind == "censored_mse":
        lo = float(l.get("censor_lo", -1.0))
        hi = float(l.get("censor_hi", 1.0))
        if lo >= hi:
            raise ValueError(
                f"loss.censor_lo ({lo}) must be < loss.censor_hi ({hi})"
            )
        alpha = float(l.get("alpha", 0.0))
        if alpha < 0.0:
            raise ValueError(f"loss.alpha must be >= 0; got {alpha}")
    if kind == "significance_bce":
        se = _require(l, "se_diff", "loss", (int, float))
        if se <= 0:
            raise ValueError(f"loss.se_diff must be > 0; got {se}")
        eps = _require(l, "label_eps", "loss", (int, float))
        if not 0.0 < eps < 0.5:
            raise ValueError(f"loss.label_eps must be in (0, 0.5); got {eps}")


def _validate_head(h: dict) -> None:
    # Head width is normally derived (h = 2 * in_dim) rather than configured
    # — see src/pair_model.py::_three_linear_mlp and src/single_model.py::
    # ScalarHead. `hidden_dim` is an optional SINGLE-only override, added for
    # the capacity-matched Single baseline; Pair ignores it. Absent == derived.
    # `task_type` removed: both Pair/Single are regression-only (MSE on Delta_y / y).
    _require(h, "dropout", "head", (int, float))
    if "hidden_dim" in h:
        hd = h["hidden_dim"]
        if not isinstance(hd, int) or isinstance(hd, bool) or hd <= 0:
            raise ValueError(
                f"head.hidden_dim must be a positive int when present; got {hd!r}"
            )
    kind = h.get("kind")
    if kind is not None and kind not in _HEAD_KINDS:
        raise ValueError(f"head.kind must be one of {list(_HEAD_KINDS)}; got {kind!r}")


def _validate_training(t: dict) -> None:
    _require(t, "seed",          "training", int)
    _require(t, "batch_size",    "training", int)
    _require(t, "warmup_epochs", "training", int)
    _require(t, "init_lr",       "training", (int, float))
    _require(t, "max_lr",        "training", (int, float))
    _require(t, "final_lr",      "training", (int, float))
    _require(t, "max_epochs",    "training", int)
    _require(t, "patience",      "training", int)
    if "balance_censored_sides" in t:
        _require(t, "balance_censored_sides", "training", bool)
    # Optional: LR cosine decay horizon, decoupled from max_epochs (the early-stop
    # cap). Absent => equals max_epochs (plain warmup+cosine). When present it must
    # be a positive int <= max_epochs (cosine over lr_cosine_epochs, then hold
    # final_lr to the cap).
    if "lr_cosine_epochs" in t:
        lce = _require(t, "lr_cosine_epochs", "training", int)
        if lce <= 0 or lce > t["max_epochs"]:
            raise ValueError(
                f"training.lr_cosine_epochs must be in 1..max_epochs ({t['max_epochs']}); got {lce}"
            )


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
