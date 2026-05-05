"""Config validators for training entrypoints.

Fast-fail on missing or invalid YAML keys before any training setup runs.
"""

from typing import Any


# Mirror of `_BACKBONE_REGISTRY` in src/matched_molecular_pair_graph_model.py.
# Kept inline (not imported) to avoid pulling torch / chemprop into validation.
_BACKBONE_KINDS = ("chemprop2d", "painn3d")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def validate_matched_molecular_pair_graph_config(cfg: Any) -> None:
    """Validate config for `scripts/main_train_matched_molecular_pair_graph.py`.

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


# ---------------------------------------------------------------------------
# Schema-block validators
# ---------------------------------------------------------------------------
def _validate_paths_common(p: dict) -> None:
    _require(p, "split_csv",       "paths", str)
    _require(p, "graph_pkl",       "paths", str)
    _require(p, "experiments_dir", "paths", str)
    # paths.load_checkpoint is optional (only present when resuming).


def _validate_paths_painn3d(p: dict) -> None:
    _require(p, "cache_pt", "paths", str)


def _validate_data_common(d: dict) -> None:
    split_k = _require(d, "split_k", "data", int)
    if not 0 <= split_k <= 9:
        raise ValueError(f"data.split_k must be in 0..9, got {split_k}")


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


def _validate_head(h: dict) -> None:
    _require(h, "hidden_dim", "head", int)
    _require(h, "dropout",    "head", (int, float))


def _validate_training(t: dict) -> None:
    _require(t, "seed",            "training", int)
    _require(t, "batch_size",      "training", int)
    _require(t, "lr",              "training", (int, float))
    _require(t, "weight_decay",    "training", (int, float))
    _require(t, "max_epochs",      "training", int)
    _require(t, "patience",        "training", int)
    _require(t, "delta",           "training", (int, float))
    _require(t, "swap_aug",        "training", bool)
    balance_by_zone = _require(t, "balance_by_zone", "training", bool)
    bs              = t["batch_size"]
    if balance_by_zone and bs % 2 != 0:
        raise ValueError(
            f"training.batch_size must be divisible by 2 when "
            f"training.balance_by_zone=True (sampler buckets are "
            f"directional vs HARD); got {bs}"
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
