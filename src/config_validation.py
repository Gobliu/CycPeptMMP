"""Config validators for training entrypoints.

Fast-fail on missing or invalid YAML keys before any training setup runs.
The old CycloFormer schema validator was dropped on the
matched-molecular-pair-graph branch; this file currently holds only the
schema for the new pipeline.
"""

from typing import Any


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def validate_matched_molecular_pair_graph_config(cfg: Any) -> None:
    """Validate config for `scripts/main_train_matched_molecular_pair_graph.py`.

    Raises KeyError / TypeError / ValueError on the first problem found.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f"Top-level config: expected mapping, got {type(cfg).__name__}")

    paths    = _require_mapping(cfg, "paths", "config")
    data     = _require_mapping(cfg, "data", "config")
    encoder  = _require_mapping(cfg, "encoder", "config")
    head     = _require_mapping(cfg, "head", "config")
    training = _require_mapping(cfg, "training", "config")

    _validate_paths(paths)
    _validate_data(data)
    _validate_encoder(encoder)
    _validate_head(head)
    _validate_training(training)


# ---------------------------------------------------------------------------
# Schema-block validators
# ---------------------------------------------------------------------------
def _validate_paths(p: dict) -> None:
    _require(p, "split_csv",       "paths", str)
    _require(p, "graph_pkl",       "paths", str)
    _require(p, "experiments_dir", "paths", str)
    # paths.load_checkpoint is optional (only present when resuming).


def _validate_data(d: dict) -> None:
    fold_k = _require(d, "fold_k", "data", int)
    if not 0 <= fold_k <= 9:
        raise ValueError(f"data.fold_k must be in 0..9, got {fold_k}")


def _validate_encoder(e: dict) -> None:
    _require(e, "hidden_dim", "encoder", int)
    _require(e, "depth",      "encoder", int)
    _require(e, "dropout",    "encoder", (int, float))
    agg = _require(e, "aggregation", "encoder", str)
    if agg not in ("mean", "sum", "norm"):
        raise ValueError(
            f"encoder.aggregation must be one of 'mean' / 'sum' / 'norm'; got {agg!r}"
        )
    _require(e, "batch_norm", "encoder", bool)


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
