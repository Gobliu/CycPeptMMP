"""Config validator for training entrypoints.

Fast-fail on missing or invalid YAML keys before any training setup runs.
Same validator covers both Pair and Single — the YAML schema is identical
across modes (the mode is selected by which train script you invoke,
not by the config).
"""

from typing import Any


# Mirror of `_BACKBONE_REGISTRY` in src/networks/backbones.py.
# Kept inline (not imported) to avoid pulling torch / chemprop into validation.
_BACKBONE_KINDS = ("chemprop2d", "attentivefp", "gin_vn", "graphgps", "pna")

# Pair-head parameterizations; mirrors _PAIR_HEAD_REGISTRY in src/pair_model.py.
# Single mode has one head (ScalarHead) and ignores this key.
_HEAD_KINDS = ("concat", "diff_mean_cos", "concat_hadamard", "concat_diff_hadamard")

# Pair training samplers, mirroring build_train_loader in
# scripts/main_train_pair.py. Single mode ignores this key.
_PAIR_SAMPLINGS = ("graph_edges", "all_pairs", "edge_uniform")

# Loss kinds, mirroring the registries in src/loss/__init__.py.
# `mse` was removed — censored_mse subsumes it (see _validate_loss).
# `significance_bce` was retired to archive/ — see that README.
_LOSS_KINDS = ("censored_mse",)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def validate_config(cfg: Any) -> None:
    """Validate config for `scripts/main_train_{pair,single}.py`.

    Raises KeyError / TypeError / ValueError on the first problem found.

    Schema:
      paths:    split_csv, experiments_dir
      data:     split_k, sources
      backbone: kind in _BACKBONE_KINDS + matching per-kind block
      head:     kind in _HEAD_KINDS, dropout
      training: seed, batch_size, warmup_epochs, init_lr, max_lr,
                final_lr, lr_cosine_epochs, max_epochs, patience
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
    elif kind == "attentivefp":
        _validate_attentivefp(backbone_block)
    elif kind == "gin_vn":
        _validate_gin_vn(backbone_block)
    elif kind == "graphgps":
        _validate_graphgps(backbone_block)
    elif kind == "pna":
        _validate_pna(backbone_block)


# ---------------------------------------------------------------------------
# Schema-block validators
# ---------------------------------------------------------------------------
def _validate_paths_common(p: dict) -> None:
    _require(p, "split_csv",       "paths", str)
    _require(p, "experiments_dir", "paths", str)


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
                f"data.sources[{name!r}].pair_dist_cutoff must be an int in 1..10"
            )
        if cfg["pair_dist_cutoff"] not in range(1, 11):
            raise ValueError(
                f"data.sources[{name!r}].pair_dist_cutoff must be in 1..10; "
                f"got {cfg['pair_dist_cutoff']}"
            )
    # Optional held-out library (leave-one-source-out). null/absent == off.
    if d.get("held_out_source") is not None and not isinstance(d["held_out_source"], str):
        raise ValueError(
            f"data.held_out_source must be a Source string or null; got {d['held_out_source']!r}"
        )

    # Optional Pair training sampler. null/absent == graph_edges.
    if d.get("pair_sampling") is not None and d["pair_sampling"] not in _PAIR_SAMPLINGS:
        raise ValueError(
            f"data.pair_sampling must be one of {list(_PAIR_SAMPLINGS)} or null; "
            f"got {d['pair_sampling']!r}"
        )

    # Optional out-range edge filter for Pair training. null/absent == off.
    if d.get("clamp_min_absdiff") is not None:
        v = d["clamp_min_absdiff"]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
            raise ValueError(
                f"data.clamp_min_absdiff must be a positive number or null; got {v!r}"
            )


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


def _validate_pna(c: dict) -> None:
    _require(c, "num_layers", "backbone.pna", int)
    emb_dim = _require(c, "emb_dim", "backbone.pna", int)
    towers  = _require(c, "towers",  "backbone.pna", int)
    _require(c, "dropout",    "backbone.pna", (int, float))
    if emb_dim % towers != 0:
        raise ValueError(
            f"backbone.pna.emb_dim ({emb_dim}) must be divisible by "
            f"towers ({towers})"
        )
    pool = _require(c, "graph_pool", "backbone.pna", str)
    if pool not in ("mean", "sum"):
        raise ValueError(
            f"backbone.pna.graph_pool must be 'mean' or 'sum'; got {pool!r}"
        )
    # The training-set atom-degree histogram. run_sweep.py fills this in per
    # split from data/pna_degree_histogram.json, so a config that reaches
    # training without it was hand-written and would otherwise silently train
    # on whatever default PNAConv fell back to.
    deg = _require(c, "deg", "backbone.pna", list)
    if len(deg) < 2 or not all(isinstance(n, int) and n >= 0 for n in deg):
        raise ValueError(
            f"backbone.pna.deg must be a degree histogram of >= 2 non-negative "
            f"ints; got {deg!r}"
        )
    if sum(deg) <= 0:
        raise ValueError(f"backbone.pna.deg counts must sum to > 0; got {deg!r}")


def _validate_loss(l: dict) -> None:
    kind = _require(l, "kind", "loss", str)
    if kind == "mse":
        raise ValueError(
            "loss.kind 'mse' was removed. Use 'censored_mse', which treats the "
            "PAMPA_norm clip bounds as one-sided constraints and is identical "
            "to plain MSE whenever nothing is censored. "
            "Saved run configs from before the change were migrated; if you "
            "are reading an old one from elsewhere, change kind to censored_mse."
        )
    if kind not in _LOSS_KINDS:
        raise ValueError(
            f"loss.kind must be one of {list(_LOSS_KINDS)}; got {kind!r} "
            "(censored_mse serves both Single and Pair; significance_bce was "
            "retired to archive/)"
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
        # `leaky_alpha` used to be read as a silent synonym for `alpha` by the
        # objectives while only `alpha` was validated here. The fallback is
        # gone; reject the key rather than ignoring a config that means to set
        # the leak weight and now silently gets 0.
        if "leaky_alpha" in l:
            raise ValueError(
                "loss.leaky_alpha was removed; rename it to loss.alpha."
            )


def _validate_head(h: dict) -> None:
    # Head width is derived unless configured: Single uses 4 * feature width
    # (src/single_model.py::ScalarHead), Pair uses the head's own input width
    # (src/pair_model.py). `hidden_dim`, when present, overrides it in both
    # modes; the readout width sweeps run through this key. Absent == derived.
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
    # Learning-rate bounds. max_lr is the peak the optimizer is built with and
    # the reference the warmup and hold phases scale from, so it must be > 0.
    # init_lr (warmup start) and final_lr (cosine floor) may be 0 but not
    # above the peak: the warmup would then cool down and the cosine climb.
    if t["max_lr"] <= 0:
        raise ValueError(f"training.max_lr must be > 0; got {t['max_lr']}")
    for key in ("init_lr", "final_lr"):
        if not 0 <= t[key] <= t["max_lr"]:
            raise ValueError(
                f"training.{key} must be in 0..max_lr ({t['max_lr']}); got {t[key]}"
            )
    # Optional: validation batch size, independent of batch_size. Absent => 256.
    # Lower it when validation runs out of GPU memory; Pair mode featurizes 2x
    # this many graphs per eval batch. Metrics are batch-size invariant.
    if "eval_batch_size" in t:
        ebs = _require(t, "eval_batch_size", "training", int)
        if ebs <= 0:
            raise ValueError(f"training.eval_batch_size must be > 0; got {ebs}")
    # LR cosine decay horizon, decoupled from max_epochs (the early-stop cap):
    # cosine over lr_cosine_epochs, then hold final_lr to the cap. Required, with
    # no fallback to max_epochs, so a config that forgot it fails here instead of
    # silently running a different schedule. Must be a positive int <= max_epochs.
    lce = _require(t, "lr_cosine_epochs", "training", int)
    if lce <= 0 or lce > t["max_epochs"]:
        raise ValueError(
            f"training.lr_cosine_epochs must be in 1..max_epochs ({t['max_epochs']}); got {lce}"
        )
    # The cosine phase must get at least one epoch after warmup, or the
    # schedule degenerates silently (a "cosine over -1 epochs").
    if t["warmup_epochs"] < 0 or t["warmup_epochs"] >= lce:
        raise ValueError(
            f"training.warmup_epochs ({t['warmup_epochs']}) must be in 0..{lce - 1} "
            f"so the cosine phase (over lr_cosine_epochs) keeps at least one epoch"
        )
    # Optional: pin the run directory index; 0 is a valid choice. Absent => the
    # next free run_<n> under paths.experiments_dir.
    if "version" in t:
        version = _require(t, "version", "training", int)
        if version < 0:
            raise ValueError(f"training.version must be >= 0; got {version}")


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
