"""Config validation for training entrypoints.

Fail fast on ambiguous or invalid YAML values before any training setup runs.
"""


def validate_training_config(config: dict) -> None:
    """Validate the training config schema and value ranges."""
    _require_mapping(config, "config", "Top-level config")

    paths_cfg = _require_mapping(config, "paths", "config")
    data_cfg = _require_mapping(config, "data", "config")
    gnn_cfg = _require_mapping(config, "gnn", "config")
    tf_cfg = _require_mapping(config, "conformer_transformer", "config")
    head_cfg = _require_mapping(config, "head", "config")
    training_cfg = _require_mapping(config, "training", "config")

    _validate_paths(paths_cfg)
    _validate_data(data_cfg)
    _validate_gnn(gnn_cfg)
    _validate_conformer_transformer(tf_cfg)
    _validate_head(head_cfg)
    _validate_training(training_cfg)

    if data_cfg["rep_frame_only"] and gnn_cfg["mode"] == "standalone":
        if _n_envs(data_cfg["env"]) != 1:
            raise ValueError(
                "rep_frame_only=True with standalone mode requires exactly 1 env "
                f"(1 frame per peptide), got env={data_cfg['env']}."
            )


def _validate_paths(paths_cfg: dict) -> None:
    _require_string(paths_cfg, "csv_path", "config['paths']")
    _require_string(paths_cfg, "log_dir", "config['paths']")
    _require_optional_string(paths_cfg, "load_checkpoint", "config['paths']")
    _require_optional_string(paths_cfg, "cache_file", "config['paths']")
    _require_optional_string(paths_cfg, "traj_dir", "config['paths']")
    if "pretrained_checkpoint" in paths_cfg:
        _require_optional_string(paths_cfg, "pretrained_checkpoint", "config['paths']")
    if not paths_cfg.get("cache_file") and not paths_cfg.get("traj_dir"):
        raise ValueError(
            "config['paths'] must provide either 'cache_file' or 'traj_dir'."
        )
    if paths_cfg.get("load_checkpoint") and paths_cfg.get("pretrained_checkpoint"):
        raise ValueError(
            "config['paths']: set only one of 'load_checkpoint' (full resume) "
            "or 'pretrained_checkpoint' (backbone warm-start), not both."
        )


def _validate_data(data_cfg: dict) -> None:
    _require_string(data_cfg, "target_col", "config['data']")
    _require_string_or_string_list(data_cfg, "env", "config['data']")
    _require_bool(data_cfg, "rep_frame_only", "config['data']")
    has_legacy = "n_conformers" in data_cfg and data_cfg["n_conformers"] is not None
    has_total = "total_conformers" in data_cfg and data_cfg["total_conformers"] is not None
    has_per_env = "conformers_per_env" in data_cfg and data_cfg["conformers_per_env"] is not None

    if has_legacy:
        _require_optional_positive_int(data_cfg, "n_conformers", "config['data']")
    if has_total:
        _require_int(data_cfg, "total_conformers", "config['data']", minimum=1)
    if has_per_env:
        _require_int(data_cfg, "conformers_per_env", "config['data']", minimum=1)

    if not data_cfg["rep_frame_only"]:
        if has_legacy and has_total and data_cfg["total_conformers"] != data_cfg["n_conformers"] * _n_envs(data_cfg["env"]):
            raise ValueError(
                "config['data']['total_conformers'] must equal "
                "config['data']['n_conformers'] * n_envs."
            )
        if has_legacy and has_per_env and data_cfg["conformers_per_env"] != data_cfg["n_conformers"]:
            raise ValueError(
                "config['data']['conformers_per_env'] must match config['data']['n_conformers'] "
                "when both are provided."
            )
        if not has_legacy:
            if has_total != has_per_env:
                raise ValueError(
                    "config['data'] must provide both total_conformers and conformers_per_env together."
                )
            if not has_total:
                raise KeyError(
                    "config['data'] must define either legacy n_conformers or both "
                    "total_conformers and conformers_per_env when rep_frame_only is false."
                )
        if has_total and has_per_env:
            expected_total = data_cfg["conformers_per_env"] * _n_envs(data_cfg["env"])
            if data_cfg["total_conformers"] != expected_total:
                raise ValueError(
                    f"config['data']['total_conformers'] must equal "
                    f"config['data']['conformers_per_env'] * n_envs ({expected_total})."
                )
    elif has_total != has_per_env:
        raise ValueError(
            "config['data'] must provide total_conformers and conformers_per_env together."
        )

    # split can be int, string (e.g. "wuxi"), or a non-empty list of int/string.
    split_val = data_cfg["split"]
    if isinstance(split_val, list):
        if not split_val:
            raise ValueError("config['data']['split'] is an empty list.")
        for i, s in enumerate(split_val):
            if isinstance(s, bool) or not isinstance(s, (int, str)):
                raise TypeError(
                    f"config['data']['split'][{i}] must be int or str, "
                    f"got {s!r} ({type(s).__name__})."
                )
            if isinstance(s, int) and s < 0:
                raise ValueError(
                    f"config['data']['split'][{i}] must be >= 0, got {s!r}."
                )
    else:
        _require_int_or_string(data_cfg, "split", "config['data']")
    _require_int(data_cfg, "batch_size", "config['data']", minimum=1)
    _require_int(data_cfg, "num_workers", "config['data']", minimum=0)
    _require_int(data_cfg, "seed", "config['data']", minimum=0)
    if "balanced_sampling" in data_cfg and data_cfg["balanced_sampling"] not in (None, "none"):
        _require_choice(
            data_cfg, "balanced_sampling", "config['data']", ("none", "sqrt", "inverse"),
        )
        _require_string(data_cfg, "bin_counts_file", "config['data']")


def _n_envs(env_value) -> int:
    if isinstance(env_value, list):
        return len(env_value)
    return 1


def _validate_gnn(gnn_cfg: dict) -> None:
    _require_choice(gnn_cfg, "type", "config['gnn']", ("egnn", "cpmp", "se3t", "painn", "gemnet", "dimenet"))
    _require_choice(gnn_cfg, "mode", "config['gnn']", ("ensemble", "standalone"))
    _require_bool(gnn_cfg, "use_bond_type", "config['gnn']")

    gnn_type = gnn_cfg["type"]
    backbone_cfg = _require_mapping(gnn_cfg, gnn_type, "config['gnn']")

    if gnn_type == "egnn":
        _require_int(backbone_cfg, "hidden_nf", "config['gnn']['egnn']", minimum=1)
        _require_int(backbone_cfg, "n_layers", "config['gnn']['egnn']", minimum=1)
        _require_bool(backbone_cfg, "attention", "config['gnn']['egnn']")
        _require_bool(backbone_cfg, "normalize", "config['gnn']['egnn']")
    elif gnn_type == "cpmp":
        _require_int(backbone_cfg, "d_model", "config['gnn']['cpmp']", minimum=1)
        _require_int(backbone_cfg, "N", "config['gnn']['cpmp']", minimum=1)
        _require_int(backbone_cfg, "h", "config['gnn']['cpmp']", minimum=1)
        _require_int(backbone_cfg, "N_dense", "config['gnn']['cpmp']", minimum=1)
        _require_probability(backbone_cfg, "dropout", "config['gnn']['cpmp']")
        _require_nonnegative_number(backbone_cfg, "lambda_attention", "config['gnn']['cpmp']")
        _require_nonnegative_number(backbone_cfg, "lambda_distance", "config['gnn']['cpmp']")
        _require_choice(
            backbone_cfg,
            "distance_matrix_kernel",
            "config['gnn']['cpmp']",
            ("softmax", "exp"),
        )
        _require_bool(backbone_cfg, "one_hot_formal_charge", "config['gnn']['cpmp']")
    elif gnn_type == "painn":
        _require_int(backbone_cfg, "hidden_nf", "config['gnn']['painn']", minimum=1)
        _require_int(backbone_cfg, "n_layers", "config['gnn']['painn']", minimum=1)
        _require_int(backbone_cfg, "n_rbf", "config['gnn']['painn']", minimum=1)
        _require_positive_number(backbone_cfg, "cutoff", "config['gnn']['painn']")
    elif gnn_type == "gemnet":
        _require_int(backbone_cfg, "emb_size_atom", "config['gnn']['gemnet']", minimum=1)
        _require_int(backbone_cfg, "num_blocks", "config['gnn']['gemnet']", minimum=1)
        _require_int(backbone_cfg, "num_spherical", "config['gnn']['gemnet']", minimum=1)
        _require_int(backbone_cfg, "num_radial", "config['gnn']['gemnet']", minimum=1)
        _require_positive_number(backbone_cfg, "cutoff", "config['gnn']['gemnet']")
    elif gnn_type == "dimenet":
        _require_int(backbone_cfg, "hidden_channels", "config['gnn']['dimenet']", minimum=1)
        _require_int(backbone_cfg, "out_channels", "config['gnn']['dimenet']", minimum=1)
        _require_int(backbone_cfg, "num_blocks", "config['gnn']['dimenet']", minimum=1)
        _require_int(backbone_cfg, "num_spherical", "config['gnn']['dimenet']", minimum=1)
        _require_int(backbone_cfg, "num_radial", "config['gnn']['dimenet']", minimum=1)
        _require_positive_number(backbone_cfg, "cutoff", "config['gnn']['dimenet']")
    else:
        _require_int(backbone_cfg, "num_layers", "config['gnn']['se3t']", minimum=1)
        _require_int(backbone_cfg, "num_channels", "config['gnn']['se3t']", minimum=1)
        _require_int(backbone_cfg, "num_degrees", "config['gnn']['se3t']", minimum=1)
        _require_int(backbone_cfg, "num_heads", "config['gnn']['se3t']", minimum=1)
        _require_int(backbone_cfg, "channels_div", "config['gnn']['se3t']", minimum=1)
        _require_bool(backbone_cfg, "norm", "config['gnn']['se3t']")
        _require_bool(backbone_cfg, "use_layer_norm", "config['gnn']['se3t']")
        _require_bool(backbone_cfg, "low_memory", "config['gnn']['se3t']")


def _validate_conformer_transformer(tf_cfg: dict) -> None:
    _require_int(tf_cfg, "d_model", "config['conformer_transformer']", minimum=1)
    _require_int(tf_cfg, "n_heads", "config['conformer_transformer']", minimum=1)
    _require_int(tf_cfg, "n_layers", "config['conformer_transformer']", minimum=1)
    _require_probability(tf_cfg, "dropout", "config['conformer_transformer']")
    _require_choice(tf_cfg, "pooling", "config['conformer_transformer']", ("cls", "mean"))



def _validate_head(head_cfg: dict) -> None:
    _require_int(head_cfg, "d_hidden", "config['head']", minimum=1)
    _require_probability(head_cfg, "dropout", "config['head']")


def _validate_training(training_cfg: dict) -> None:
    _require_choice(training_cfg, "loss", "config['training']", ("l1", "mse", "tanh_l1", "censored_asym_l1"))
    if "main_loss_weight" in training_cfg:
        _require_nonnegative_number(training_cfg, "main_loss_weight", "config['training']")
    if "backbone_freeze_epochs" in training_cfg:
        _require_int(training_cfg, "backbone_freeze_epochs", "config['training']", minimum=0)
    if "backbone_lr_scale" in training_cfg:
        _require_positive_number(training_cfg, "backbone_lr_scale", "config['training']")
    if training_cfg["loss"] == "censored_asym_l1":
        closs_cfg = _require_mapping(training_cfg, "censored_loss", "config['training']")
        _require_nonnegative_number(closs_cfg, "slope", "config['training']['censored_loss']")
        _require_number(closs_cfg, "floor_val", "config['training']['censored_loss']")
        _require_number(closs_cfg, "ceil_val", "config['training']['censored_loss']")
        if closs_cfg["floor_val"] >= closs_cfg["ceil_val"]:
            raise ValueError(
                f"config['training']['censored_loss']: floor_val "
                f"({closs_cfg['floor_val']}) must be < ceil_val ({closs_cfg['ceil_val']})."
            )
    _require_int(training_cfg, "epochs", "config['training']", minimum=1)
    _require_positive_number(training_cfg, "learning_rate", "config['training']")
    _require_nonnegative_number(training_cfg, "weight_decay", "config['training']")
    _require_bool(training_cfg, "amp", "config['training']")
    _require_int(training_cfg, "accumulate_grad_batches", "config['training']", minimum=1)
    _require_optional_positive_number(training_cfg, "gradient_clip", "config['training']")
    _require_int(training_cfg, "eval_interval", "config['training']", minimum=0)
    _require_int(training_cfg, "patience", "config['training']", minimum=0)
    _require_nonnegative_number(training_cfg, "delta", "config['training']")

    scheduler_cfg = _require_mapping(training_cfg, "scheduler", "config['training']")
    _require_choice(
        scheduler_cfg,
        "type",
        "config['training']['scheduler']",
        ("cosine", "reduce_on_plateau", "none"),
    )
    _require_positive_number(scheduler_cfg, "factor", "config['training']['scheduler']")
    _require_int(scheduler_cfg, "patience", "config['training']['scheduler']", minimum=0)
    _require_nonnegative_number(scheduler_cfg, "min_lr", "config['training']['scheduler']")
    _require_optional_scalar(training_cfg, "version", "config['training']")


def _require_mapping(mapping: dict, key: str, path: str) -> dict:
    value = mapping if key == "config" else mapping.get(key)
    if not isinstance(value, dict):
        target = path if key == "config" else f"{path}['{key}']"
        raise TypeError(f"{target} must be a mapping, got {type(value).__name__}.")
    return value


def _require_bool(mapping: dict, key: str, path: str) -> None:
    value = mapping[key]
    if not isinstance(value, bool):
        raise TypeError(f"{path}['{key}'] must be a bool, got {value!r} ({type(value).__name__}).")


def _require_choice(mapping: dict, key: str, path: str, choices: tuple[str, ...]) -> None:
    value = mapping[key]
    if value not in choices:
        rendered = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"{path}['{key}'] must be one of {rendered}, got {value!r}.")


def _require_string(mapping: dict, key: str, path: str) -> None:
    value = mapping[key]
    if not isinstance(value, str) or not value:
        raise TypeError(f"{path}['{key}'] must be a non-empty string, got {value!r}.")


def _require_optional_string(mapping: dict, key: str, path: str) -> None:
    value = mapping[key]
    if value is not None and (not isinstance(value, str) or not value):
        raise TypeError(f"{path}['{key}'] must be null or a non-empty string, got {value!r}.")


def _require_string_or_string_list(mapping: dict, key: str, path: str) -> None:
    value = mapping[key]
    if isinstance(value, str) and value:
        return
    if isinstance(value, list) and value and all(isinstance(item, str) and item for item in value):
        return
    raise TypeError(f"{path}['{key}'] must be a non-empty string or list[str], got {value!r}.")


def _require_int(mapping: dict, key: str, path: str, minimum: int) -> None:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{path}['{key}'] must be an int, got {value!r} ({type(value).__name__}).")
    if value < minimum:
        raise ValueError(f"{path}['{key}'] must be >= {minimum}, got {value!r}.")


def _require_int_or_string(mapping: dict, key: str, path: str) -> None:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError(
            f"{path}['{key}'] must be an int or string, got {value!r} ({type(value).__name__})."
        )
    if isinstance(value, int) and value < 0:
        raise ValueError(f"{path}['{key}'] must be >= 0, got {value!r}.")


def _require_optional_positive_int(mapping: dict, key: str, path: str) -> None:
    value = mapping[key]
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{path}['{key}'] must be null or an int, got {value!r} ({type(value).__name__}).")
    if value < 1:
        raise ValueError(f"{path}['{key}'] must be >= 1, got {value!r}.")


def _require_probability(mapping: dict, key: str, path: str) -> None:
    value = _require_number(mapping, key, path)
    if value < 0 or value > 1:
        raise ValueError(f"{path}['{key}'] must be between 0 and 1, got {value!r}.")


def _require_positive_number(mapping: dict, key: str, path: str) -> None:
    value = _require_number(mapping, key, path)
    if value <= 0:
        raise ValueError(f"{path}['{key}'] must be > 0, got {value!r}.")


def _require_nonnegative_number(mapping: dict, key: str, path: str) -> None:
    value = _require_number(mapping, key, path)
    if value < 0:
        raise ValueError(f"{path}['{key}'] must be >= 0, got {value!r}.")


def _require_optional_positive_number(mapping: dict, key: str, path: str) -> None:
    value = mapping[key]
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{path}['{key}'] must be null or a number, got {value!r} ({type(value).__name__})."
        )
    if value <= 0:
        raise ValueError(f"{path}['{key}'] must be > 0, got {value!r}.")


def _require_optional_scalar(mapping: dict, key: str, path: str) -> None:
    value = mapping[key]
    if value is None:
        return
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return
    raise TypeError(f"{path}['{key}'] must be null or a scalar, got {value!r}.")


def _require_number(mapping: dict, key: str, path: str) -> float:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{path}['{key}'] must be a number, got {value!r} ({type(value).__name__}).")
    return float(value)
