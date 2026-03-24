"""Tests for main_train.py and verify_config.py (subprocess-based)."""

import os
import pathlib
import subprocess
import sys
import tempfile

import pytest
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_MAIN_TRAIN = _REPO_ROOT / "scripts" / "main_train.py"
_VERIFY_CONFIG = _REPO_ROOT / "scripts" / "verify_config.py"
_DEFAULT_CONFIG = _REPO_ROOT / "config" / "default.yaml"


def _run_main_train(*extra_args: str) -> str:
    """Run main_train.py and return combined stdout+stderr.

    The script crashes at cache_file validation, but config logging
    happens before that — we inspect lines before the crash.
    """
    cmd = [sys.executable, str(_MAIN_TRAIN), *extra_args]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return result.stdout + result.stderr


def _set_nested_config_value(config: dict, dotted_key: str, value) -> None:
    """Set an existing nested config key addressed by dotted path."""
    parts = dotted_key.split(".")
    target = config
    for part in parts[:-1]:
        if part not in target or not isinstance(target[part], dict):
            raise KeyError(f"Override key path not found: '{dotted_key}'")
        target = target[part]
    if parts[-1] not in target:
        raise KeyError(f"Override key path not found: '{dotted_key}'")
    target[parts[-1]] = value


def _write_temp_config(config: dict, directory: pathlib.Path) -> str:
    """Write a config dict to a temporary YAML file inside a target directory."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, dir=directory)
    yaml.dump(config, tmp, default_flow_style=False, sort_keys=False)
    tmp.close()
    return tmp.name


def _make_temp_config(**overrides) -> str:
    """Create a temp YAML config from default with overrides applied.

    Overrides use dot-paths like 'training.learning_rate' or
    'training.scheduler.type'.
    """
    config = yaml.safe_load(open(_DEFAULT_CONFIG))
    for key, value in overrides.items():
        _set_nested_config_value(config, key, value)
    return _write_temp_config(config, _REPO_ROOT / "config")


# ==================================================================
# 1. CLI arg parsing and config loading (via subprocess)
# ==================================================================

class TestConfigLogging:

    def test_help_lists_only_supported_argument(self):
        result = subprocess.run(
            [sys.executable, str(_MAIN_TRAIN), "--help"],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0
        assert "--config" in result.stdout
        assert "--learning_rate" not in result.stdout
        assert "--rep_frame_only" not in result.stdout
        assert "--use_bond_type" not in result.stdout
        assert "--silent" not in result.stdout

    def test_no_args_exits_with_error(self):
        """Running without --config must fail immediately."""
        result = subprocess.run(
            [sys.executable, str(_MAIN_TRAIN)],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode != 0
        assert "required" in result.stderr.lower()

    def test_log_contains_cli_command(self):
        output = _run_main_train("--config", str(_DEFAULT_CONFIG))
        assert "CLI command:" in output

    def test_log_contains_resolved_config_header(self):
        output = _run_main_train("--config", str(_DEFAULT_CONFIG))
        assert "Resolved config:" in output

    def test_log_shows_default_values(self):
        default_cfg = yaml.safe_load(open(_DEFAULT_CONFIG))
        output = _run_main_train("--config", str(_DEFAULT_CONFIG))
        assert f"learning_rate: {default_cfg['training']['learning_rate']}" in output
        assert f"batch_size: {default_cfg['data']['batch_size']}" in output
        assert f"rep_frame_only: {str(default_cfg['data']['rep_frame_only']).lower()}" in output
        assert f"use_bond_type: {str(default_cfg['gnn']['use_bond_type']).lower()}" in output

    def test_log_shows_custom_yaml_values(self):
        tmp_path = _make_temp_config(
            **{"training.learning_rate": 0.042, "data.batch_size": 64}
        )
        try:
            output = _run_main_train("--config", tmp_path)
            assert "learning_rate: 0.042" in output
            assert "batch_size: 64" in output
        finally:
            os.unlink(tmp_path)

    def test_log_shows_nested_yaml_values(self):
        tmp_path = _make_temp_config(
            **{
                "training.scheduler.type": "none",
                "gnn.egnn.hidden_nf": 256,
            }
        )
        try:
            output = _run_main_train("--config", tmp_path)
            assert "scheduler:" in output
            assert "type: none" in output
            assert "hidden_nf: 256" in output
        finally:
            os.unlink(tmp_path)

    def test_log_shows_bool_true_from_yaml(self):
        tmp_path = _make_temp_config(
            **{"data.rep_frame_only": True, "gnn.use_bond_type": True}
        )
        try:
            output = _run_main_train("--config", tmp_path)
            assert "rep_frame_only: true" in output
            assert "use_bond_type: true" in output
        finally:
            os.unlink(tmp_path)

    def test_log_shows_bool_false_from_yaml(self):
        tmp_path = _make_temp_config(
            **{"data.rep_frame_only": False, "gnn.use_bond_type": False}
        )
        try:
            output = _run_main_train("--config", tmp_path)
            assert "rep_frame_only: false" in output
            assert "use_bond_type: false" in output
        finally:
            os.unlink(tmp_path)

    def test_config_logged_before_crash(self):
        output = _run_main_train("--config", str(_DEFAULT_CONFIG))
        config_pos = output.find("Resolved config:")
        crash_pos = output.find("cache_file is required")
        assert config_pos != -1, "Resolved config not found in output"
        assert crash_pos != -1, "Expected cache_file error not found"
        assert config_pos < crash_pos, "Config must be logged before the crash"

    def test_old_cli_overrides_rejected(self):
        result = subprocess.run(
            [sys.executable, str(_MAIN_TRAIN), "--config", str(_DEFAULT_CONFIG),
             "--learning_rate", "0.01"],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode != 0
        assert "unrecognized arguments" in result.stderr

    @pytest.mark.parametrize(
        "legacy_args",
        [
            ["--learning_rate", "0.01"],
            ["--epochs", "10"],
            ["--batch_size", "16"],
            ["--n_conformers", "8"],
            ["--gnn_type", "egnn"],
            ["--mode", "ensemble"],
            ["--env", "water"],
            ["--seed", "0"],
            ["--version", "123"],
            ["--rep_frame_only"],
            ["--rep_frame_only", "False"],
            ["--use_bond_type"],
            ["--use_bond_type", "False"],
            ["--silent"],
        ],
    )
    def test_legacy_cli_args_rejected(self, legacy_args):
        result = subprocess.run(
            [sys.executable, str(_MAIN_TRAIN), "--config", str(_DEFAULT_CONFIG), *legacy_args],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode != 0
        assert "unrecognized arguments" in result.stderr

    def test_config_equals_syntax_is_accepted(self):
        output = _run_main_train(f"--config={_DEFAULT_CONFIG}")
        assert "CLI command:" in output
        assert "Resolved config:" in output

    def test_nonexistent_config_raises(self):
        result = subprocess.run(
            [sys.executable, str(_MAIN_TRAIN), "--config", "/no/such/file.yaml"],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode != 0


class TestConfigValidation:

    @pytest.fixture(autouse=True)
    def _import_validate(self, monkeypatch):
        monkeypatch.syspath_prepend(str(_REPO_ROOT))
        from src.config_validation import validate_training_config
        self.validate_config = validate_training_config

    @pytest.mark.parametrize(
        ("override_key", "override_value", "error_text"),
        [
            ("data.rep_frame_only", "False", "config\\['data'\\]\\['rep_frame_only'\\] must be a bool"),
            ("gnn.use_bond_type", "False", "config\\['gnn'\\]\\['use_bond_type'\\] must be a bool"),
        ],
    )
    def test_string_bools_are_rejected(self, override_key, override_value, error_text):
        config = yaml.safe_load(open(_DEV_CONFIG))
        _set_nested_config_value(config, override_key, override_value)

        with pytest.raises(TypeError, match=error_text):
            self.validate_config(config)

    @pytest.mark.parametrize(
        ("override_key", "override_value", "error_text"),
        [
            ("gnn.type", "bogus", "config\\['gnn'\\]\\['type'\\] must be one of"),
            ("gnn.mode", "bogus", "config\\['gnn'\\]\\['mode'\\] must be one of"),
            (
                "conformer_transformer.pooling",
                "bogus",
                "config\\['conformer_transformer'\\]\\['pooling'\\] must be one of",
            ),
        ],
    )
    def test_invalid_enum_values_are_rejected(self, override_key, override_value, error_text):
        config = yaml.safe_load(open(_DEV_CONFIG))
        _set_nested_config_value(config, override_key, override_value)

        with pytest.raises(ValueError, match=error_text):
            self.validate_config(config)

    @pytest.mark.parametrize(
        ("override_key", "override_value", "error_text"),
        [
            ("training.amp", "False", "config\\['training'\\]\\['amp'\\] must be a bool"),
            (
                "gnn.egnn.hidden_nf",
                "128",
                "config\\['gnn'\\]\\['egnn'\\]\\['hidden_nf'\\] must be an int",
            ),
        ],
    )
    def test_additional_string_types_are_rejected(self, override_key, override_value, error_text):
        config = yaml.safe_load(open(_DEV_CONFIG))
        _set_nested_config_value(config, override_key, override_value)

        with pytest.raises(TypeError, match=error_text):
            self.validate_config(config)

    @pytest.mark.parametrize(
        ("override_key", "override_value", "error_text"),
        [
            (
                "training.accumulate_grad_batches",
                0,
                "config\\['training'\\]\\['accumulate_grad_batches'\\] must be >= 1",
            ),
            (
                "training.scheduler.type",
                "bogus",
                "config\\['training'\\]\\['scheduler'\\]\\['type'\\] must be one of",
            ),
            (
                "training.scheduler.factor",
                -0.1,
                "config\\['training'\\]\\['scheduler'\\]\\['factor'\\] must be > 0",
            ),
        ],
    )
    def test_additional_invalid_values_are_rejected(self, override_key, override_value, error_text):
        config = yaml.safe_load(open(_DEV_CONFIG))
        _set_nested_config_value(config, override_key, override_value)

        with pytest.raises((TypeError, ValueError), match=error_text):
            self.validate_config(config)

    def test_main_train_fails_fast_on_invalid_yaml_bool_string(self, tmp_path):
        config = yaml.safe_load(open(_DEV_CONFIG))
        config["data"]["rep_frame_only"] = "False"
        bad_config = tmp_path / "bad_bool.yaml"
        with open(bad_config, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        result = subprocess.run(
            [sys.executable, str(_MAIN_TRAIN), "--config", str(bad_config)],
            capture_output=True, text=True, timeout=30,
        )

        assert result.returncode != 0
        assert "config['data']['rep_frame_only'] must be a bool" in (result.stdout + result.stderr)
        assert "cache_file is required" not in (result.stdout + result.stderr)

    @pytest.mark.parametrize(
        ("override_key", "override_value", "expected_text"),
        [
            ("training.amp", "False", "config['training']['amp'] must be a bool"),
            ("training.scheduler.type", "bogus", "config['training']['scheduler']['type'] must be one of"),
            ("gnn.egnn.hidden_nf", "128", "config['gnn']['egnn']['hidden_nf'] must be an int"),
        ],
    )
    def test_main_train_fails_fast_on_other_invalid_yaml_values(
        self,
        tmp_path,
        override_key,
        override_value,
        expected_text,
    ):
        config = yaml.safe_load(open(_DEV_CONFIG))
        _set_nested_config_value(config, override_key, override_value)
        bad_config = _write_temp_config(config, tmp_path)

        result = subprocess.run(
            [sys.executable, str(_MAIN_TRAIN), "--config", str(bad_config)],
            capture_output=True, text=True, timeout=30,
        )

        assert result.returncode != 0
        assert expected_text in (result.stdout + result.stderr)
        assert "cache_file is required" not in (result.stdout + result.stderr)

    def test_make_temp_config_rejects_unknown_nested_path(self):
        with pytest.raises(KeyError, match="Override key path not found"):
            _make_temp_config(**{"training.scheduler.not_a_key": 123})


# ==================================================================
# 2. Consumer unit tests — config values actually reach the right objects
# ==================================================================

_DEV_CONFIG = _REPO_ROOT / "config" / "dev.yaml"


class TestMolLoaderReceivesConfig:
    """Verify MolLoader stores the config values it's given."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        sys.path.insert(0, str(_REPO_ROOT))
        from src.mol_loader import MolLoader
        self.config = yaml.safe_load(open(_DEV_CONFIG))
        data_cfg = self.config["data"]
        paths_cfg = self.config["paths"]
        self.loader = MolLoader(
            csv_path=_REPO_ROOT / paths_cfg["csv_path"],
            cache_file=str(_REPO_ROOT / paths_cfg["cache_file"]),
            env=data_cfg["env"],
            n_conformers=data_cfg["n_conformers"],
            rep_frame_only=data_cfg["rep_frame_only"],
            split=data_cfg["split"],
            batch_size=data_cfg["batch_size"],
            num_workers=data_cfg["num_workers"],
        )

    def test_batch_size(self):
        dl = self.loader.train_dataloader()
        assert dl.batch_size == self.config["data"]["batch_size"]

    def test_num_workers(self):
        dl = self.loader.train_dataloader()
        assert dl.num_workers == self.config["data"]["num_workers"]

    def test_n_conformers(self):
        """Each molecule in a batch should have at most n_conformers conformers."""
        from src.mol_dataset import conformer_collate_fn

        batch_items = [self.loader.ds_train[idx] for idx in range(min(2, len(self.loader.ds_train)))]
        batch = conformer_collate_fn(batch_items)
        max_conf = self.config["data"]["n_conformers"]
        # batch["coords"] shape: (B, N_conf, N_atoms, 3)
        assert batch["coords"].shape[1] <= max_conf


class TestCycloFormerModuleReceivesConfig:
    """Verify CycloFormerModule.from_config passes config to CycloFormerCore."""

    @pytest.fixture(autouse=True)
    def _setup(self, cuda_device):
        sys.path.insert(0, str(_REPO_ROOT))
        from src.networks.cycloformer_model import CycloFormerModule
        self.config = yaml.safe_load(open(_DEV_CONFIG))
        self.module = CycloFormerModule.from_config(
            self.config,
            d_atom=44,
            device=cuda_device,
            local_rank=0,
        )
        self.module.model.to(cuda_device)

    def test_gnn_type(self):
        assert self.module.model.gnn_type == self.config["gnn"]["type"]

    def test_mode(self):
        assert self.module.model.mode == self.config["gnn"]["mode"]

    def test_use_bond_type(self):
        assert self.module.model.use_bond_type == self.config["gnn"]["use_bond_type"]

    def test_pooling(self):
        assert self.module.model.pooling == self.config["conformer_transformer"]["pooling"]

    def test_d_model(self):
        tf_cfg = self.config["conformer_transformer"]
        pos_emb_dim = self.module.model.conformer_encoder.pos_emb.embedding_dim
        assert pos_emb_dim == tf_cfg["d_model"]

    def test_head_hidden_dim(self):
        head_cfg = self.config["head"]
        # MLPHead first layer input is d_model, output is d_hidden
        first_layer = self.module.model.head.net[0]
        assert first_layer.out_features == head_cfg["d_hidden"]


class TestOptimizerReceivesConfig:
    """Verify configure_optimizers uses learning_rate and weight_decay from config."""

    @pytest.fixture(autouse=True)
    def _setup(self, cuda_device):
        sys.path.insert(0, str(_REPO_ROOT))
        import torch
        from src.networks.cycloformer_model import CycloFormerModule
        self.config = yaml.safe_load(open(_DEV_CONFIG))
        self.module = CycloFormerModule.from_config(
            self.config,
            d_atom=44,
            device=cuda_device,
            local_rank=0,
        )
        self.module.model.to(cuda_device)
        self.module.configure_optimizers(self.config)

    def test_learning_rate(self):
        lr = self.module.optimizer.param_groups[0]["lr"]
        assert lr == self.config["training"]["learning_rate"]

    def test_weight_decay(self):
        wd = self.module.optimizer.param_groups[0]["weight_decay"]
        assert wd == self.config["training"]["weight_decay"]


# ==================================================================
# 3. End-to-end: run training with dev.yaml, check behavioral outputs
# ==================================================================

class TestEndToEnd:
    """Run main_train.py with the thumbnail dataset and verify outputs."""

    @pytest.fixture(autouse=True)
    def _run_training(self, tmp_path):
        """Run training once with a unique version to isolate output."""
        self.version = f"test_{os.getpid()}"
        config = yaml.safe_load(open(_DEV_CONFIG))
        config["training"]["version"] = self.version
        config["training"]["epochs"] = 3
        config["training"]["patience"] = 100  # disable early stopping

        tmp_config = tmp_path / "test_e2e.yaml"
        with open(tmp_config, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        self.run_dir = _REPO_ROOT / config["paths"]["log_dir"] / config["gnn"]["type"] / f"run_{self.version}"

        result = subprocess.run(
            [sys.executable, str(_MAIN_TRAIN), "--config", str(tmp_config)],
            capture_output=True, text=True, timeout=300,
        )
        self.output = result.stdout + result.stderr
        self.returncode = result.returncode
        yield
        # Cleanup: remove the test run directory
        import shutil
        if self.run_dir.exists():
            shutil.rmtree(self.run_dir)

    def test_training_completes(self):
        assert self.returncode == 0, f"Training failed:\n{self.output}"

    def test_epoch_count(self):
        """Should log exactly 3 epochs."""
        epoch_lines = [line for line in self.output.splitlines() if "Epoch " in line and "train loss" in line]
        assert len(epoch_lines) == 3

    def test_config_saved(self):
        saved_config = yaml.safe_load(open(self.run_dir / "config.yaml"))
        assert saved_config["training"]["version"] == self.version
        assert saved_config["training"]["epochs"] == 3

    def test_checkpoint_saved(self):
        assert (self.run_dir / "last_epoch_ckpt.pth").exists()
        assert (self.run_dir / "best_epoch_ckpt.pth").exists()

    def test_test_results_logged(self):
        assert "Test results:" in self.output


# ==================================================================
# 4. verify_config.py — config.yaml vs log consistency
# ==================================================================

class TestVerifyConfig:

    @pytest.fixture(autouse=True)
    def _import_verify(self, monkeypatch):
        monkeypatch.syspath_prepend(str(_REPO_ROOT))
        from scripts.verify_config import parse_config_from_log, diff_configs
        self.parse_config_from_log = parse_config_from_log
        self.diff_configs = diff_configs

    def test_parse_config_from_log_extracts_yaml(self):
        log_text = (
            "2026-03-16 10:00:00 INFO CLI command: scripts/main_train.py\n"
            "2026-03-16 10:00:00 INFO Resolved config:\n"
            "training:\n"
            "  learning_rate: 0.001\n"
            "  epochs: 100\n"
            "2026-03-16 10:00:01 INFO Config saved to ...\n"
        )
        config = self.parse_config_from_log(log_text)
        assert config == {"training": {"learning_rate": 0.001, "epochs": 100}}

    def test_parse_config_from_log_returns_none_if_missing(self):
        assert self.parse_config_from_log("no config here") is None

    def test_diff_configs_identical(self):
        saved_config = {"training": {"lr": 0.001}, "data": {"batch_size": 32}}
        assert self.diff_configs(saved_config, saved_config) == []

    def test_diff_configs_detects_value_mismatch(self):
        saved_config = {"training": {"lr": 0.001}}
        logged_config = {"training": {"lr": 0.01}}
        diffs = self.diff_configs(saved_config, logged_config)
        assert len(diffs) == 1
        assert "training.lr" in diffs[0]

    def test_diff_configs_detects_missing_key(self):
        saved_config = {"training": {"lr": 0.001, "epochs": 100}}
        logged_config = {"training": {"lr": 0.001}}
        diffs = self.diff_configs(saved_config, logged_config)
        assert len(diffs) == 1
        assert "epochs" in diffs[0]

    def test_diff_configs_detects_extra_key(self):
        saved_config = {"training": {"lr": 0.001}}
        logged_config = {"training": {"lr": 0.001, "extra": 42}}
        diffs = self.diff_configs(saved_config, logged_config)
        assert len(diffs) == 1
        assert "extra" in diffs[0]

    def test_verify_script_no_args_exits_with_usage(self):
        result = subprocess.run(
            [sys.executable, str(_VERIFY_CONFIG)],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode != 0
        assert "Usage" in result.stdout

    def test_verify_script_on_consistent_run(self, tmp_path):
        config = {"training": {"lr": 0.001}, "data": {"batch_size": 32}}
        config_yaml = tmp_path / "config.yaml"
        with open(config_yaml, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        log_file = tmp_path / "train.log"
        config_dump = yaml.dump(config, default_flow_style=False, sort_keys=False)
        log_file.write_text(
            "2026-03-16 10:00:00 INFO Resolved config:\n"
            f"{config_dump}"
            "2026-03-16 10:00:01 INFO Training started\n"
        )

        result = subprocess.run(
            [sys.executable, str(_VERIFY_CONFIG), str(tmp_path)],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0
        assert "OK" in result.stdout

    def test_verify_script_on_inconsistent_run(self, tmp_path):
        saved_config = {"training": {"lr": 0.001}}
        config_yaml = tmp_path / "config.yaml"
        with open(config_yaml, "w") as f:
            yaml.dump(saved_config, f, default_flow_style=False, sort_keys=False)

        logged_config = {"training": {"lr": 0.999}}
        config_dump = yaml.dump(logged_config, default_flow_style=False, sort_keys=False)
        log_file = tmp_path / "train.log"
        log_file.write_text(
            "2026-03-16 10:00:00 INFO Resolved config:\n"
            f"{config_dump}"
            "2026-03-16 10:00:01 INFO Training started\n"
        )

        result = subprocess.run(
            [sys.executable, str(_VERIFY_CONFIG), str(tmp_path)],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode != 0
        assert "FAIL" in result.stdout

    def test_verify_script_missing_config_yaml(self, tmp_path):
        result = subprocess.run(
            [sys.executable, str(_VERIFY_CONFIG), str(tmp_path)],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode != 0
        assert "not found" in result.stdout

    def test_verify_script_no_log_file(self, tmp_path):
        config_yaml = tmp_path / "config.yaml"
        with open(config_yaml, "w") as f:
            yaml.dump({"a": 1}, f)

        result = subprocess.run(
            [sys.executable, str(_VERIFY_CONFIG), str(tmp_path)],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0
        assert "SKIP" in result.stdout
