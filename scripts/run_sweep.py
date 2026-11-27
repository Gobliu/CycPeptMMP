"""scripts/run_sweep.py — Declarative sweep runner across splits and models.

Runs training, optional inference, and metric calculation for a specified sweep configuration.

Usage:
    python scripts/run_sweep.py --config config/sweeps/single_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml
    python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml --splits 0 1 2
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import pathlib
import subprocess
import sys
from typing import Any, Dict, List
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))


def main() -> None:
    # -------------------------------------------------------------------------
    # 1. CLI Arguments & Sweep Configuration
    # -------------------------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--config", type=pathlib.Path, required=True, help="Sweep YAML configuration path")
    parser.add_argument("--splits", type=int, nargs="+", default=None, help="Optional override for split indices (e.g. 0 1 2)")
    parser.add_argument("--skip-infer", action="store_true", help="Skip running post-training inference")
    parser.add_argument("--skip-perf", action="store_true", help="Skip running post-training performance metric aggregation")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    with open(args.config) as f:
        sweep_cfg = yaml.safe_load(f)

    mode = sweep_cfg.get("mode", "pair")
    splits = args.splits or sweep_cfg.get("splits", list(range(10)))
    run_name = sweep_cfg.get("run_name", f"{mode}_{sweep_cfg['backbone']['kind']}")
    experiments_base = _REPO_ROOT / sweep_cfg.get("experiments_dir", f"experiments/{run_name}")

    logging.info("Starting sweep: %s (mode=%s, %d splits)", run_name, mode, len(splits))

    train_script = "scripts/main_train_single.py" if mode == "single" else "scripts/main_train_pair.py"
    infer_script = "scripts/main_infer_single.py" if mode == "single" else "scripts/main_infer_pair.py"

    # -------------------------------------------------------------------------
    # 2. Sequential Multi-Split Training Loop
    # -------------------------------------------------------------------------
    for split_k in splits:
        split_dir = experiments_base / f"split{split_k}"
        split_dir.mkdir(parents=True, exist_ok=True)
        split_cfg_path = split_dir / "train_config.yaml"

        # Materialize split-specific training configuration
        cfg = copy.deepcopy(sweep_cfg.get("base_config", sweep_cfg))
        cfg.setdefault("data", {})
        cfg["data"]["split_k"] = split_k
        cfg.setdefault("paths", {})
        cfg["paths"]["experiments_dir"] = str(split_dir)
        fill_pna_degree_histogram(cfg, split_k)
        fill_split_k_graph_paths(cfg, split_k)

        with open(split_cfg_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        # Skip only if split finished training cleanly in a prior run
        train_log = split_dir / "run_0" / "train.log"
        if train_log.exists():
            with open(train_log) as f:
                if "Done. Best " in f.read():
                    logging.info("--- [Split %d / %s] Already completed, skipping training ---", split_k, run_name)
                    continue

        logging.info("--- [Split %d / %s] Training ---", split_k, run_name)
        cmd_train = [sys.executable, str(_REPO_ROOT / train_script), "--config", str(split_cfg_path)]
        _run_cmd(cmd_train)

    # -------------------------------------------------------------------------
    # 3. Post-Training Multi-Split Inference
    # -------------------------------------------------------------------------
    if not args.skip_infer:
        logging.info("--- Running Inference across splits ---")
        cmd_infer = [sys.executable, str(_REPO_ROOT / infer_script), "--baseline-dir", str(experiments_base)]
        _run_cmd(cmd_infer)

    # -------------------------------------------------------------------------
    # 4. Aggregated Lead-Optimization & Subgroup Evaluation
    # -------------------------------------------------------------------------
    if not args.skip_perf:
        logging.info("--- Computing Summary Metrics across splits ---")
        cmd_perf = [
            sys.executable,
            str(_REPO_ROOT / "scripts/main_perf.py"),
            "--mode", mode,
            "--baseline-dir", str(experiments_base),
        ]
        _run_cmd(cmd_perf)

    logging.info("Sweep complete: %s -> %s", run_name, experiments_base)


_PNA_DEGREE_HISTOGRAM_JSON = _REPO_ROOT / "data" / "pna_degree_histogram.json"


def fill_split_k_graph_paths(cfg: Dict[str, Any], split_k: int) -> None:
    """Resolve a ``{split_k}`` placeholder in any source's ``graph_pkl``.

    Most runs share one pair graph across all ten splits. A run whose graph is
    subsampled per split -- the core builders in ``scripts/preprocessing/`` --
    needs a different graph for each, so its config writes the path with a
    ``{split_k}`` placeholder and it is filled in here. The materialised
    train_config.yaml then records the exact graph the split used. No-op for
    every path without a placeholder.
    """
    for source in cfg.get("data", {}).get("sources", {}).values():
        path = source.get("graph_pkl")
        if isinstance(path, str) and "{split_k}" in path:
            source["graph_pkl"] = path.format(split_k=split_k)


def fill_pna_degree_histogram(cfg: Dict[str, Any], split_k: int) -> None:
    """Write this split's training atom-degree histogram into ``backbone.pna.deg``.

    PNAConv derives its degree-scaler constants from ``deg``, which makes it a
    training-set statistic: each split needs the histogram of its own training
    peptides, not a shared one. The sweep YAML therefore leaves ``deg`` out and
    it is filled in here, so the materialised train_config.yaml records exactly
    which histogram the run used. No-op for every other backbone.

    Regenerate the source file with ``scripts/build_pna_degree_histogram.py``.
    """
    if cfg.get("backbone", {}).get("kind") != "pna":
        return
    if not _PNA_DEGREE_HISTOGRAM_JSON.exists():
        raise FileNotFoundError(
            f"backbone.kind is 'pna' but {_PNA_DEGREE_HISTOGRAM_JSON} is missing; "
            f"run scripts/build_pna_degree_histogram.py first"
        )
    with open(_PNA_DEGREE_HISTOGRAM_JSON) as f:
        histograms = json.load(f)["splits"]
    if str(split_k) not in histograms:
        raise KeyError(
            f"{_PNA_DEGREE_HISTOGRAM_JSON} has no histogram for split {split_k}; "
            f"it covers splits {sorted(histograms)}"
        )
    cfg["backbone"]["pna"]["deg"] = histograms[str(split_k)]


def _run_cmd(cmd: List[str]) -> None:
    """Execute a subprocess command with live error reporting."""
    logging.info("Running: %s", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(_REPO_ROOT))
    if res.returncode != 0:
        logging.error("Command failed with exit code %d", res.returncode)
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


if __name__ == "__main__":
    main()
