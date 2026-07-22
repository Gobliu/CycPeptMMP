"""Apply --set key.path=value overrides to a base YAML and write the result.

Used by sweep shells to materialize a per-run config from
``config/train.yaml``. The patched YAML is saved to ``--out``; the train
script then reads it via ``--config`` and (already) saves a copy next to
its outputs as the canonical run record.

Usage:
    python scripts/patch_yaml.py \\
        --base config/train.yaml \\
        --out  experiments/<run>/split<k>/config_run.yaml \\
        --set  backbone.kind=chemprop2d \\
        --set  data.split_k=3 \\
        --set  paths.experiments_dir=experiments/<run>/split<k> \\
        [--clip]

``--set key.path=value``:
  Repeatable. Auto-coerces ``value`` to bool/int/float when possible,
  else leaves it as a string. Walks nested mappings; raises ``KeyError``
  if any segment of the path isn't already present in the base YAML —
  you can override existing fields, but you cannot add new ones (fast-
  fail: catches typos).

``--clip``:
  Project-specific shortcut. Replaces every occurrence of
  ``_noclip_pair_graph.pkl`` with ``_pair_graph.pkl`` in
  ``data.sources.*.graph_pkl``. No-op if the base already has non-noclip
  paths.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import yaml


def _coerce(s: str):
    """Coerce a CLI string to bool / int / float when unambiguously possible."""
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _apply_override(cfg: dict, key_path: str, value, *, allow_new_leaf: bool = False) -> None:
    """Set ``cfg[k1][k2]...[kN] = value``. Raises if any intermediate key
    is missing or not a mapping. The leaf key must already exist unless
    ``allow_new_leaf`` (used by ``--add`` to introduce a new optional field);
    the intermediate-path typo guard always applies."""
    flag = "--add" if allow_new_leaf else "--set"
    parts = key_path.split(".")
    node = cfg
    for p in parts[:-1]:
        if not isinstance(node, dict) or p not in node:
            raise KeyError(f"{flag} {key_path}: '{p}' not in base config")
        node = node[p]
    leaf = parts[-1]
    if not isinstance(node, dict):
        raise KeyError(f"{flag} {key_path}: parent of '{leaf}' is not a mapping")
    if leaf not in node and not allow_new_leaf:
        raise KeyError(f"--set {key_path}: '{leaf}' not in base config (use --add for a new key)")
    node[leaf] = value


def _apply_clip(cfg: dict) -> None:
    """Swap ``_noclip_pair_graph.pkl`` -> ``_pair_graph.pkl`` in every
    ``data.sources.<src>.graph_pkl`` path."""
    if "data" not in cfg or "sources" not in cfg["data"]:
        raise KeyError("--clip: cfg missing data.sources")
    for src, src_cfg in cfg["data"]["sources"].items():
        if "graph_pkl" not in src_cfg:
            raise KeyError(f"--clip: data.sources.{src} missing graph_pkl")
        src_cfg["graph_pkl"] = src_cfg["graph_pkl"].replace(
            "_noclip_pair_graph.pkl", "_pair_graph.pkl"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument(
        "--base", type=pathlib.Path, required=True,
        help="Path to the base YAML (typically config/train.yaml).",
    )
    parser.add_argument(
        "--out", type=pathlib.Path, required=True,
        help="Where to write the patched YAML (parent dirs created).",
    )
    parser.add_argument(
        "--set", action="append", default=[], dest="overrides",
        metavar="KEY.PATH=VALUE",
        help="Override an existing field. Repeatable.",
    )
    parser.add_argument(
        "--add", action="append", default=[], dest="additions",
        metavar="KEY.PATH=VALUE",
        help="Add a NEW optional leaf under an existing parent (e.g. an optional "
             "training knob absent from the base). Repeatable.",
    )
    parser.add_argument(
        "--clip", action="store_true",
        help="Swap _noclip_pair_graph.pkl -> _pair_graph.pkl in data.sources.*.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.base.read_text())

    for override in args.overrides:
        if "=" not in override:
            raise ValueError(
                f"--set requires KEY.PATH=VALUE form; got {override!r}"
            )
        key_path, raw_value = override.split("=", 1)
        _apply_override(cfg, key_path, _coerce(raw_value))

    for addition in args.additions:
        if "=" not in addition:
            raise ValueError(f"--add requires KEY.PATH=VALUE form; got {addition!r}")
        key_path, raw_value = addition.split("=", 1)
        _apply_override(cfg, key_path, _coerce(raw_value), allow_new_leaf=True)

    if args.clip:
        _apply_clip(cfg)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)


if __name__ == "__main__":
    main()
