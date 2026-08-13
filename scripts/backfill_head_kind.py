"""Add the ``head.kind`` key to run configs saved before that key existed.

``head.kind`` selects the pair-head parameterization (``concat`` /
``diff_mean_cos``, see ``src/pair_model.py::build_pair_head``). It is
required, with no default — so every config written by a run that predates
it now fails:

    main_infer_pair.py       -> KeyError at PairModel(...)      (build_pair_head)
    main_infer_single.py     -> KeyError at validate_config(...)
    analyze_*_holdout.py     -> same, via either path

Every such run used the concat head, since it was the only one, so
``kind: concat`` is the correct backfill rather than a guess.

Both filenames under ``experiments/`` are covered: ``run_<v>/config.yaml``
(the canonical record the train script saves, and what every downstream
script reads) and ``split<k>/config_run.yaml`` (the sweep-generated input).

The edit is a single inserted line: the file is rewritten byte-for-byte
apart from it. Round-tripping through ``yaml.dump`` instead would drop the
comments and reorder the keys of what is meant to be a canonical run
record. Every write is checked by reparsing both versions and asserting
that ``head.kind`` is the only difference.

Idempotent — files that already carry the key are skipped and counted.

Run:
    conda activate chemprop      # any env with pyyaml
    python scripts/backfill_head_kind.py
"""

from __future__ import annotations

import copy
import logging
import pathlib

import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------
def head_kind_backfill(
    *,
    experiments_dir: pathlib.Path,
    config_filenames: tuple[str, ...],
    head_kind: str,
    dry_run: bool,
) -> None:
    """Insert ``head.kind`` into every named config file under ``experiments_dir``."""
    configs = sorted(
        path
        for name in config_filenames
        for path in experiments_dir.rglob(name)
    )
    if not configs:
        logging.warning("no %s under %s — nothing to backfill",
                        " / ".join(config_filenames), experiments_dir)
        return

    n_written, n_skipped = 0, 0
    for path in configs:
        rel = path.relative_to(experiments_dir)
        before = path.read_text()
        head = yaml.safe_load(before)["head"]        # KeyError if absent — fast-fail
        if "kind" in head:
            logging.info("  skip   %s  (head.kind = %r)", rel, head["kind"])
            n_skipped += 1
            continue

        after = config_text_with_head_kind(before, head_kind)
        assert_only_head_kind_added(before, after, head_kind)
        if not dry_run:
            path.write_text(after)
        logging.info("  %s %s", "would write" if dry_run else "wrote      ", rel)
        n_written += 1

    logging.info(
        "%s %d config(s), skipped %d already carrying the key (of %d found under %s)",
        "would write" if dry_run else "wrote", n_written, n_skipped,
        len(configs), experiments_dir,
    )


# ---------------------------------------------------------------------------
# The edit, and its check
# ---------------------------------------------------------------------------
def config_text_with_head_kind(text: str, head_kind: str) -> str:
    """Return ``text`` with ``kind: <head_kind>`` inserted under top-level ``head:``.

    Indentation is read off the first line of the existing ``head:`` block
    rather than assumed, so a config written with a different indent width
    stays internally consistent.
    """
    lines = text.splitlines(keepends=True)
    head_lines = [i for i, line in enumerate(lines) if line.rstrip() == "head:"]
    if len(head_lines) != 1:
        raise ValueError(
            f"expected exactly one top-level 'head:' line, found {len(head_lines)}"
        )
    i = head_lines[0]
    if i + 1 >= len(lines) or not lines[i + 1].strip():
        raise ValueError("'head:' block is empty — cannot infer its indentation")
    child = lines[i + 1]
    indent = child[: len(child) - len(child.lstrip())]
    if not indent:
        raise ValueError(f"line after 'head:' is not indented: {child!r}")

    return "".join(lines[: i + 1] + [f"{indent}kind: {head_kind}\n"] + lines[i + 1:])


def assert_only_head_kind_added(before: str, after: str, head_kind: str) -> None:
    """Reparse both versions; fail unless ``head.kind`` is the sole difference."""
    cfg_before = yaml.safe_load(before)
    cfg_after = yaml.safe_load(after)
    if cfg_after["head"].get("kind") != head_kind:
        raise AssertionError(
            f"head.kind is {cfg_after['head'].get('kind')!r} after the edit, "
            f"expected {head_kind!r}"
        )
    stripped = copy.deepcopy(cfg_after)
    del stripped["head"]["kind"]
    if stripped != cfg_before:
        raise AssertionError(
            "backfill changed the config beyond head.kind — refusing to write"
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    EXPERIMENTS_DIR  = _REPO_ROOT / "experiments"
    CONFIG_FILENAMES = ("config.yaml", "config_run.yaml")
    HEAD_KIND        = "concat"      # every pre-existing run used the concat head
    DRY_RUN          = False

    head_kind_backfill(
        experiments_dir=EXPERIMENTS_DIR,
        config_filenames=CONFIG_FILENAMES,
        head_kind=HEAD_KIND,
        dry_run=DRY_RUN,
    )
