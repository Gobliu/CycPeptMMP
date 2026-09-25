"""Precompute the per-split atom-degree histogram that the ``pna`` backbone needs.

``torch_geometric.nn.PNAConv`` takes a ``deg`` tensor — ``deg[i]`` is the number
of atoms whose in-degree is ``i`` — and turns it into the fixed ``avg_deg``
constants that normalise its degree scalers. Those constants are statistics of
the training set, so they must be computed from training peptides only: a
histogram over all peptides would let val/test structure reach the model.

One histogram per split is written to ``data/pna_degree_histogram.json``:

    {"max_degree": 4,
     "splits": {"0": [0, 1234, ...], "1": [...], ...}}

The ``pna`` backbone block in a training config carries the list for its own
split under ``backbone.pna.deg``; ``run_sweep.py`` reads this file to fill it in
per split.
"""

import json
import pathlib
import sys
from collections import Counter

import torch

# Anchor the repo root via __file__ — imports and paths work from any cwd.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.loaders.peptide_table import PeptideTable
from src.loaders.pyg_loader import smiles_to_pyg_data


def main(split_csv: pathlib.Path, out_json: pathlib.Path, splits: list[int]) -> None:
    pid_to_degrees = peptide_degree_counts(split_csv)
    max_degree = max(d for counts in pid_to_degrees.values() for d in counts)
    print(f"{len(pid_to_degrees)} peptides featurised; max atom degree = {max_degree}")

    per_split = {}
    for split_k in splits:
        train_pids = PeptideTable(split_csv=split_csv, split_k=split_k).train_pids
        per_split[str(split_k)] = train_degree_histogram(
            train_pids, pid_to_degrees, max_degree,
        )
        n_atoms = sum(per_split[str(split_k)])
        print(f"  split {split_k}: {len(train_pids):5d} train peptides  "
              f"{n_atoms:7d} atoms  deg={per_split[str(split_k)]}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"max_degree": max_degree, "splits": per_split}, indent=2) + "\n"
    )
    print(f"\nWrote {out_json.relative_to(_REPO_ROOT)}")
    report_split_spread(per_split)


def train_degree_histogram(
    train_pids: list[int],
    pid_to_degrees: dict[int, Counter],
    max_degree: int,
) -> list[int]:
    """Sum per-peptide degree counts over the training peptides of one split."""
    histogram = [0] * (max_degree + 1)
    for pid in train_pids:
        if pid not in pid_to_degrees:
            raise KeyError(f"peptide {pid} is in train but was never featurised")
        for degree, count in pid_to_degrees[pid].items():
            histogram[degree] += count
    return histogram


def peptide_degree_counts(split_csv: pathlib.Path) -> dict[int, Counter]:
    """Featurise every peptide once; return ``pid -> Counter{degree: n_atoms}``.

    Featurising per split would repeat this ~10x over nearly the same peptides,
    so the split loop above reuses these counts instead.
    """
    # split_k only selects which role column is read; the peptide set it loads
    # is the same for every split, so any valid value works here.
    table = PeptideTable(split_csv=split_csv, split_k=0)
    counts: dict[int, Counter] = {}
    for pid, smiles in zip(table.peptides["CycPeptMPDB_ID"], table.peptides["SMILES"]):
        data = smiles_to_pyg_data(smiles)
        degrees = torch.bincount(data.edge_index[1], minlength=data.num_nodes)
        counts[int(pid)] = Counter(degrees.tolist())
    return counts


def report_split_spread(per_split: dict[str, list[int]]) -> None:
    """Print how much the normalised histogram moves across splits.

    PNAConv only reads ``deg`` through scalar averages, so near-identical
    splits mean the degree scalers are effectively split-independent — worth
    knowing before treating the per-split files as load-bearing.
    """
    fractions = [
        [count / sum(histogram) for count in histogram]
        for histogram in per_split.values()
    ]
    spread = [max(col) - min(col) for col in zip(*fractions)]
    print("Max-minus-min share per degree across splits: "
          + "  ".join(f"deg{i}={s:.5f}" for i, s in enumerate(spread)))


if __name__ == "__main__":
    SPLIT_CSV = _REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv"
    OUT_JSON = _REPO_ROOT / "data" / "pna_degree_histogram.json"
    SPLITS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    main(SPLIT_CSV, OUT_JSON, SPLITS)
