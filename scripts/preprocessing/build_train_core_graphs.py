"""Shrink one source's training pool to a dense core, one graph per split.

The seven-source comparison confounds library size with everything else that
differs between libraries. This driver varies size alone: it keeps a source's
validation and test peptides untouched and cuts its *training* peptides down to
a dense core of ``core_size``, so the test pools stay as large as they were.

Random subsampling would not do. Edges grow with the square of the peptide
count, so keeping a fraction f of peptides keeps about f^2 of the pairs and
drops edges per node by f: a random Kelly-100 lands near 3 edges per node,
sparser than Wang, which reintroduces the connectivity confound the d <= 7 run
removed. Peeling the lowest-degree peptide instead keeps the combinatorially
densest part of the library, which holds edges per node above every genuinely
small source in the benchmark.

The core is chosen per split, because train membership differs per split, so
the output is one pickle per (source, split). Dropping every edge incident to a
cut peptide is enough to remove it from both modes: Pair samples from edges,
and Single derives its peptide pool from the same edges via
``load_pair_graph_pids``.
"""

import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import DATA_DIR, SPLIT_CSV  # noqa: E402

SOURCE_LABELS = {"kelly": "2021_Kelly", "townsend": "2020_Townsend"}


def build_core_graphs(
    source_names: tuple[str, ...],
    core_size: int,
    split_csv: Path,
    graph_dir: Path,
    out_dir: Path,
) -> None:
    """Write ``<source>_pair_graph_core<N>_split<k>.pkl`` for every source and split."""
    unknown = [s for s in source_names if s not in SOURCE_LABELS]
    if unknown:
        raise KeyError(f"no source label for {unknown}; known: {sorted(SOURCE_LABELS)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    peptides = pd.read_csv(split_csv)

    for name in source_names:
        edges = pd.read_pickle(graph_dir / f"{name}_pair_graph.pkl")
        rows = peptides[peptides["Source"] == SOURCE_LABELS[name]]
        print(f"\n{name}: {len(rows)} peptides, {len(edges)} edges "
              f"({len(edges)/len(rows):.2f} per peptide)")
        print(f"  {'split':>5} {'train':>7} {'core':>6} {'core edges':>11} "
              f"{'edge/node':>10} {'kept edges':>11} {'dropped':>9}")
        for split_k in range(10):
            role = rows[f"strat_split_{split_k}"]
            train_pids = set(rows.loc[role == "train", "CycPeptMPDB_ID"].astype(int))
            core = dense_core(edges, train_pids, core_size)
            cut = train_pids - core
            kept = edges[~(edges["id_i"].astype(int).isin(cut)
                           | edges["id_j"].astype(int).isin(cut))].reset_index(drop=True)
            core_edges = len(induced_edges(kept, core))
            kept.to_pickle(out_dir / f"{name}_pair_graph_core{core_size}_split{split_k}.pkl")
            print(f"  {split_k:>5} {len(train_pids):>7} {len(core):>6} {core_edges:>11} "
                  f"{core_edges/max(len(core),1):>10.2f} {len(kept):>11} {len(edges)-len(kept):>9}")


def dense_core(edges: pd.DataFrame, train_pids: set[int], core_size: int) -> set[int]:
    """The ``core_size`` training peptides that stay most connected to each other.

    Greedy k-core peeling over the train-train subgraph: drop the peptide with
    the fewest surviving training partners, repeat until ``core_size`` remain.
    Ties go to the lowest peptide id, so the core is deterministic.
    """
    if len(train_pids) <= core_size:
        return set(train_pids)
    adjacency: dict[int, set[int]] = defaultdict(set)
    for i, j in zip(edges["id_i"].astype(int), edges["id_j"].astype(int)):
        if i in train_pids and j in train_pids:
            adjacency[i].add(j)
            adjacency[j].add(i)
    alive = set(train_pids)
    degree = {p: len(adjacency[p] & alive) for p in alive}
    while len(alive) > core_size:
        victim = min(alive, key=lambda p: (degree[p], p))
        alive.discard(victim)
        for neighbour in adjacency[victim]:
            if neighbour in alive:
                degree[neighbour] -= 1
    return alive


def induced_edges(edges: pd.DataFrame, pids: set[int]) -> pd.DataFrame:
    """The edges with both endpoints in ``pids``."""
    return edges[edges["id_i"].astype(int).isin(pids)
                 & edges["id_j"].astype(int).isin(pids)]


if __name__ == "__main__":
    SOURCE_NAMES = ("kelly", "townsend")
    CORE_SIZE = 100
    OUT_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D_core100")

    build_core_graphs(SOURCE_NAMES, CORE_SIZE, SPLIT_CSV, DATA_DIR, OUT_DIR)
