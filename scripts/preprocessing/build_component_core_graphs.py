"""Carve one scaffold family per split into a self-contained small source.

Cropping only a source's training pool leaves two confounds. Kelly and Townsend
each split into disjoint ring-closure classes that never pair with one another
(Kelly closes at residue 2, 3 or 4; Townsend is hexamer or heptamer), so a
greedy core always lands inside one class while the test set spans all of them
-- 37% of Townsend's test peptides were a scaffold absent from training. And
leaving the test set at full size gives a train:test ratio of 0.3:1 where every
real source sits near 8:1.

This builds the matched alternative: pick one class per split, peel a dense core
of ``CORE_SIZE`` inside it, and partition that core 8/1/1 into train, validation
and test. Both ends then come from one tight scaffold family.

The cores are NOT a stand-in for a genuinely small source, and the experiment is
not reported in the manuscript. A core's peptides were measured inside their
parent study, so they carry that study's calibration -- and the offset between
studies is the quantity pair mode exists to cancel. The design therefore varies
peptide count while holding fixed the variable the formulation acts on, and
cannot test whether source size drives the single-against-pair comparison. The
runs are kept for provenance.

Splits are allocated across classes in proportion to class size, and each split
peels its own core from a different random half of its class. Peeling the whole
class is near-deterministic -- there is one densest cluster and every seed finds
it, leaving seven of Kelly's splits sharing 77 of 80 peptides -- so the class is
subsampled first and the densest 80 of that subsample are kept. Variance across
splits then covers which 80 peptides were picked, not only how they were
partitioned.

Clamped peptides are dropped before peeling. Their value is a bound, not a
measurement, so every pair touching one is scored in the ``out_range`` bucket
and never reaches the in-range metrics this experiment compares; keeping them
would spend core slots on peptides the evaluation ignores.

Peptides outside the core keep their original role but vanish from both modes,
because the graph holds no edge touching them and ``load_pair_graph_pids``
derives the Single-mode peptide pool from the same edges.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import DATA_DIR, SPLIT_CSV  # noqa: E402
from src.loaders import clipped_endpoint_mask  # noqa: E402
from src.helm import parse_helm_connectivity  # noqa: E402

# source -> ring closure -> which splits draw their core from that class
SPLIT_ALLOCATION = {
    "kelly":    {"4:R3-10:R2": (0, 1, 2, 3, 4, 5, 6), "3:R3-10:R2": (7, 8), "2:R3-10:R2": (9,)},
    "townsend": {"1:R1-7:R2":  (0, 1, 2, 3, 4),       "1:R1-6:R2":  (5, 6, 7, 8, 9)},
}
SOURCE_LABELS = {"kelly": "2021_Kelly", "townsend": "2020_Townsend"}
ROLE_FRACTIONS = {"train": 8, "val": 1, "test": 1}
SUBSAMPLE_FRACTION = 0.5   # share of a ring class each split peels its core from


def build_component_cores(core_size: int, split_csv: Path, graph_dir: Path, out_dir: Path) -> None:
    """Write one graph per source and split, plus the split CSV that re-roles the cores."""
    out_dir.mkdir(parents=True, exist_ok=True)
    peptides = pd.read_csv(split_csv)
    peptides["ring"] = peptides.HELM.map(parse_helm_connectivity)

    for name, allocation in SPLIT_ALLOCATION.items():
        rows = peptides[peptides.Source == SOURCE_LABELS[name]]
        edges = pd.read_pickle(graph_dir / f"{name}_pair_graph.pkl")
        edges = edges[edges["dis"] <= 3]
        print(f"\n{name}")
        print(f"  {'split':>5} {'ring class':<14} {'class':>6} {'in-range':>9} {'core':>5} "
              f"{'edges':>7} {'edge/node':>10} {'train':>6} {'val':>4} {'test':>5}")
        for ring, splits in allocation.items():
            in_class = rows[rows.ring == ring]
            in_range = in_class[~clipped_endpoint_mask(in_class["PAMPA_norm"])]
            pool = set(in_range["CycPeptMPDB_ID"].astype(int))
            for split_k in splits:
                core = dense_core(edges, pool, core_size, split_k)
                roles = partition(core, split_k)
                kept = induced_edges(edges, core)
                kept.to_pickle(out_dir / f"{name}_pair_graph_core{core_size}_split{split_k}.pkl")
                for pid, role in roles.items():
                    peptides.loc[peptides.CycPeptMPDB_ID.astype(int) == pid,
                                 f"strat_split_{split_k}"] = role
                counts = pd.Series(list(roles.values())).value_counts()
                print(f"  {split_k:>5} {ring:<14} {len(in_class):>6} {len(pool):>9} "
                      f"{len(core):>5} {len(kept):>7} {len(kept)/len(core):>10.2f} "
                      f"{counts.get('train',0):>6} {counts.get('val',0):>4} "
                      f"{counts.get('test',0):>5}")

    peptides.drop(columns=["ring"]).to_csv(out_dir / "CycPeptMPDB-4D_7sources_core.csv", index=False)
    print(f"\nwrote {out_dir/'CycPeptMPDB-4D_7sources_core.csv'}")


def dense_core(edges: pd.DataFrame, pool: set[int], core_size: int, seed: int) -> set[int]:
    """The densest ``core_size`` peptides of a random subsample of ``pool``.

    Greedy peeling: drop the peptide with the fewest surviving partners, repeat.
    ``seed`` picks both the subsample and the order over equal-degree peptides,
    so two seeds peel toward different clusters of the same class. The subsample
    never falls below ``core_size``, which leaves the smallest class unsampled.
    """
    if len(pool) <= core_size:
        return set(pool)
    rng = np.random.default_rng(seed)
    n_sub = max(core_size, int(len(pool) * SUBSAMPLE_FRACTION))
    pool = set(rng.choice(sorted(pool), size=n_sub, replace=False).tolist())
    tiebreak = {p: float(k) for p, k in zip(sorted(pool), rng.permutation(len(pool)))}
    adjacency: dict[int, set[int]] = defaultdict(set)
    for i, j in zip(edges["id_i"].astype(int), edges["id_j"].astype(int)):
        if i in pool and j in pool:
            adjacency[i].add(j)
            adjacency[j].add(i)
    alive = set(pool)
    degree = {p: len(adjacency[p] & alive) for p in alive}
    while len(alive) > core_size:
        victim = min(alive, key=lambda p: (degree[p], tiebreak[p]))
        alive.discard(victim)
        for neighbour in adjacency[victim]:
            if neighbour in alive:
                degree[neighbour] -= 1
    return alive


def partition(core: set[int], split_k: int) -> dict[int, str]:
    """Split the core 8/1/1 into train, validation and test, seeded by ``split_k``."""
    order = np.random.default_rng(split_k).permutation(sorted(core))
    total = sum(ROLE_FRACTIONS.values())
    n_train = len(order) * ROLE_FRACTIONS["train"] // total
    n_val = len(order) * ROLE_FRACTIONS["val"] // total
    roles = {}
    for position, pid in enumerate(order):
        roles[int(pid)] = ("train" if position < n_train
                           else "val" if position < n_train + n_val else "test")
    return roles


def induced_edges(edges: pd.DataFrame, pids: set[int]) -> pd.DataFrame:
    """The edges with both endpoints in ``pids``."""
    return edges[edges["id_i"].astype(int).isin(pids)
                 & edges["id_j"].astype(int).isin(pids)].reset_index(drop=True)


if __name__ == "__main__":
    CORE_SIZE = 60
    OUT_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D_core60_5674")

    build_component_cores(CORE_SIZE, SPLIT_CSV, DATA_DIR, OUT_DIR)
