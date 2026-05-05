"""Build per-seed Kelly train/val/test splits and write a Kelly-only CSV.

Implements the split rules in
docs/design/mmp-architecture-and-sampling-design.md §6:

  - Per-component handling: split each connected component independently.
    Kelly has three components by HELM connectivity (L1; L2+L3 merged;
    L4).
  - Dense components (L1, L2+L3): random per-peptide 80/10/10 split.
  - Sparse components (L4): BFS slice-based holdout to guarantee that
    every held-out peptide has at least one same-side neighbor (i.e.,
    no R3-isolation). Test and val seeds rotate across splits so every
    L4 region appears in test in some split.

Output: kelly_data_split.csv with all 4D.csv columns for Kelly +
library / component / kelly_split_0..9 columns.
"""

import random
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR     = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH     = DATA_DIR / "CycPeptMPDB-4D.csv"
GRAPH_PATH   = DATA_DIR / "kelly_pair_graph.pkl"
OUT_CSV_PATH = DATA_DIR / "kelly_data_split.csv"

N_SPLITS   = 10
TEST_FRAC = 0.10
VAL_FRAC  = 0.10

# K-way partition parameters for sparse components (L4 only for Kelly).
# K_CLUSTERS = N_SPLITS so each cluster is exactly one split's test slice.
# VAL_OFFSET picks the val cluster ((split_k + offset) mod K). Offset 5
# with K=10 puts val and test as far apart as possible in the cluster
# rotation order.
L4_K_CLUSTERS = 10
L4_VAL_OFFSET = 5


# ---------------------------------------------------------------------------
# Library and component classification
# ---------------------------------------------------------------------------
def parse_library(name: str) -> str:
    if name.startswith("L1_"): return "L1"
    if name.startswith("L2_"): return "L2"
    if name.startswith("L3_"): return "L3"
    if name.startswith("L4_"): return "L4"
    raise ValueError(f"cannot parse Kelly library from name: {name!r}")


def component_of(library: str) -> str:
    """Map library -> connected-component label.

    L2 and L3 share HELM connectivity 3:R3-10:R2 so they form one
    component (213 peptides). L1 (1098) and L4 (85) are each their own
    component. See docs/design/data-analysis/kelly-summary.md.
    """
    if library == "L1":         return "L1"
    if library in ("L2", "L3"): return "L2L3"
    if library == "L4":         return "L4"
    raise ValueError(f"unknown library {library!r}")


# ---------------------------------------------------------------------------
# Split algorithms
# ---------------------------------------------------------------------------
def split_sizes(n: int) -> tuple[int, int, int]:
    """Return (n_train, n_val, n_test) for a target 80/10/10 of n peptides.

    Round-half-up on val and test (so 8.5 -> 9), then train absorbs the
    remainder.
    """
    n_test  = int(n * TEST_FRAC + 0.5)
    n_val   = int(n * VAL_FRAC  + 0.5)
    n_train = n - n_test - n_val
    if n_train <= 0:
        raise ValueError(f"component too small for 80/10/10 split: n={n}")
    return n_train, n_val, n_test


def random_split(pids: list[int], seed: int) -> tuple[set[int], set[int], set[int]]:
    """Random 80/10/10 split via deterministic shuffle. Returns (train, val, test)."""
    pids = list(pids)
    random.Random(seed).shuffle(pids)
    n_train, n_val, n_test = split_sizes(len(pids))
    test  = set(pids[:n_test])
    val   = set(pids[n_test:n_test + n_val])
    train = set(pids[n_test + n_val:])
    return train, val, test


def bfs_distance(seed: int, neighbors: dict[int, set[int]]) -> dict[int, int]:
    """Graph distance from `seed` to every reachable peptide via BFS."""
    dist = {seed: 0}
    queue = deque([seed])
    while queue:
        cur = queue.popleft()
        for nb in neighbors[cur]:
            if nb not in dist:
                dist[nb] = dist[cur] + 1
                queue.append(nb)
    return dist


def farthest_point_seeds(pids: list[int], k: int,
                         neighbors: dict[int, set[int]]) -> list[int]:
    """Pick `k` seed peptides via farthest-point sampling on graph distance.

    First seed is the lowest-ID peptide; each subsequent seed maximises
    its minimum graph distance to any already-chosen seed (ties broken
    by lower ID, so the result is deterministic).
    """
    sorted_pids = sorted(pids)
    seeds = [sorted_pids[0]]
    min_dist = bfs_distance(seeds[0], neighbors)
    while len(seeds) < k:
        candidate = max(
            (p for p in sorted_pids if p not in seeds),
            key=lambda p: (min_dist.get(p, -1), -p),
        )
        seeds.append(candidate)
        d_new = bfs_distance(candidate, neighbors)
        for p, d in d_new.items():
            if d < min_dist.get(p, float("inf")):
                min_dist[p] = d
    return seeds


def balanced_kway_partition(seeds: list[int],
                            neighbors: dict[int, set[int]],
                            pids_set: set[int]) -> dict[int, int]:
    """Partition `pids_set` into len(seeds) connected sub-clusters via
    round-robin BFS — each cluster expands by one neighbour per round so
    cluster sizes stay balanced. Returns {peptide_id: cluster_index}.
    """
    K = len(seeds)
    cluster_of = {s: i for i, s in enumerate(seeds)}
    queues = [deque([s]) for s in seeds]
    progress = True
    while progress and len(cluster_of) < len(pids_set):
        progress = False
        for i in range(K):
            while queues[i]:
                cur = queues[i][0]
                claimed = None
                # `sorted` for determinism across runs
                for nb in sorted(neighbors[cur]):
                    if nb in pids_set and nb not in cluster_of:
                        claimed = nb
                        break
                if claimed is not None:
                    cluster_of[claimed] = i
                    queues[i].append(claimed)
                    progress = True
                    break
                queues[i].popleft()
    if len(cluster_of) != len(pids_set):
        raise ValueError(
            f"K-way partition only covered {len(cluster_of)}/{len(pids_set)} "
            f"peptides — graph might not be connected within the component."
        )
    return cluster_of


def kway_split(pids: list[int],
               split_k: int,
               neighbors: dict[int, set[int]],
               k_clusters: int,
               val_offset: int) -> tuple[set[int], set[int], set[int]]:
    """K-way balanced BFS partition + per-split cluster assignment.

    Cluster `split_k` is test; cluster `(split_k + val_offset) mod k_clusters`
    is val; remaining clusters are train. Each peptide is in exactly one
    cluster, so test and val are automatically disjoint.
    """
    seeds = farthest_point_seeds(pids, k_clusters, neighbors)
    cluster_of = balanced_kway_partition(seeds, neighbors, set(pids))

    test_idx = split_k % k_clusters
    val_idx  = (split_k + val_offset) % k_clusters
    if test_idx == val_idx:
        raise ValueError(f"val_offset={val_offset} collides with test for split {split_k}.")

    test_set  = {p for p, c in cluster_of.items() if c == test_idx}
    val_set   = {p for p, c in cluster_of.items() if c == val_idx}
    train_set = {p for p, c in cluster_of.items() if c not in (test_idx, val_idx)}
    return train_set, val_set, test_set


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    df = pd.read_csv(CSV_PATH)
    kelly = df[df.Source == "2021_Kelly"].copy().reset_index(drop=True)
    print(f"Kelly peptides: {len(kelly)}")

    # Add library and component columns (used both for splitting and
    # exported in the output CSV).
    kelly["library"]   = kelly["Original_Name_in_Source_Literature"].apply(parse_library)
    kelly["component"] = kelly["library"].apply(component_of)

    # Build neighbor graph for BFS slicing.
    edges = pd.read_pickle(GRAPH_PATH)
    neighbors: dict[int, set[int]] = defaultdict(set)
    for u, v in zip(edges.id_i, edges.id_j):
        neighbors[u].add(v)
        neighbors[v].add(u)

    # Partition peptide IDs by component.
    pids_by_comp = {
        c: list(kelly.loc[kelly.component == c, "CycPeptMPDB_ID"])
        for c in ("L1", "L2L3", "L4")
    }
    for c, pids in pids_by_comp.items():
        n_train, n_val, n_test = split_sizes(len(pids))
        print(f"  {c}: n={len(pids)}  ->  train={n_train}, val={n_val}, test={n_test}")

    # Build per-split assignments. Use distinct base seeds per component
    # so the same RNG state doesn't bleed across L1 and L2+L3.
    SEED_BASE = {"L1": 1000, "L2L3": 2000}
    assignments: dict[int, dict[int, str]] = {}
    for k in range(N_SPLITS):
        assign: dict[int, str] = {}

        # L1 — random
        train, val, test = random_split(pids_by_comp["L1"], seed=SEED_BASE["L1"] + k)
        for p in train: assign[p] = "train"
        for p in val:   assign[p] = "val"
        for p in test:  assign[p] = "test"

        # L2+L3 — random
        train, val, test = random_split(pids_by_comp["L2L3"], seed=SEED_BASE["L2L3"] + k)
        for p in train: assign[p] = "train"
        for p in val:   assign[p] = "val"
        for p in test:  assign[p] = "test"

        # L4 — K-way balanced BFS partition.
        # See docs/design/mmp-architecture-and-sampling-design.md §6 for why
        # the principled algorithm picks cluster (not random) here: at
        # avg degree 32 and 10 % holdout, random splits leave 0–2
        # peptides per split without any same-side neighbour.
        train, val, test = kway_split(
            pids_by_comp["L4"], split_k=k, neighbors=neighbors,
            k_clusters=L4_K_CLUSTERS, val_offset=L4_VAL_OFFSET,
        )
        for p in train: assign[p] = "train"
        for p in val:   assign[p] = "val"
        for p in test:  assign[p] = "test"

        assignments[k] = assign

    # Add kelly_split_* columns
    for k in range(N_SPLITS):
        kelly[f"kelly_split_{k}"] = kelly["CycPeptMPDB_ID"].map(assignments[k])

    # Write output: every column from the master CSV (now Kelly-filtered)
    # plus library, component, and the 10 new split columns.
    kelly.to_csv(OUT_CSV_PATH, index=False)
    print(f"\nWrote {OUT_CSV_PATH}: {len(kelly)} rows, {len(kelly.columns)} columns.")

    # ---- Sanity checks ----
    print("\nPer-split split sizes and same-side-isolation counts:")
    print(f"{'split':>5} | {'L1 tr/va/te':>14} | {'L2L3 tr/va/te':>15} | "
          f"{'L4 tr/va/te':>14} | {'val_iso':>8} {'tst_iso':>8}")
    print('-' * 90)
    for k in range(N_SPLITS):
        col = f"kelly_split_{k}"
        a = dict(zip(kelly["CycPeptMPDB_ID"], kelly[col]))

        per_comp = {}
        for c in ("L1", "L2L3", "L4"):
            sub = [a[p] for p in pids_by_comp[c]]
            per_comp[c] = (sub.count("train"), sub.count("val"), sub.count("test"))

        # Isolation: any held-out peptide whose graph neighbors include none
        # in the same val/test set.
        val_iso = sum(1 for p, r in a.items() if r == "val"
                      and not any(a[nb] == "val"  for nb in neighbors[p]))
        tst_iso = sum(1 for p, r in a.items() if r == "test"
                      and not any(a[nb] == "test" for nb in neighbors[p]))

        l1, l23, l4 = per_comp["L1"], per_comp["L2L3"], per_comp["L4"]
        print(f"{k:>5} | "
              f"{l1[0]:>4}/{l1[1]:>3}/{l1[2]:>3} | "
              f"{l23[0]:>5}/{l23[1]:>3}/{l23[2]:>3} | "
              f"{l4[0]:>4}/{l4[1]:>3}/{l4[2]:>3} | "
              f"{val_iso:>8} {tst_iso:>8}")


if __name__ == "__main__":
    main()
