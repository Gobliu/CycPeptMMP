"""Loader for the matched-molecular-pair graph training pipeline.

Reads (multi-source):
  - split_csv          : per-peptide table covering all sources, with
                         `strat_split_<k>` columns (train / val / test per
                         split) and SMILES. Canonical:
                         CycPeptMPDB-4D_postWuXi.csv.
  - one pair_graph.pkl per source: edge list (id_i < id_j) with pampa_diff,
                                   zone, events, etc.

Each source's pair_graph is filtered to its own `pair_dist_cutoff` (1 / 2 / 3
residue-distance levels) and the filtered edge sets are concatenated into a
single edge pool. See docs/data-analysis/peptide-pair-graph-summary.md for
why the cutoffs vary across sources (per-peptide degree balancing).

Produces:
  - smiles_lookup : {CycPeptMPDB_ID -> SMILES}
  - edge_pools    : {regime -> DataFrame of edges} for the five usable regimes
                    R1 / R2_val / R2_test / R3_val / R3_test
                    (val/test cross-edges are excluded).

See docs/design/mmp-architecture-and-sampling-design.md §6 for the regime
definitions and split semantics.
"""

import logging
import random
from pathlib import Path
from typing import Iterator

import pandas as pd
import torch
from chemprop.data import BatchMolGraph
from chemprop.data.molgraph import MolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem


# ---------------------------------------------------------------------------
# SMILES -> MolGraph (per-peptide cache) and BatchMolGraph (per-batch concat)
# ---------------------------------------------------------------------------
# Featurizer is state-free; share one module-level instance.
_FEATURIZER = SimpleMoleculeMolGraphFeaturizer()


def featurize_smiles_to_bmg(smiles_list: list[str]) -> BatchMolGraph:
    """Convert a list of SMILES strings into a single chemprop BatchMolGraph.

    Re-featurizes each SMILES on every call. For training / per-batch
    use, prefer the per-peptide MolGraph cache built by
    `PeptidePairGraphLoader` and then `BatchMolGraph(list_of_molgraphs)`
    — saves ~30–80 ms of RDKit + featurizer work per batch.
    """
    mol_graphs = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES: {smi!r}")
        mol_graphs.append(_FEATURIZER(mol))
    return BatchMolGraph(mol_graphs)


def _build_molgraph_cache(peptides: pd.DataFrame) -> dict[int, MolGraph]:
    """Pre-featurize every peptide's SMILES into a chemprop MolGraph once.

    `peptides` must have 'CycPeptMPDB_ID' and 'SMILES' columns. Returns
    a dict {peptide_id: MolGraph} that the sampler / eval can look up
    from instead of re-parsing SMILES every batch.
    """
    cache: dict[int, MolGraph] = {}
    for pid, smi in zip(peptides["CycPeptMPDB_ID"], peptides["SMILES"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES for peptide {pid}: {smi!r}")
        cache[int(pid)] = _FEATURIZER(mol)
    return cache


# ---------------------------------------------------------------------------
# Regime classification
# ---------------------------------------------------------------------------
# (role_i, role_j) -> regime label, or None for dropped (val<->test cross).
_REGIME = {
    ("train", "train"): "R1",
    ("train", "val"):   "R2_val",
    ("val",   "train"): "R2_val",
    ("train", "test"):  "R2_test",
    ("test",  "train"): "R2_test",
    ("val",   "val"):   "R3_val",
    ("test",  "test"):  "R3_test",
    ("val",   "test"):  None,   # dropped
    ("test",  "val"):   None,
}

REGIMES = ("R1", "R2_val", "R2_test", "R3_val", "R3_test")


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def _load_and_filter_source(src_name: str, graph_pkl: Path, pair_dist_cutoff: int) -> pd.DataFrame:
    """Load one source's pair-graph PKL, filter to dis <= pair_dist_cutoff, tag with `source` column."""
    edges = pd.read_pickle(graph_pkl)
    n_before = len(edges)
    edges = edges[edges["dis"] <= pair_dist_cutoff].reset_index(drop=True)
    edges["source"] = src_name
    logging.info(
        "  source %s: pair_dist_cutoff=%d -> %d edges (dropped %d with dis > %d)",
        src_name, pair_dist_cutoff, len(edges), n_before - len(edges), pair_dist_cutoff,
    )
    return edges


def _validate_sources(sources: dict[str, dict]) -> None:
    if not sources:
        raise ValueError("`sources` must be a non-empty dict of {source_name: {graph_pkl, pair_dist_cutoff}}")
    for name, cfg in sources.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"sources[{name!r}] must be a dict, got {type(cfg).__name__}")
        for k in ("graph_pkl", "pair_dist_cutoff"):
            if k not in cfg:
                raise ValueError(f"sources[{name!r}] missing required key {k!r}")
        cutoff = cfg["pair_dist_cutoff"]
        if cutoff not in (1, 2, 3):
            raise ValueError(
                f"sources[{name!r}].pair_dist_cutoff must be 1, 2, or 3; got {cutoff}"
            )


class PeptidePairGraphLoader:
    """Loads multi-source split CSV + per-source pair_graph PKLs and bucket edges by regime.

    Parameters
    ----------
    split_csv : Path
        Path to the multi-source per-peptide CSV (e.g. CycPeptMPDB-4D_postWuXi.csv)
        with `strat_split_<k>` columns and SMILES.
    sources : dict[str, dict]
        Mapping {source_name: {graph_pkl: Path | str, pair_dist_cutoff: int (1/2/3)}}.
        Each source's PKL is filtered to its own cutoff before edges are merged.
    split_k : int
        Which `strat_split_<k>` column to use, k in 0..9.
    """

    def __init__(
        self,
        split_csv: Path,
        sources: dict[str, dict],
        split_k: int,
    ):
        if not 0 <= split_k <= 9:
            raise ValueError(f"split_k must be in 0..9, got {split_k}")
        _validate_sources(sources)

        peptides = pd.read_csv(split_csv)

        logging.info("PeptidePairGraphLoader: loading %d source(s)...", len(sources))
        edge_frames = [
            _load_and_filter_source(name, Path(cfg["graph_pkl"]), cfg["pair_dist_cutoff"])
            for name, cfg in sources.items()
        ]
        edges = pd.concat(edge_frames, ignore_index=True, sort=False)
        logging.info("  combined edges across sources: %d", len(edges))

        # SMILES lookup
        if "SMILES" not in peptides.columns:
            raise KeyError("split csv missing 'SMILES' column")
        self.smiles_lookup: dict[int, str] = dict(
            zip(peptides["CycPeptMPDB_ID"], peptides["SMILES"])
        )
        # Pre-featurize every peptide's SMILES into a chemprop MolGraph once.
        # Sampler / evaluate_pool look up MolGraphs by id from this cache and
        # build a BatchMolGraph per batch — avoids RDKit + featurizer work in
        # the hot loop.
        logging.info(
            "PeptidePairGraphLoader: pre-featurising %d peptides...", len(peptides)
        )
        self.molgraph_lookup: dict[int, MolGraph] = _build_molgraph_cache(peptides)

        # Per-peptide role under split_k
        role_col = f"strat_split_{split_k}"
        if role_col not in peptides.columns:
            raise KeyError(f"split csv missing column {role_col!r}")
        roles: dict[int, str] = dict(
            zip(peptides["CycPeptMPDB_ID"], peptides[role_col])
        )
        bad_roles = set(roles.values()) - {"train", "val", "test"}
        if bad_roles:
            raise ValueError(f"unexpected role values in {role_col}: {bad_roles}")

        # Bucket edges by regime
        regimes_per_edge: list[str | None] = []
        for u, v in zip(edges["id_i"], edges["id_j"]):
            if u not in roles or v not in roles:
                raise KeyError(
                    f"edge ({u}, {v}) has endpoint not in peptide table"
                )
            regimes_per_edge.append(_REGIME[(roles[u], roles[v])])
        edges = edges.assign(regime=regimes_per_edge)

        self.edge_pools: dict[str, pd.DataFrame] = {
            r: edges[edges.regime == r].reset_index(drop=True) for r in REGIMES
        }
        n_dropped = edges.regime.isna().sum()

        # Per-peptide source membership (each peptide belongs to exactly one source
        # since pair edges are built within-source). Populated from the edges'
        # `source` column so the sampler can support target-vs-rest balancing.
        self.peptide_source: dict[int, str] = {}
        for src_name, id_i, id_j in zip(edges["source"], edges["id_i"], edges["id_j"]):
            self.peptide_source.setdefault(int(id_i), src_name)
            self.peptide_source.setdefault(int(id_j), src_name)

        self._split_k = split_k

        logging.info(
            "PeptidePairGraphLoader split=%d: %s; dropped (val<->test): %d",
            split_k,
            {r: len(p) for r, p in self.edge_pools.items()},
            int(n_dropped),
        )


# ---------------------------------------------------------------------------
# Edge batch sampler (R1 only)
# ---------------------------------------------------------------------------
class EdgeBatchSampler:
    """Iterate the R1 training-pool edges in batches.

    Yields ``(bmg_combined, idx_A, idx_B, delta_y)`` per batch where:
      - ``bmg_combined`` is a single ``BatchMolGraph`` carrying both
        sides of the batch in one pack — A peptides at positions
        ``[0, B)`` and B peptides at positions ``[B, 2*B)`` (B = number
        of pairs in the batch). One D-MPNN pass extracts features for
        all 2*B peptides at once.
      - ``idx_A`` / ``idx_B`` are 1-d ``LongTensor``s indexing into the
        per-peptide feature tensor produced by the backbone, so the
        training loop can pick out the A-side and B-side embeddings
        with a simple ``features[idx_A]`` / ``features[idx_B]``.
      - ``delta_y`` is a 1-d float tensor of ``pampa_diff`` values.

    Swap augmentation is **not** done here — the training step swaps
    the head's input ordering, no second backbone pass needed.

    With ``balance_by_zone=True`` each batch contains
    ``batch_size // 2`` edges from each of two buckets:
      - ``directional`` = ``NEG`` ∪ ``POS`` (|Δy| > τ);
      - ``HARD``        = |Δy| ≤ τ.
    NEG and POS are pooled because swap augmentation in
    ``train_one_epoch`` makes them symmetric: a NEG edge becomes a POS
    view (and vice versa) when forwarded as ``(B, A, −Δy)``, so balancing
    them separately at sampling time is redundant. Smaller bucket
    cycles. Epoch length is ``len(R1) // batch_size``.

    With ``balance_by_zone=False`` one __iter__ is one full uniform pass
    over the R1 pool.

    Optional ``sampler="node_uniform"`` overrides ``balance_by_zone`` and
    samples each batch slot by (1) deterministically cycling through
    peptides in shuffled order (without replacement at peptide level,
    reshuffled when the list is exhausted), (2) drawing an edge uniformly
    from the chosen peptide's incident edges (with replacement at edge
    level). Each peptide is visited exactly
    ``n_batches * batch_size / n_peptides`` times per epoch, equalising
    per-peptide backbone exposure regardless of source-degree imbalance.
    Edges within a high-degree peptide rotate stochastically across visits,
    so any given edge may be drawn 0, 1, or several times per epoch. Epoch
    length is fixed to ``len(R1) // batch_size`` so the backbone-step
    budget is comparable to the edge-uniform samplers.
    """

    def __init__(
        self,
        edges: pd.DataFrame,
        molgraph_lookup: dict[int, MolGraph],
        batch_size: int,
        balance_by_zone: bool,
        seed: int,
        sampler: str | None = None,
        peptide_source: dict[int, str] | None = None,
        target_source: str | None = None,
    ):
        # `sampler`, when set, takes precedence over `balance_by_zone`. Recognised values:
        #   "node_uniform"   — for each batch slot, sample a peptide uniformly from
        #                      those present in the R1 edge pool, then sample uniformly
        #                      from the edges incident to it. Equalises per-peptide
        #                      backbone exposure.
        #   "node_balanced_uniform" — half of each batch slot is drawn from the designated
        #                      target source's peptides (node-uniform within target),
        #                      the other half is drawn from all non-target peptides
        #                      (node-uniform within non-target). Used for the
        #                      Naylor-target experiment to give the small target
        #                      source 50% per-batch presence in cp-balanced-style.
        # `balance_by_zone` is ignored when a sampler is set.
        if len(edges) == 0:
            raise ValueError("EdgeBatchSampler: empty training-pool edges")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if sampler not in (None, "node_uniform", "node_balanced_uniform"):
            raise ValueError(
                f"EdgeBatchSampler: unknown sampler={sampler!r}; "
                f"supported: None (uses balance_by_zone), 'node_uniform', 'node_balanced_uniform'"
            )
        if sampler == "node_balanced_uniform":
            if target_source is None:
                raise ValueError("sampler='node_balanced_uniform' requires target_source to be set")
            if peptide_source is None:
                raise ValueError("sampler='node_balanced_uniform' requires peptide_source mapping")
            if batch_size % 2 != 0:
                raise ValueError(
                    f"batch_size must be divisible by 2 for node_balanced_uniform sampling; got {batch_size}"
                )

        self._edges = edges.reset_index(drop=True)
        self._molgraph_lookup = molgraph_lookup
        self._batch_size = batch_size
        self._balance_by_zone = balance_by_zone
        self._sampler = sampler
        self._seed = seed
        self._rng = random.Random(seed)
        self._peptide_source = peptide_source
        self._target_source = target_source

        if sampler in ("node_uniform", "node_balanced_uniform"):
            # Build peptide -> list of incident edge indices over the R1 pool.
            pep_to_edges: dict[int, list[int]] = {}
            for idx, row in self._edges.iterrows():
                for pid in (int(row["id_i"]), int(row["id_j"])):
                    pep_to_edges.setdefault(pid, []).append(idx)
            self._pep_to_edges = pep_to_edges
            self._peptides = list(pep_to_edges.keys())
            # Epoch length matches the edge-uniform pool size so backbone-step
            # budget is comparable to the existing samplers.
            self._n_batches = len(self._edges) // batch_size
            if sampler == "node_balanced_uniform":
                target_pep = [p for p in self._peptides if peptide_source.get(p) == target_source]
                other_pep  = [p for p in self._peptides if peptide_source.get(p) != target_source]
                if not target_pep:
                    raise ValueError(
                        f"node_balanced_uniform: no R1-pool peptides found for target_source={target_source!r}"
                    )
                if not other_pep:
                    raise ValueError(
                        f"node_balanced_uniform: no R1-pool peptides outside target_source={target_source!r}"
                    )
                self._target_pep = target_pep
                self._other_pep  = other_pep
                self._per_half = batch_size // 2
                # Match per-peptide visit count to what node_uniform on the
                # full pool would give for any one peptide. Without this cap,
                # node_balanced_uniform with a small target source would visit each
                # target peptide ~ (n_other / n_target) more times per epoch
                # than node_uniform's average — over-saturating the small
                # source and inducing extreme epoch-1 overfit. Cap below
                # restores node_uniform-equivalent target-side exposure.
                avg_visits_per_peptide = batch_size * (len(self._edges) // batch_size) // len(self._peptides)
                self._n_batches = max(1, avg_visits_per_peptide * len(target_pep) // self._per_half)
        elif balance_by_zone:
            if batch_size % 2 != 0:
                raise ValueError(
                    f"batch_size must be divisible by 2 for balanced sampling; got {batch_size}"
                )
            self._per_bucket = batch_size // 2
            directional_mask = self._edges.zone.isin(("NEG", "POS"))
            self._bucket_indices: dict[str, list[int]] = {
                "directional": list(self._edges.index[directional_mask]),
                "HARD":        list(self._edges.index[self._edges.zone == "HARD"]),
            }
            for b, idx in self._bucket_indices.items():
                if not idx:
                    raise ValueError(
                        f"R1 pool has no '{b}' edges; cannot use balanced sampling"
                    )
            self._n_batches = len(self._edges) // batch_size

    def __iter__(self) -> Iterator:
        if self._sampler == "node_uniform":
            yield from self._iter_node_uniform()
        elif self._sampler == "node_balanced_uniform":
            yield from self._iter_node_balanced_uniform()
        elif self._balance_by_zone:
            yield from self._iter_balanced()
        else:
            yield from self._iter_uniform()

    def __len__(self) -> int:
        if self._sampler in ("node_uniform", "node_balanced_uniform"):
            return self._n_batches
        if self._balance_by_zone:
            return self._n_batches
        return (len(self._edges) + self._batch_size - 1) // self._batch_size

    # -------- internal --------
    def _iter_uniform(self):
        order = list(self._edges.index)
        self._rng.shuffle(order)
        for start in range(0, len(order), self._batch_size):
            yield self._build_batch(order[start:start + self._batch_size])

    def _iter_balanced(self):
        cycled = {b: self._cycle(idx) for b, idx in self._bucket_indices.items()}
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for b in ("directional", "HARD"):
                for _ in range(self._per_bucket):
                    batch_idx.append(next(cycled[b]))
            self._rng.shuffle(batch_idx)
            yield self._build_batch(batch_idx)

    def _iter_node_uniform(self):
        """Per batch slot: deterministically rotate through peptides in
        shuffled order (without replacement at peptide level), then sample
        uniformly from the chosen peptide's incident edges (with replacement
        at edge level). The peptide cycler reshuffles when the list is
        exhausted, so over the epoch each peptide is visited exactly
        ``n_batches * batch_size / n_peptides`` times — equal per-peptide
        backbone exposure regardless of degree. Edges within a high-degree
        peptide are still randomly sampled across visits, so any given edge
        may be drawn 0, 1, or several times per epoch."""
        pep_cycle = self._cycle(self._peptides)
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for _ in range(self._batch_size):
                p = next(pep_cycle)
                e = self._rng.choice(self._pep_to_edges[p])
                batch_idx.append(e)
            yield self._build_batch(batch_idx)

    def _iter_node_balanced_uniform(self):
        """Half of each batch is sampled node-uniformly from the target-source
        peptides; the other half is sampled node-uniformly from all non-target
        peptides. Within each half, the cycler rotates through the relevant
        peptide list (reshuffled each cycle); an incident edge is then drawn
        uniformly from the chosen peptide. Used when the experimental design
        requires a small target source to receive 50% per-batch presence
        regardless of source-size imbalance (Naylor-target balanced-50/50 case).
        """
        target_cycle = self._cycle(self._target_pep)
        other_cycle  = self._cycle(self._other_pep)
        for _ in range(self._n_batches):
            batch_idx: list[int] = []
            for _ in range(self._per_half):
                p = next(target_cycle)
                batch_idx.append(self._rng.choice(self._pep_to_edges[p]))
            for _ in range(self._per_half):
                p = next(other_cycle)
                batch_idx.append(self._rng.choice(self._pep_to_edges[p]))
            self._rng.shuffle(batch_idx)
            yield self._build_batch(batch_idx)

    def _cycle(self, idx_list: list[int]) -> Iterator[int]:
        """Infinite stream over `idx_list`, reshuffled each cycle."""
        local_rng = random.Random(self._rng.random())
        while True:
            order = list(idx_list)
            local_rng.shuffle(order)
            yield from order

    def _build_batch(self, batch_idx: list[int]):
        rows = self._edges.loc[batch_idx]
        # A peptides at positions [0, n); B peptides at [n, 2n).
        # Reuses cached per-peptide MolGraphs — only the BatchMolGraph
        # concatenation work happens per batch.
        mol_graphs = (
            [self._molgraph_lookup[int(pid)] for pid in rows["id_i"]]
            + [self._molgraph_lookup[int(pid)] for pid in rows["id_j"]]
        )
        bmg_combined = BatchMolGraph(mol_graphs)
        n = len(rows)
        idx_A = torch.arange(0, n,     dtype=torch.long)
        idx_B = torch.arange(n, 2 * n, dtype=torch.long)
        delta_y = torch.tensor(rows["pampa_diff"].values, dtype=torch.float32)
        return bmg_combined, idx_A, idx_B, delta_y
