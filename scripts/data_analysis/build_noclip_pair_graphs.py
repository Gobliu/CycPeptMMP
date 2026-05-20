"""Build ``*_noclip_pair_graph.pkl`` from existing ``*_pair_graph.pkl``.

Drops every pair edge whose endpoint is a clipped peptide
(``|PAMPA_norm| == 1.0``). PAMPA values were clipped to ``[-1, 1]`` at
CSV-prep time; a pair edge with a clipped endpoint has a ``pampa_diff``
that is a lower bound on the true Delta_y rather than its true value. Pair
training that wants to avoid this lower-bound bias points its config's
``data.sources.<src>.graph_pkl`` at the noclip variant.

The clipping filter is purely offline and per-source. The Pair training
loader (``src.pair_edge_sampler.load_edge_pools``) is unaware — it reads
whichever PKL the config points at.

Reproduces the on-disk noclip PKLs exactly:
    kelly:    58,949 -> 57,640 edges  (drops 1,309 clipped-touching)
    (matching counts confirmed for each source).
"""

import pathlib

import pandas as pd


_DATA_DIR = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")

# Master peptide table — source of truth for ``PAMPA_norm``. Same CSV used
# by all Pair training configs.
_PEPTIDE_CSV = _DATA_DIR / "CycPeptMPDB-4D_postWuXi.csv"

# Sources whose pair graphs participate in the noclip multi-source sweeps.
# Add a source here when its ``<src>_pair_graph.pkl`` exists and you want
# a parallel noclip variant.
_SOURCES = ("kelly", "townsend", "furukawa", "naylor", "wang")


def main() -> None:
    if not _PEPTIDE_CSV.exists():
        raise FileNotFoundError(f"missing peptide CSV: {_PEPTIDE_CSV}")
    peptides = pd.read_csv(_PEPTIDE_CSV)
    for col in ("CycPeptMPDB_ID", "PAMPA_norm"):
        if col not in peptides.columns:
            raise KeyError(f"{_PEPTIDE_CSV} missing required column {col!r}")

    clipped_pids: set[int] = set(
        peptides.loc[peptides["PAMPA_norm"].abs() == 1.0, "CycPeptMPDB_ID"]
        .astype(int)
        .tolist()
    )
    print(
        f"clipped peptides (|PAMPA_norm| == 1.0): "
        f"{len(clipped_pids)} / {len(peptides)}"
    )

    for src in _SOURCES:
        full_pkl   = _DATA_DIR / f"{src}_pair_graph.pkl"
        noclip_pkl = _DATA_DIR / f"{src}_noclip_pair_graph.pkl"
        if not full_pkl.exists():
            raise FileNotFoundError(f"missing input PKL: {full_pkl}")

        edges = pd.read_pickle(full_pkl)
        for col in ("id_i", "id_j"):
            if col not in edges.columns:
                raise KeyError(f"{full_pkl} missing required column {col!r}")

        n_before = len(edges)
        keep = ~(
            edges["id_i"].astype(int).isin(clipped_pids)
            | edges["id_j"].astype(int).isin(clipped_pids)
        )
        edges_noclip = edges[keep].reset_index(drop=True)
        n_after = len(edges_noclip)

        edges_noclip.to_pickle(noclip_pkl)
        print(
            f"  {src:>10}: {n_before:>6} -> {n_after:>6} edges "
            f"(dropped {n_before - n_after} touching a clipped peptide) "
            f"-> {noclip_pkl.name}"
        )

    print("done")


if __name__ == "__main__":
    main()
