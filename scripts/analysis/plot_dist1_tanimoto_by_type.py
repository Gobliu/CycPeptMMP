"""Tanimoto similarity of single-edit pairs, split by which axis was edited.

``dis`` counts axis changes summed over all positions, so ``dis == 1`` means
exactly one position changed on exactly one axis — the cleanest matched
molecular pair the graphs contain. The axis that changed is the pair's type:

    stereo       D <-> L inversion at one position
    methyl       backbone N-methylation added or removed
    side_chain   the C-alpha substituent swapped
    main_chain   alpha-amino acid <-> peptoid (N-substituted glycine)

The question the figure answers is how much of a fingerprint's view of the
molecule each edit actually moves. A stereo flip changes no atoms and no bonds
— only chirality tags — so it is invisible to a fingerprint built without
``includeChirality``. Methylation adds one heavy atom. A side-chain or
main-chain change rewrites a larger neighbourhood. If Tanimoto cannot separate these, it is
not carrying the structural signal the pair model is being asked to learn.

Fingerprint: Morgan, radius 3, ``includeChirality=True``, SPARSE COUNT
(``GetSparseCountFingerprint``). Two reasons not to fold into a bit vector:

Multiplicity. A binary fingerprint records whether an environment is present,
not how often. These libraries are positional scans over a small monomer
alphabet — Faris is 234 peptides from 18 monomers over 9 positions — so the
SET of environments barely changes across a library while the COUNTS do. An
edit that slides the boundary of a run of identical residues introduces no new
environment at all, and a bit vector then sees almost nothing. Measured on
Kelly 6848 vs 6830 (a single D/L inversion): the bit vectors differ in 2 of
111 positions, Tanimoto 0.982, while 18 environments differ in multiplicity,
count Tanimoto 0.926. The bit version understated a perfectly ordinary edit by
an order of magnitude.

Collisions. Folding hashes distinct environments onto shared slots, which
biases similarity upward, and these pairs are near-identical so the whole
signal is a few features against a large shared background. Against a
65536-bit reference, fpSize 4096 runs +0.005 high with 23% of pairs off by
more than 0.01; 16384 gives +0.0009 and 3%. The sparse fingerprint does not
fold at all, so the question does not arise.
"""

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

# Wong colorblind-safe palette (project plotting convention), one hue per type,
# assigned in a fixed order so a type keeps its colour if the set changes.
_TYPE_COLOR = {
    "stereo":      "#0072B2",   # blue
    "methyl":      "#D55E00",   # vermillion
    "side_chain":  "#009E73",   # bluish green
    "main_chain": "#E69F00",    # orange
}
_GREY = "#666666"

_TITLE_FS = 18
_LABEL_FS = 16
_TICK_FS = 13
_ANNOT_FS = 13


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------
def dist1_tanimoto_figure(
    *,
    graph_dir: pathlib.Path,
    sources: tuple[str, ...],
    master_csv: pathlib.Path,
    radius: int,
    out_png: pathlib.Path,
) -> None:
    edges = _load_dist1_edges(graph_dir, sources)
    edges["tanimoto"] = _tanimoto(edges, master_csv, radius)
    _report(edges)

    order = [t for t in _TYPE_COLOR if (edges.type == t).any()]
    groups = [edges.loc[edges.type == t, "tanimoto"].values for t in order]

    fig, ax = plt.subplots(figsize=(11, 6.2))
    _panel_by_type(ax, groups, order, radius)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------
def _panel_by_type(ax, groups, order, radius: int) -> None:
    pos = np.arange(len(order))
    parts = ax.violinplot(groups, positions=pos, vert=False, widths=0.85,
                          showextrema=False, showmedians=False)
    for body, t in zip(parts["bodies"], order):
        body.set_facecolor(_TYPE_COLOR[t])
        body.set_alpha(0.35)
        body.set_edgecolor(_TYPE_COLOR[t])
        body.set_linewidth(1.5)
    # Median + IQR drawn on top: the violin shows shape, the box shows where
    # the mass actually sits, which matters when n differs 25-fold by type.
    bp = ax.boxplot(groups, positions=pos, vert=False, widths=0.16,
                    showfliers=False, patch_artist=True, medianprops=dict(color="white", lw=2))
    for box, t in zip(bp["boxes"], order):
        box.set_facecolor(_TYPE_COLOR[t])
        box.set_edgecolor(_TYPE_COLOR[t])
    for element in ("whiskers", "caps"):
        for line in bp[element]:
            line.set_color(_GREY)

    for i, (t, g) in enumerate(zip(order, groups)):
        ax.text(1.005, i, f"n = {len(g):,}\nmedian {np.median(g):.3f}",
                va="center", ha="left", fontsize=_ANNOT_FS - 1, color=_GREY)

    ax.set_yticks(pos)
    ax.set_yticklabels(order, fontsize=_LABEL_FS)
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Tanimoto similarity", fontsize=_LABEL_FS)
    ax.set_title(
        f"Single-edit pairs (dis = 1) by edited axis\n"
        f"Morgan radius {radius}, sparse COUNT fingerprint, includeChirality=True",
        fontsize=_TITLE_FS,
    )
    ax.tick_params(labelsize=_TICK_FS)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", alpha=0.45, lw=0.9, color=_GREY)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _load_dist1_edges(graph_dir: pathlib.Path, sources: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    for name in sources:
        d = pd.read_pickle(graph_dir / f"{name}_pair_graph.pkl")
        d = d[d.dis == 1].copy()
        malformed = [e for e in d.events if len(e) != 1 or len(e[0]["axes"]) != 1]
        if malformed:
            raise ValueError(
                f"{name}: {len(malformed)} dis==1 edges are not single-position "
                "single-axis — the type is then undefined"
            )
        d["type"] = [e[0]["axes"][0] for e in d.events]
        d["source"] = name
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _tanimoto(edges: pd.DataFrame, master_csv: pathlib.Path, radius: int) -> np.ndarray:
    """Tanimoto over unfolded Morgan COUNT fingerprints — no fpSize, no collisions."""
    smiles = _smiles_by_id(master_csv)
    pids = sorted(set(edges.id_i) | set(edges.id_j))
    missing = [p for p in pids if p not in smiles]
    if missing:
        raise KeyError(f"{len(missing)} peptide ids have no SMILES, e.g. {missing[:5]}")

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, includeChirality=True
    )
    fps = {}
    for p in pids:
        mol = Chem.MolFromSmiles(smiles[p])
        if mol is None:
            raise ValueError(f"SMILES failed to parse for peptide id {p}")
        fps[p] = gen.GetSparseCountFingerprint(mol)
    return np.array([DataStructs.TanimotoSimilarity(fps[i], fps[j])
                     for i, j in zip(edges.id_i, edges.id_j)])


def _smiles_by_id(master_csv: pathlib.Path) -> dict[int, str]:
    m = pd.read_csv(master_csv, low_memory=False)
    return dict(zip(m["ID"].astype(int), m["SMILES"]))


def _report(edges: pd.DataFrame) -> None:
    print(f"dis == 1 pairs: {len(edges):,}\n")
    g = edges.groupby("type")["tanimoto"]
    summary = pd.DataFrame({
        "n": g.size(), "mean": g.mean(), "median": g.median(),
        "min": g.min(), "max": g.max(), "std": g.std(),
    }).sort_values("median", ascending=False)
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
    n_one = int((edges.tanimoto >= 1.0).sum())
    print(f"\npairs at Tanimoto == 1.0 (fingerprint cannot tell them apart): {n_one}")
    if n_one:
        print(edges.loc[edges.tanimoto >= 1.0,
                        ["source", "type", "id_i", "id_j"]].to_string(index=False))


if __name__ == "__main__":
    GRAPH_DIR  = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
    SOURCES    = ("kelly", "townsend", "furukawa", "naylor", "wang",
                  "faris", "taechalertpaisarn")
    MASTER_CSV = _REPO_ROOT / "data" / "CycPeptMPDB_Peptide_All.csv"
    RADIUS     = 3
    OUT_PNG    = _REPO_ROOT / "experiments" / "_similarity" / "dist1_tanimoto_by_type.png"

    dist1_tanimoto_figure(
        graph_dir=GRAPH_DIR,
        sources=SOURCES,
        master_csv=MASTER_CSV,
        radius=RADIUS,
        out_png=OUT_PNG,
    )
