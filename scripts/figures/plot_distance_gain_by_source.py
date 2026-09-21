"""Pair-mode gain against edit distance, one line per source.

The benchmark models were trained on pairs at distance 1 to 3. The wide-cutoff
graph carries the same sources out to distance 6, and
``scripts/analysis/infer_dist6_edges.py`` scores those edges with the same
checkpoints. Plotting the gain against distance shows how far the pair head
stays ahead of the single-molecule model before the two peptides are too far
apart for the difference to be learnable.

Gain is single minus pair, so positive favours pair mode, on the per-edge
R2 test error over in-range pairs, in log P_app units. Each point is the mean
over the four backbones and the 10 splits; the bars are the standard error
over the 10 splits of the backbone-averaged gain. Kelly and Townsend are drawn
dashed: they are the two sources above 1,000 peptides, where pair mode trails
at every distance.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 7.5,
})

# perf key -> (label, Wong colour, marker, dashed)
SOURCES = [
    ("taechalertpaisarn", "Taechalert.", "#0072B2", "o", False),
    ("naylor",            "Naylor",      "#D55E00", "^", False),
    ("wang",              "Wang",        "#009E73", "s", False),
    ("faris",             "Faris",       "#CC79A7", "D", False),
    ("furukawa",          "Furukawa",    "#E69F00", "v", False),
    ("kelly",             "Kelly",       "#56B4E9", "P", True),
    ("townsend",          "Townsend",    "#000000", "X", True),
]
BACKBONES = {
    "chemprop":    "single_chemprop2d_7sources_h1024_cos1000",
    "gin_vn":      "single_gin_vn_7sources_h1024_cos1000",
    "graphgps":    "single_graphgps_lr3e4_7sources_h1024_cos1000",
    "attentivefp": "single_attentivefp_7sources_h1024_cos1000",
}
DIST6_DIR = _REPO_ROOT / "experiments" / "dist6_inference"
CLAMP_TOL = 1e-5
NORM_TO_LOGP = 2.0


def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path) -> None:
    """Draw the per-source gain curves and save them."""
    gains = gain_per_source_and_distance()
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=300)
    ax.axhline(0.0, color="#222222", linestyle="--", lw=0.9, zorder=1)

    for key, label, colour, marker, dashed in SOURCES:
        rows = gains[gains["source"] == key].sort_values("dis")
        by_dis = rows.groupby("dis")["gain"]
        mean, sem = by_dis.mean(), by_dis.std() / np.sqrt(by_dis.count())
        ax.errorbar(mean.index, mean.values, yerr=sem.values,
                    color=colour, marker=marker, markersize=5.0,
                    linestyle="--" if dashed else "-", linewidth=1.4,
                    markeredgecolor="#111111", markeredgewidth=0.5,
                    capsize=2.0, elinewidth=0.7, label=label, zorder=3)
        print(f"{label:>13s} " + "  ".join(f"d{d}:{v:+.3f}" for d, v in mean.items()))

    ax.axvspan(0.6, 3.4, color="#F2F2F2", zorder=0)
    ax.text(2.0, ax.get_ylim()[1], "trained on these distances", ha="center", va="top",
            fontsize=7.0, color="#666666")
    ax.set_xlabel("Pair distance $d$ (residue-level edits)", fontsize=9.0, fontweight="bold")
    ax.set_ylabel(r"Pair-mode gain, single $-$ pair ($\log P_{\mathrm{app}}$)",
                  fontsize=9.0, fontweight="bold")
    ax.set_xticks(range(1, 7))
    ax.tick_params(labelsize=8.0, direction="out", length=3.0, width=0.8, color="#333333")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax.set_axisbelow(False)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.8)
    ax.legend(loc="lower left", ncol=4, frameon=True, facecolor="white",
              edgecolor="#cccccc", fontsize=7.5, columnspacing=1.0, handletextpad=0.5)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"\nwrote\n  {out_png}\n  {out_pdf}")


def gain_per_source_and_distance() -> pd.DataFrame:
    """One row per (source, distance, split): gain averaged over the backbones."""
    peptides = pd.read_csv(_REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv")
    y_true = dict(zip(peptides["CycPeptMPDB_ID"], peptides["PAMPA_norm"]))

    frames = []
    for backbone, single_run in BACKBONES.items():
        edges = in_range_edges(backbone, y_true)
        for split, group in edges.groupby("split"):
            scored = score_one_split(group, split, single_run, peptides, y_true)
            per_cell = scored.groupby(["source", "dis"])[["err_single", "err_pair"]].mean()
            frames.append(per_cell.assign(split=split, backbone=backbone).reset_index())

    table = pd.concat(frames, ignore_index=True)
    table["gain"] = table["err_single"] - table["err_pair"]
    return table.groupby(["source", "dis", "split"], as_index=False)["gain"].mean()


def score_one_split(edges: pd.DataFrame, split: int, single_run: str,
                    peptides: pd.DataFrame, y_true: dict) -> pd.DataFrame:
    """Per-edge absolute error of both modes, in log P_app units."""
    roles = dict(zip(peptides["CycPeptMPDB_ID"], peptides[f"strat_split_{split}"]))
    train = {pid for pid, role in roles.items() if role == "train"}
    single = pd.read_csv(_REPO_ROOT / "experiments" / single_run / f"split{split}" / "run_0"
                         / "per_peptide_predictions.csv")
    y_pred = dict(zip(single["CycPeptMPDB_ID"], single["pred"]))

    anchor_is_i = edges["id_i"].isin(train)
    single_delta = np.where(anchor_is_i,
                            edges["y_i"] - edges["id_j"].map(y_pred),
                            edges["id_i"].map(y_pred) - edges["y_j"])
    truth = (edges["y_i"] - edges["y_j"]).to_numpy()
    return edges.assign(
        err_single=np.abs(single_delta - truth) * NORM_TO_LOGP,
        err_pair=np.abs(edges["delta_y_pred"].to_numpy() - truth) * NORM_TO_LOGP,
    )


def in_range_edges(backbone: str, y_true: dict) -> pd.DataFrame:
    """Wide-cutoff R2 test edges whose two peptides are both measured."""
    edges = pd.read_pickle(DIST6_DIR / f"{backbone}_r2_test.pkl")
    edges["y_i"] = edges["id_i"].map(y_true)
    edges["y_j"] = edges["id_j"].map(y_true)
    measured = (edges["y_i"].abs() < 1 - CLAMP_TOL) & (edges["y_j"].abs() < 1 - CLAMP_TOL)
    return edges[measured]


if __name__ == "__main__":
    FIGURE_STEM = "fig_distance_gain_by_source"

    for out_dir in (_REPO_ROOT / "figs", _REPO_ROOT / "manuscript" / "figures"):
        build_figure(out_dir / f"{FIGURE_STEM}.png", out_dir / f"{FIGURE_STEM}.pdf")
