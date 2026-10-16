"""Prediction error against the anchor-based uncertainty score, one panel per backbone.

Pair mode rebuilds a peptide's value from every training anchor it has, and the
standard error of their mean is a free uncertainty score. This figure asks whether
that score tracks the error it is meant to predict.

Figure 5b already shows the same quantities as five quintile means per
backbone. Here the full point cloud is drawn as a hexbin, with the quintile
cloud drawn as a hexbin, so the reader sees how much scatter sits behind the
coefficient: the
rank correlation is real and significant everywhere, but it is weak, and a low
score does not promise a small error for any single peptide.

The two axes carry different ranges because the score is far smaller than the
error it predicts -- median sigma runs 0.006 to 0.021 log Papp against a median
error of 0.19 to 0.22, and the quintile means reach 0.44. Read as an absolute
estimate of the error, sigma is therefore badly under-scaled; it is useful as
a ranking, which is what the Spearman coefficient measures.

Peptides with one anchor have no score and are excluded, as the Methods says.
Censored peptides stay out too, since their error is measured against a bound.

Saves manuscript/figures/sfig1_error_vs_uncertainty.{png,pdf} and the same under figs/.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "figures"))

from plot_fig3_gain_by_source import _BACKBONE_INFO  # noqa: E402
from src.data_paths import SPLIT_CSV  # noqa: E402
from src.metrics import load_pair_predictions, reconstruct_from_anchors  # noqa: E402

_N_SPLITS = 10
_NORM_TO_LOGP = 2.0
# log Papp. The score is an order of magnitude smaller than the error it
# predicts, so the two axes cannot share a range: sigma reaches 0.03 to 0.06 at
# the 99th percentile across backbones, the error 2.24.
_SIGMA_MAX = 0.06
_ERROR_MAX = 1.00

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 9.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
})


def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path) -> None:
    """Draw one hexbin panel per backbone and write the PNG and PDF."""
    clouds = {name: error_vs_uncertainty(pair_dir)
              for name, _, _, _, pair_dir, _ in _BACKBONE_INFO}

    # 6.3 in is \textwidth on A4 with 2.5 cm margins, so the figure prints 1:1.
    fig, grid = plt.subplots(2, 3, figsize=(6.3, 4.4), sharex=True, sharey=True,
                             layout="constrained")
    axes, spare = grid.ravel()[:len(_BACKBONE_INFO)], grid.ravel()[-1]
    mesh = None
    for ax, (name, full, _, _, _, _) in zip(axes, _BACKBONE_INFO):
        mesh = panel(ax, clouds[name], full)
    spare.axis("off")
    fig.colorbar(mesh, ax=spare, location="left", fraction=0.4, pad=0.02,
                 label="peptides per bin")

    fig.supxlabel(r"Uncertainty score $\sigma_q$  (log $P_{\mathrm{app}}$)", fontsize=9.5)
    fig.supylabel(r"Absolute error  (log $P_{\mathrm{app}}$)", fontsize=9.5)
    for path in (out_png, out_pdf):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")


def panel(ax, cloud: pd.DataFrame, title: str):
    """Hexbin of the point cloud, annotated with the Spearman coefficient."""
    inside = cloud[(cloud.sigma <= _SIGMA_MAX) & (cloud.abs_err <= _ERROR_MAX)]
    # Viridis, as PADRE's Figure 3a draws the same plot. A linear count scale:
    # a log one spreads colour across the sparse tail and hides that almost
    # every peptide sits in one tight core.
    mesh = ax.hexbin(inside.sigma, inside.abs_err, gridsize=26, cmap="viridis",
                     mincnt=1, linewidths=0.0,
                     extent=(0.0, _SIGMA_MAX, 0.0, _ERROR_MAX), zorder=2)

    rho, _ = stats.spearmanr(cloud.sigma, cloud.abs_err)
    ax.text(0.96, 0.96, rf"$\rho = {rho:+.3f}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.0, color="#222222", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85,
                      boxstyle="round,pad=0.25"))
    ax.set_title(title, fontsize=9.0, pad=4, color="#333333")
    ax.set_xlim(0.0, _SIGMA_MAX)
    ax.set_ylim(0.0, _ERROR_MAX)
    _style(ax)
    return mesh


def error_vs_uncertainty(pair_dir: str) -> pd.DataFrame:
    """One row per multi-anchor test peptide and split: its score and its error."""
    peptides = pd.read_csv(SPLIT_CSV)
    frames = []
    for split_i in range(_N_SPLITS):
        run = _REPO_ROOT / "experiments" / pair_dir / f"split{split_i}" / "run_0"
        recon = reconstruct_from_anchors(load_pair_predictions(run), peptides,
                                         split_i, regime="R2_test")
        recon = recon[recon["n_anchors"] >= 2]
        frames.append(pd.DataFrame({
            "sigma": recon["sigma"].to_numpy() * _NORM_TO_LOGP,
            "abs_err": np.abs(recon["y_pred"] - recon["y_true"]) * _NORM_TO_LOGP,
        }))
    return pd.concat(frames, ignore_index=True)


def _style(ax) -> None:
    ax.grid(True, linestyle=":", alpha=0.4, color="#888888", lw=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.8)
    ax.tick_params(direction="in", length=3.0, width=0.8, color="#333333")


if __name__ == "__main__":
    for directory in (_REPO_ROOT / "manuscript" / "figures", _REPO_ROOT / "figs"):
        build_figure(directory / "sfig1_error_vs_uncertainty.png",
                     directory / "sfig1_error_vs_uncertainty.pdf")
