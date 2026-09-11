"""Distribution of the training signal: signed Delta and the confidence it implies.

Pure data analysis — no model involved. For a pair-graph edge the measured
difference is ``Delta = pampa_i - pampa_j``, and the project's noise model turns
it into a directional confidence

    s = Phi(Delta / SE_DIFF),   SE_DIFF = 0.13

the same map that builds the soft training label in
``src/pair_significance_loss.py::soft_significance_label``.

**Every edge is counted twice, once in each orientation** — ``(i, j)`` with
``+Delta`` and ``(j, i)`` with ``-Delta``. That is not padding: the swap-augmented
loss scores each pair in both orders, against ``t`` and ``1 - t``
(``pair_significance_loss``), so the doubled set is literally the label
distribution training sees. It also removes the arbitrary edge orientation —
which peptide is stored as ``i`` is a sorting artifact (``id_i > id_j``), and the
resulting 52/48 direction split is an artifact of that, not chemistry. After
doubling, both panels are exactly symmetric by construction.

The figure asks what the map does to the data:

    (a) how signed Delta is distributed
    (b) the confidence distribution it produces

The point of putting them side by side is that (a) is smooth and (b) is not.
Phi is plotted nowhere — it is a known analytic curve carrying no information
about the peptides, and the two facts a reader needs from it are stated here
instead: ``tau = 0.21`` maps to Phi = 0.947, and the map is saturated by
|Delta| ~ 0.4. So a wide range of genuinely different effect sizes all collapse
onto "certain", and every pair counted as a real difference already sits inside
the top 5% of the confidence scale.

Densities are Gaussian KDEs with boundary reflection. Both variables have hard
supports (Delta in [-2, 2], s in [0, 1]) with mass piled against the edges, so a
plain KDE would leak that mass outside the support and flatten exactly the
feature the figure is about.

Edges come from a single split's saved predictions, which carry one row per graph
edge (the ``delta_y_true`` column). Only the measured difference is read; the
model's own ``confidence`` column is ignored. Note the significance runs' loader
already dropped clipped-endpoint edges inside the noise threshold via
``data.clamp_min_absdiff``, so this is the edge set training actually sees.
"""

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import gaussian_kde

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

# Wong colorblind-safe palette (project plotting convention).
_BLUE = "#0072B2"
_VERMILLION = "#D55E00"
_GREY = "#666666"

_TITLE_FS = 18
_LABEL_FS = 16
_TICK_FS = 13
_ANNOT_FS = 13

_DELTA_MAX = 2.0        # |pampa_i - pampa_j| with pampa in [-1, 1]
_GRID_N = 600


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------
def delta_confidence_figure(
    *,
    predictions_pkl: pathlib.Path,
    se_diff: float,
    tau: float,
    out_png: pathlib.Path,
) -> None:
    """Write the 2-panel Delta / confidence figure over swap-doubled edges."""
    delta = signed_delta_with_swap(predictions_pkl)
    conf = ndtr(delta / se_diff)
    tau_conf = float(ndtr(tau / se_diff))

    n_real = int((np.abs(delta) > tau).sum())
    n_tie = len(delta) - n_real

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.3))
    _panel_delta_density(axes[0], delta, tau)
    _panel_confidence_density(axes[1], conf, tau_conf)

    # State the doubling on the figure itself: both panels are symmetric by
    # construction, and a reader who does not know why would read the symmetry
    # as a property of the peptides rather than of the counting. The split at
    # tau is the headline count the figure exists to justify.
    fig.suptitle(
        f"Each pair counted twice, once per direction: $(i, j)$ with $+\\Delta$ and "
        f"$(j, i)$ with $-\\Delta$   —   {len(delta):,} rows from {len(delta) // 2:,} edges\n"
        f"$|\\Delta| \\leq {tau}$ (within noise): {n_tie:,} rows ({n_tie / len(delta):.1%})"
        f"      $|\\Delta| > {tau}$ (real difference): {n_real:,} rows "
        f"({n_real / len(delta):.1%})",
        fontsize=_ANNOT_FS + 1, color=_GREY, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

    _report(delta, conf, tau, tau_conf, out_png)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def _panel_delta_density(ax, delta: np.ndarray, tau: float) -> None:
    grid = np.linspace(-_DELTA_MAX, _DELTA_MAX, _GRID_N)
    density = reflected_kde(delta, grid, lo=-_DELTA_MAX, hi=_DELTA_MAX)
    ax.fill_between(grid, density, color=_BLUE, alpha=0.35, lw=0)
    ax.plot(grid, density, color=_BLUE, lw=2.5)
    for x in (-tau, tau):
        ax.axvline(x, color=_VERMILLION, lw=2, ls="--")
    ax.set_xlim(-_DELTA_MAX, _DELTA_MAX)
    ax.set_ylim(bottom=0.0)
    ax.set_xticks([-2.0, -1.0, 0.0, 1.0, 2.0])
    ax.set_title("(a) measured difference", fontsize=_TITLE_FS)
    ax.set_xlabel("$\\Delta$ = pampa$_i$ - pampa$_j$", fontsize=_LABEL_FS)
    ax.set_ylabel("density", fontsize=_LABEL_FS)
    # Headroom above the peak, then both notes in axes fraction near the top —
    # the only clear band. The peak is central and both tails hug the axis, so
    # mid-height and low-left placements cross the curve.
    ax.set_ylim(top=ax.get_ylim()[1] * 1.30)
    ax.annotate(
        "symmetric by construction:\nevery edge appears as $+\\Delta$ and $-\\Delta$",
        xy=(0.02, 0.97), xycoords="axes fraction", va="top",
        color=_GREY, fontsize=_ANNOT_FS - 1,
    )
    ax.annotate(
        f"$\\pm\\tau$ = {tau}", xy=(0.63, 0.97), xycoords="axes fraction", va="top",
        color=_VERMILLION, fontsize=_ANNOT_FS,
    )
    _style(ax)


def _panel_confidence_density(ax, conf: np.ndarray, tau_conf: float) -> None:
    grid = np.linspace(0.0, 1.0, _GRID_N)
    density = reflected_kde(conf, grid, lo=0.0, hi=1.0)
    ax.fill_between(grid, density, color=_BLUE, alpha=0.35, lw=0)
    ax.plot(grid, density, color=_BLUE, lw=2.5)
    for x in (1.0 - tau_conf, tau_conf):
        ax.axvline(x, color=_VERMILLION, lw=2, ls="--")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title("(b) implied confidence", fontsize=_TITLE_FS)
    ax.set_xlabel("$s = \\Phi(\\Delta\\,/\\,SE)$", fontsize=_LABEL_FS)
    ax.set_ylabel("density", fontsize=_LABEL_FS)
    ax.annotate(
        f"$\\pm\\tau$ -> {1 - tau_conf:.3f} / {tau_conf:.3f}",
        xy=(0.5, ax.get_ylim()[1] * 0.9), ha="center",
        color=_VERMILLION, fontsize=_ANNOT_FS,
    )
    ax.annotate(
        "symmetric by construction:\n$s$ and $1 - s$ both present",
        xy=(0.30, 0.72), xycoords="axes fraction",
        color=_GREY, fontsize=_ANNOT_FS - 1,
    )
    _style(ax)


def _style(ax) -> None:
    ax.tick_params(labelsize=_TICK_FS)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", axis="both", alpha=0.45, lw=0.9, color=_GREY)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Density estimate
# ---------------------------------------------------------------------------
def reflected_kde(
    samples: np.ndarray, grid: np.ndarray, *, lo: float, hi: float
) -> np.ndarray:
    """Gaussian KDE on [lo, hi], with the mass reflected back in at both bounds.

    A plain KDE spreads probability past a hard support boundary, which here
    would smear the pile-up at s = 0 and s = 1 outward and shrink the very
    feature being plotted. Adding the estimate evaluated at the mirrored points
    ``2*lo - x`` and ``2*hi - x`` puts that leaked mass back inside.
    """
    kde = gaussian_kde(samples)
    return kde(grid) + kde(2.0 * lo - grid) + kde(2.0 * hi - grid)


# ---------------------------------------------------------------------------
# Data + console summary
# ---------------------------------------------------------------------------
def signed_delta_with_swap(predictions_pkl: pathlib.Path) -> np.ndarray:
    """``delta_y_true`` for both orientations of every edge: [+Delta, -Delta]."""
    df = pd.read_pickle(predictions_pkl)
    delta = df["delta_y_true"].to_numpy(dtype=float)
    return np.concatenate([delta, -delta])


def _report(delta, conf, tau: float, tau_conf: float, out_png: pathlib.Path) -> None:
    decisive = np.abs(delta) > tau
    extreme = (conf > 0.99) | (conf < 0.01)
    print(f"rows (swap-doubled)          {len(delta)}   [{len(delta) // 2} edges]")
    print(f"|Delta| <= tau ({tau})         {(~decisive).sum()}  ({(~decisive).mean():.1%})"
          f"   [{(~decisive).sum() // 2} edges]")
    print(f"|Delta| > tau ({tau})          {decisive.sum()}  ({decisive.mean():.1%})"
          f"   [{decisive.sum() // 2} edges]")
    print(f"Phi(tau/SE)                  {tau_conf:.4f}")
    print(f"mean signed Delta            {delta.mean():+.3e}   (0 by construction)")
    print(f"confidence beyond 0.99/0.01  {extreme.sum()}  ({extreme.mean():.1%})")
    print(f"  of the decisive edges      {extreme[decisive].mean():.1%}")
    print(f"median |Delta|               {np.median(np.abs(delta)):.3f}")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    PREDICTIONS_PKL = (
        _REPO_ROOT / "experiments" / "pair_chemprop_sig_clip_ep3000"
        / "split0" / "run_0" / "per_pair_predictions.pkl"
    )
    SE_DIFF = 0.13
    TAU = 0.21
    OUT_PNG = _REPO_ROOT / "experiments" / "_delta_distribution" / "delta_vs_implied_confidence.png"

    delta_confidence_figure(
        predictions_pkl=PREDICTIONS_PKL,
        se_diff=SE_DIFF,
        tau=TAU,
        out_png=OUT_PNG,
    )
