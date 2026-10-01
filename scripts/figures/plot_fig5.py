"""figs/plot_fig5.py — Figure 5: Real-World Scalar Permeability Reconstruction (y_test), Epistemic UQ, and Parity Calibration.

Nature/J.Cheminformatics-compliant Figure 5:
- Panel a: Cross-Backbone Scalar Consensus Benchmark from perf_metrics.csv (MAE in physical log Papp) with paired significance brackets.
- Panel b: Epistemic Uncertainty Calibration (Test MAE vs. Anchor-Spread sigma in log Papp) with monotonic calibration.
- Panel c: Single vs. Pair Parity Scatter & Dynamic Range Calibration on Chemprop.

Saves:
- figs/fig5.png (300 DPI)
- figs/fig5.pdf (Vector)
"""

import sys
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import SPLIT_CSV
from src.metrics import load_pair_predictions, reconstruct_from_anchors

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 7.2,
    "axes.labelsize": 7.6,
    "axes.titlesize": 8.2,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 5.4,
})

# Colors (Okabe-Ito / Nature Palette)
_COLOR_SINGLE = "#777777"   # Slate Gray
_COLOR_PAIR   = "#0072B2"   # Nature Blue

_BACKBONE_COLORS = {
    "Chemprop (D-MPNN)": "#0072B2",  # Nature Blue
    "GIN-VN":            "#E69F00",  # Orange
    "GraphGPS":          "#009E73",  # Green
    "AttentiveFP":       "#D55E00",  # Vermillion
    "PNA":               "#CC79A7",  # Reddish purple
}

_BACKBONES = [
    ("Chemprop (D-MPNN)", "Chemprop\n(D-MPNN)", "single_chemprop2d_7sources_h1024_cos1000",     "pair_chemprop2d_7sources_h1024_cos1000"),
    ("GIN-VN",            "GIN-VN",            "single_gin_vn_7sources_h1024_cos1000",         "pair_gin_vn_7sources_h1024_cos1000"),
    # AttentiveFP reports at the reduced learning rate, as GraphGPS does; see
    # the Methods note on matched learning rates.
    ("AttentiveFP",       "AttentiveFP",       "single_attentivefp_lr3e4_7sources_h1024_cos1000", "pair_attentivefp_lr3e4_7sources_h1024_cos1000"),
    ("GraphGPS",          "GraphGPS",          "single_graphgps_lr3e4_7sources_h1024_cos1000", "pair_graphgps_lr3e4_7sources_h1024_cos1000"),
    ("PNA",               "PNA",               "single_pna_7sources_h1024_cos1000",            "pair_pna_7sources_h1024_cos1000"),
]

# One normalized unit is two log P_app units (PAMPA_norm = 0.5 * log P_app + 3),
# so a value converts as 2 * norm - 6 and an error or a spread as 2 * norm.
_NORM_TO_LOGP = 2.0
_N_SPLITS = 10


def _run_dir(run: str, split: int) -> pathlib.Path:
    return _REPO_ROOT / "experiments" / run / f"split{split}" / "run_0"


def load_scalar_metrics():
    """Per-peptide test MAE per split, from perf_metrics.csv, in log P_app units."""
    results = {}
    for name, _, s_dir, p_dir in _BACKBONES:
        vals = {}
        for mode, run in (("s", s_dir), ("p", p_dir)):
            df = pd.read_csv(_REPO_ROOT / "experiments" / run / "perf_metrics.csv")
            keep = ((df["level"] == "y") & (df["group"] == "test")
                    & (df["source"] == "all") & (df["subset"] == "all")
                    & (df["bucket"] == "in_range"))
            v = df.loc[keep].sort_values("split")["mae"].to_numpy() * _NORM_TO_LOGP
            if len(v) != _N_SPLITS:
                raise ValueError(f"{run}: expected {_N_SPLITS} test rows, got {len(v)}")
            vals[mode] = v
        results[name] = {
            "s_mean": float(np.mean(vals["s"])), "s_std": float(np.std(vals["s"])), "s_vals": vals["s"],
            "p_mean": float(np.mean(vals["p"])), "p_std": float(np.std(vals["p"])), "p_vals": vals["p"],
        }
    return results


def compute_error_vs_uncertainty():
    """Anchor spread against the error it is meant to predict, per backbone.

    Both come from ``reconstruct_from_anchors``, so every anchor of a peptide is
    used whichever way its edge happens to be stored, and censored peptides stay
    out: their error is measured against a bound. Peptides with one anchor have no
    spread and are excluded, as the Methods says.
    """
    peptides = pd.read_csv(SPLIT_CSV)
    results = {}

    for name, _, _, p_dir in _BACKBONES:
        frames = []
        for split_i in range(_N_SPLITS):
            recon = reconstruct_from_anchors(
                load_pair_predictions(_run_dir(p_dir, split_i)),
                peptides, split_i, regime="R2_test",
            )
            recon = recon[recon["n_anchors"] >= 2]
            frames.append(pd.DataFrame({
                "sigma_logp": recon["sigma"].to_numpy() * _NORM_TO_LOGP,
                "abs_err": np.abs(recon["y_pred"] - recon["y_true"]) * _NORM_TO_LOGP,
            }))
        df = pd.concat(frames, ignore_index=True)

        rho, pval = stats.spearmanr(df["sigma_logp"], df["abs_err"])
        df["qbin"] = pd.qcut(df["sigma_logp"], q=5)
        binned = df.groupby("qbin", observed=True).agg(
            sig_mean=("sigma_logp", "mean"),
            err_mean=("abs_err", "mean"),
            err_std=("abs_err", "std"),
            count=("abs_err", "count"),
        ).reset_index()

        results[name] = {
            "sig": binned["sig_mean"].values,
            "err": binned["err_mean"].values,
            "err_sem": (binned["err_std"] / np.sqrt(binned["count"])).values,
            "rho": rho, "pval": pval, "n_total": len(df),
        }
        print(f"  {name:20s} N={len(df):5d}  spearman rho={rho:+.3f} p={pval:.1e}  "
              f"quintile MAE {np.round(binned['err_mean'].values, 3).tolist()}")
    return results


def load_chemprop_consensus():
    """One row per in-range Chemprop test peptide: truth, single, pair reconstruction.

    Physical log P_app on all three columns, so the parity panel reads on the
    experimental scale. Pair mode's value is the anchor mean from
    ``reconstruct_from_anchors``; single mode's is its own prediction for the same
    peptide, so both modes are scored on one set.
    """
    peptides = pd.read_csv(SPLIT_CSV)
    _, _, s_dir, p_dir = _BACKBONES[0]
    frames = []

    for split_i in range(_N_SPLITS):
        recon = reconstruct_from_anchors(
            load_pair_predictions(_run_dir(p_dir, split_i)),
            peptides, split_i, regime="R2_test",
        )
        single = pd.read_csv(_run_dir(s_dir, split_i) / "per_peptide_predictions.csv")
        s_pred = dict(zip(single["CycPeptMPDB_ID"].astype(int), single["pred"].astype(float)))

        missing = sorted(set(recon["pid"]) - set(s_pred))
        if missing:
            raise KeyError(
                f"split {split_i}: {len(missing)} pair-reconstructed peptide(s) have no "
                f"single-mode prediction, e.g. {missing[:5]}"
            )
        frames.append(pd.DataFrame({
            "pid": recon["pid"].to_numpy(),
            "split": split_i,
            "true_logp": recon["y_true"].to_numpy() * _NORM_TO_LOGP - 6.0,
            "pair_logp": recon["y_pred"].to_numpy() * _NORM_TO_LOGP - 6.0,
            "single_logp": recon["pid"].map(s_pred).to_numpy() * _NORM_TO_LOGP - 6.0,
        }))

    return pd.concat(frames, ignore_index=True)

def _round_up(value: float, step: float) -> float:
    """Smallest multiple of ``step`` at or above ``value``."""
    return float(np.ceil(value / step) * step)


def _round_down(value: float, step: float) -> float:
    """Largest multiple of ``step`` at or below ``value``."""
    return float(np.floor(value / step) * step)


def draw_significance_bracket(ax, x1, x2, y, h, text, color="#222222", fontsize=6.8):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.8, c=color)
    ax.text((x1 + x2) * 0.5, y + h + 0.003, text, ha="center", va="bottom",
            color=color, fontsize=fontsize, fontweight="bold")

def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path, dpi: int = 300) -> None:
    scalar_data = load_scalar_metrics()
    uq_data = compute_error_vs_uncertainty()
    parity_df = load_chemprop_consensus()

    # 3-Panel Horizontal Layout: 7.2 in (183 mm) width, 2.5 in (64 mm) height
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.2, 2.5), dpi=dpi)
    fig.subplots_adjust(wspace=0.35, left=0.075, right=0.985, top=0.82, bottom=0.20)

    # -------------------------------------------------------------------------
    # Panel a: Cross-Backbone Scalar Consensus Benchmark
    # -------------------------------------------------------------------------
    x = np.arange(len(_BACKBONES))
    width = 0.36

    s_means = [scalar_data[k]["s_mean"] for k, _, _, _ in _BACKBONES]
    s_stds  = [scalar_data[k]["s_std"]  for k, _, _, _ in _BACKBONES]
    p_means = [scalar_data[k]["p_mean"] for k, _, _, _ in _BACKBONES]
    p_stds  = [scalar_data[k]["p_std"]  for k, _, _, _ in _BACKBONES]

    ax_a.bar(x - width/2, s_means, width, yerr=s_stds, label="Single Mode",
             color=_COLOR_SINGLE, edgecolor="#222222", linewidth=0.8,
             capsize=2.0, error_kw=dict(lw=0.8, capthick=0.8), zorder=2)
    ax_a.bar(x + width/2, p_means, width, yerr=p_stds, label="Pair Mode (Ours)",
             color=_COLOR_PAIR, edgecolor="#222222", linewidth=0.8,
             capsize=2.0, error_kw=dict(lw=0.8, capthick=0.8), zorder=2)

    # Significance brackets
    for i, (k, _, _, _) in enumerate(_BACKBONES):
        # Two-sided paired Wilcoxon over the 10 splits, the test Table 2 and
        # Figure 3 use. A t-test here would report a different verdict on the
        # same comparison from elsewhere in the paper.
        p_val = stats.wilcoxon(scalar_data[k]["s_vals"], scalar_data[k]["p_vals"]).pvalue
        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
        y_max = max(s_means[i] + s_stds[i], p_means[i] + p_stds[i])
        draw_significance_bracket(ax_a, x[i] - width/2, x[i] + width/2, y_max + 0.008, 0.005, sig)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([short_name for _, short_name, _, _ in _BACKBONES], fontsize=6.2, fontweight="bold")
    ax_a.set_ylabel(r"Scalar $y_{\mathrm{test}}$ MAE ($\log P_{\mathrm{app}}$)", fontsize=7.2, fontweight="bold", labelpad=5)
    ax_a.set_title(r"Scalar Reconstruction ($y_{\mathrm{test}}$)", fontsize=7.8, fontweight="bold", pad=7)
    # Limits follow the data, with headroom for the significance brackets and the
    # legend. A hardcoded ceiling silently clips a bar once the numbers change.
    ax_a.set_ylim(0.0, _round_up(max(m + s for m, s in zip(s_means, s_stds)) * 1.35, 0.05))
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=5.5)
    ax_a.text(-0.14, 1.08, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="right")

    # -------------------------------------------------------------------------
    # Panel b: Epistemic Uncertainty Calibration (Test Query Population)
    # -------------------------------------------------------------------------
    for name, short_name, _, _ in _BACKBONES:
        d = uq_data[name]
        col = _BACKBONE_COLORS[name]
        ax_b.errorbar(d["sig"], d["err"], yerr=d["err_sem"], fmt="-o", color=col,
                      label=f"{short_name} ($\\rho={d['rho']:+.2f}$)", lw=1.2, markersize=3.2,
                      capsize=1.5, elinewidth=0.8, capthick=0.8)

    # No noise-floor reference line. The 0.192 drawn here previously was an
    # undocumented constant -- a doubled "0.096 normalized" that no code in the
    # repo derives, and not the 0.206 log P_app intra-report variability the
    # Methods cites. Restore it only with a derivation behind it.

    ax_b.set_xlabel(r"Predicted Anchor Spread $\sigma$ ($\log P_{\mathrm{app}}$)", fontsize=7.2, fontweight="bold", labelpad=4)
    ax_b.set_ylabel(r"Observed Test MAE ($\log P_{\mathrm{app}}$)", fontsize=7.2, fontweight="bold", labelpad=5)
    ax_b.set_title(r"Epistemic UQ Calibration ($\rho > 0$)", fontsize=7.8, fontweight="bold", pad=7)
    sig_all = np.concatenate([uq_data[name]["sig"] for name, _, _, _ in _BACKBONES])
    err_hi = np.concatenate([uq_data[name]["err"] + uq_data[name]["err_sem"]
                             for name, _, _, _ in _BACKBONES])
    err_lo = np.concatenate([uq_data[name]["err"] - uq_data[name]["err_sem"]
                             for name, _, _, _ in _BACKBONES])
    ax_b.set_xlim(0.0, _round_up(sig_all.max() * 1.10, 0.05))
    ax_b.set_ylim(max(0.0, _round_down(err_lo.min() * 0.92, 0.05)),
                  _round_up(err_hi.max() * 1.22, 0.05))
    ax_b.grid(True, linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=5.0)
    ax_b.text(-0.14, 1.08, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="right")

    # -------------------------------------------------------------------------
    # Panel c: Parity Scatter & Dynamic Range Calibration (Chemprop)
    # -------------------------------------------------------------------------
    t_vals = parity_df["true_logp"].values
    s_vals = parity_df["single_logp"].values
    p_vals = parity_df["pair_logp"].values
    
    # Subsample 1,000 points for clean visual density
    np.random.seed(42)
    sample_idx = np.random.choice(len(t_vals), size=min(1000, len(t_vals)), replace=False)
    
    # Scatter points
    ax_c.scatter(t_vals[sample_idx], s_vals[sample_idx], color=_COLOR_SINGLE, alpha=0.18, s=5, edgecolors="none", rasterized=True)
    ax_c.scatter(t_vals[sample_idx], p_vals[sample_idx], color=_COLOR_PAIR, alpha=0.25, s=5, edgecolors="none", rasterized=True)
    
    # Parity line y = x
    ax_c.plot([-8.5, -4.5], [-8.5, -4.5], color="#222222", linestyle="--", lw=1.0, label="Ideal Parity ($y=x$)")
    
    # Best-fit regression lines
    slope_s, intercept_s, r_s, _, _ = stats.linregress(t_vals, s_vals)
    slope_p, intercept_p, r_p, _, _ = stats.linregress(t_vals, p_vals)
    x_fit = np.linspace(-8.5, -4.5, 50)
    
    ax_c.plot(x_fit, slope_s * x_fit + intercept_s, color="#444444", lw=1.3,
              label=f"Single ($\\beta={slope_s:.2f}, R^2={r_s**2:.2f}$)")
    ax_c.plot(x_fit, slope_p * x_fit + intercept_p, color=_COLOR_PAIR, lw=1.5,
              label=f"Pair ($\\beta={slope_p:.2f}, R^2={r_p**2:.2f}$)")

    ax_c.set_xlabel(r"Experimental $\log P_{\mathrm{app}}$", fontsize=7.2, fontweight="bold", labelpad=4)
    ax_c.set_ylabel(r"Predicted $\log P_{\mathrm{app}}$", fontsize=7.2, fontweight="bold", labelpad=5)
    ax_c.set_title(r"Parity Calibration (Chemprop)", fontsize=7.8, fontweight="bold", pad=7)
    ax_c.set_xlim(-8.5, -4.5)
    ax_c.set_ylim(-8.5, -4.5)
    ax_c.grid(True, linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=5.1)
    ax_c.text(-0.14, 1.08, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="right")

    for ax in [ax_a, ax_b, ax_c]:
        for spine in ["top", "bottom", "left", "right"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("#333333")
            ax.spines[spine].set_linewidth(0.8)
        ax.tick_params(direction="out", length=3.0, width=0.8, color="#333333")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated Clean Figure 5 (with Single vs Pair Parity) ->\n  PNG: {out_png}\n  PDF: {out_pdf}")

if __name__ == "__main__":
    FIGURE_STEM = "fig5"

    for out_dir in (_REPO_ROOT / "figs", _REPO_ROOT / "manuscript" / "figures"):
        build_figure(out_png=out_dir / f"{FIGURE_STEM}.png",
                     out_pdf=out_dir / f"{FIGURE_STEM}.pdf")
