"""figs/plot_fig5.py — Figure 5: Real-World Scalar Permeability Reconstruction (y_test), Epistemic UQ, and Parity Calibration.

Nature/J.Cheminformatics-compliant Figure 5:
- Panel a: Cross-Backbone Scalar Consensus Benchmark (MAE in physical log Papp) with paired significance brackets.
- Panel b: Epistemic Uncertainty Calibration (Test MAE vs. Anchor-Spread sigma in log Papp) with monotonic calibration.
- Panel c: Parity Scatter & Dynamic Range Calibration on Chemprop (beta = 0.76, R^2 = 0.73).

Saves:
- figs/fig5.png (300 DPI)
- figs/fig5.pdf (Vector)
"""

import sys
import pathlib
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import SPLIT_CSV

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
    "legend.fontsize": 5.6,
})

# Colors (Okabe-Ito / Nature Palette)
_COLOR_SINGLE = "#888888"   # Slate Gray
_COLOR_PAIR   = "#0072B2"   # Nature Blue

_BACKBONE_COLORS = {
    "Chemprop (D-MPNN)": "#0072B2",  # Nature Blue
    "GIN-VN":            "#E69F00",  # Orange
    "GraphGPS":          "#009E73",  # Green
    "AttentiveFP":       "#D55E00"   # Vermillion
}

_BACKBONES = [
    ("Chemprop (D-MPNN)", "Chemprop\n(D-MPNN)", "single_chemprop2d_7sources",     "pair_chemprop2d_7sources"),
    ("GIN-VN",            "GIN-VN",            "single_gin_vn_7sources",         "pair_gin_vn_7sources"),
    ("GraphGPS",          "GraphGPS",          "single_graphgps_lr3e4_7sources", "pair_graphgps_lr3e4_7sources"),
    ("AttentiveFP",       "AttentiveFP",       "single_attentivefp_7sources",    "pair_attentivefp_7sources")
]

def load_scalar_metrics():
    """Load 10-split scalar y_test MAE for single and pair across 4 backbones."""
    p_root = _REPO_ROOT / "experiments"
    results = {}
    
    for name, short_name, s_dir, p_dir in _BACKBONES:
        s_vals, p_vals = [], []
        for split_i in range(10):
            s_csv = p_root / s_dir / f"split{split_i}/run_0/per_peptide_predictions.csv"
            p_pkl = p_root / p_dir / f"split{split_i}/run_0/per_pair_predictions.pkl"
            if not s_csv.exists() or not p_pkl.exists():
                continue
            df_s = pd.read_csv(s_csv)
            df_s_test = df_s[df_s["role"] == "test"]
            s_mae = np.mean(np.abs(df_s_test["pred"] - df_s_test["true"])) * 2.0
            s_vals.append(s_mae)
            
            s_true_map = dict(zip(df_s["CycPeptMPDB_ID"].astype(int), df_s["true"]))
            with open(p_pkl, "rb") as f:
                df_p = pickle.load(f)
            p_r2 = df_p[df_p["regime"] == "R2_test"].copy()
            p_r2["y_true_i"] = [s_true_map.get(int(i), np.nan) for i in p_r2["id_i"]]
            p_r2["y_true_j"] = [s_true_map.get(int(j), np.nan) for j in p_r2["id_j"]]
            p_r2["y_pred_j"] = p_r2["y_true_i"] - p_r2["delta_y_pred"]
            
            consensus = p_r2.groupby("id_j").agg(y_true=("y_true_j", "first"), y_pred=("y_pred_j", "mean")).reset_index()
            p_mae = np.mean(np.abs(consensus["y_pred"] - consensus["y_true"])) * 2.0
            p_vals.append(p_mae)
            
        results[name] = {
            "s_mean": np.mean(s_vals), "s_std": np.std(s_vals), "s_vals": s_vals,
            "p_mean": np.mean(p_vals), "p_std": np.std(p_vals), "p_vals": p_vals
        }
    return results

def compute_error_vs_uncertainty():
    """Computes properly filtered epistemic UQ calibration (Test Query Restricted)."""
    peptides = pd.read_csv(SPLIT_CSV)
    p_root = _REPO_ROOT / "experiments"
    results = {}

    for name, _, s_dir, p_dir in _BACKBONES:
        records = []
        for split_i in range(10):
            role_col = f"strat_split_{split_i}"
            roles = dict(zip(peptides["CycPeptMPDB_ID"].astype(int), peptides[role_col]))
            train_pids = {pid for pid, r in roles.items() if r == "train"}
            test_pids = {pid for pid, r in roles.items() if r == "test"}

            s_csv = p_root / s_dir / f"split{split_i}/run_0/per_peptide_predictions.csv"
            p_pkl = p_root / p_dir / f"split{split_i}/run_0/per_pair_predictions.pkl"
            if not s_csv.exists() or not p_pkl.exists():
                continue
            s_df = pd.read_csv(s_csv)
            s_true_map = dict(zip(s_df["CycPeptMPDB_ID"].astype(int), s_df["true"]))
            with open(p_pkl, "rb") as f:
                p_df = pickle.load(f)
            
            p_r2 = p_df[p_df["regime"] == "R2_test"].copy()
            p_r2["id_i"] = p_r2["id_i"].astype(int)
            p_r2["id_j"] = p_r2["id_j"].astype(int)
            
            # Proper filter: anchor in train, query in test
            mask = p_r2["id_i"].isin(train_pids) & p_r2["id_j"].isin(test_pids)
            p_r2 = p_r2[mask].copy()

            p_r2["y_true_i"] = [s_true_map[i] for i in p_r2["id_i"]]
            p_r2["y_true_j"] = [s_true_map[j] for j in p_r2["id_j"]]
            p_r2["y_pred_pair_j"] = p_r2["y_true_i"] - p_r2["delta_y_pred"]

            uq = p_r2.groupby("id_j").agg(
                y_true=("y_true_j", "first"),
                y_pred=("y_pred_pair_j", "mean"),
                sigma=("y_pred_pair_j", "std"),
                n=("y_pred_pair_j", "count")
            ).reset_index()
            
            # Filter peptides with at least 2 anchors
            uq = uq.dropna(subset=["sigma"]).copy()
            uq = uq[uq["n"] >= 2].copy()
            
            uq["abs_err"] = np.abs(uq["y_pred"] - uq["y_true"]) * 2.0
            uq["sigma_logp"] = uq["sigma"] * 2.0
            records.append(uq)

        df = pd.concat(records, ignore_index=True)
        rho, pval = stats.spearmanr(df["sigma_logp"], df["abs_err"])
        
        # Quintile binning for robust error bars
        df["qbin"] = pd.qcut(df["sigma_logp"], q=5)
        binned = df.groupby("qbin", observed=True).agg(
            sig_mean=("sigma_logp", "mean"),
            err_mean=("abs_err", "mean"),
            err_std=("abs_err", "std"),
            count=("abs_err", "count")
        ).reset_index()

        results[name] = {
            "sig": binned["sig_mean"].values,
            "err": binned["err_mean"].values,
            "err_sem": (binned["err_std"] / np.sqrt(binned["count"])).values,
            "rho": rho,
            "pval": pval,
            "n_total": len(df)
        }

    return results

def load_chemprop_consensus():
    """Load Chemprop test-peptide predictions across all 10 folds."""
    peptides = pd.read_csv(SPLIT_CSV)
    all_records = []
    for split_i in range(10):
        role_col = f"strat_split_{split_i}"
        roles = dict(zip(peptides["CycPeptMPDB_ID"].astype(int), peptides[role_col]))
        train_pids = {pid for pid, r in roles.items() if r == "train"}
        test_pids = {pid for pid, r in roles.items() if r == "test"}

        s_csv = _REPO_ROOT / "experiments" / "single_chemprop2d_7sources" / f"split{split_i}/run_0/per_peptide_predictions.csv"
        p_pkl = _REPO_ROOT / "experiments" / "pair_chemprop2d_7sources" / f"split{split_i}/run_0/per_pair_predictions.pkl"
        if not s_csv.exists() or not p_pkl.exists():
            continue
        s_df = pd.read_csv(s_csv)
        s_pred_map = dict(zip(s_df["CycPeptMPDB_ID"].astype(int), s_df["pred"]))
        s_true_map = dict(zip(s_df["CycPeptMPDB_ID"].astype(int), s_df["true"]))

        with open(p_pkl, "rb") as f:
            p_df = pickle.load(f)

        p_r2 = p_df[p_df["regime"] == "R2_test"].copy()
        p_r2["id_i"] = p_r2["id_i"].astype(int)
        p_r2["id_j"] = p_r2["id_j"].astype(int)
        mask = p_r2["id_i"].isin(train_pids) & p_r2["id_j"].isin(test_pids)
        p_r2 = p_r2[mask].copy()

        p_r2["y_true_i"] = [s_true_map[i] for i in p_r2["id_i"]]
        p_r2["y_true_j"] = [s_true_map[j] for j in p_r2["id_j"]]
        p_r2["y_pred_pair_j"] = p_r2["y_true_i"] - p_r2["delta_y_pred"]

        consensus = p_r2.groupby("id_j").agg(
            y_true_j=("y_true_j", "first"),
            y_pred_pair_j=("y_pred_pair_j", "mean")
        ).reset_index()

        consensus["y_pred_single_j"] = [s_pred_map[int(j)] for j in consensus["id_j"]]
        # Physical log Papp scale (-9.0 to -4.0 log units)
        consensus["true_logp"] = consensus["y_true_j"] * 2.0 - 6.0
        consensus["single_logp"] = consensus["y_pred_single_j"] * 2.0 - 6.0
        consensus["pair_logp"] = consensus["y_pred_pair_j"] * 2.0 - 6.0
        consensus["split"] = split_i
        all_records.append(consensus)

    return pd.concat(all_records, ignore_index=True)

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
        _, p_val = stats.ttest_rel(scalar_data[k]["s_vals"], scalar_data[k]["p_vals"])
        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
        y_max = max(s_means[i] + s_stds[i], p_means[i] + p_stds[i])
        draw_significance_bracket(ax_a, x[i] - width/2, x[i] + width/2, y_max + 0.008, 0.005, sig)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([short_name for _, short_name, _, _ in _BACKBONES], fontsize=6.2, fontweight="bold")
    ax_a.set_ylabel(r"Scalar $y_{\mathrm{test}}$ MAE ($\log P_{\mathrm{app}}$)", fontsize=7.2, fontweight="bold", labelpad=5)
    ax_a.set_title(r"Scalar Reconstruction ($y_{\mathrm{test}}$)", fontsize=7.8, fontweight="bold", pad=7)
    ax_a.set_ylim(0.0, 0.36)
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

    # Theoretical / Empirical noise floor at 0.192 log Papp
    ax_b.axhline(0.192, color="#555555", linestyle="--", lw=0.9, label=r"Noise Floor ($0.192\,\log$)")

    ax_b.set_xlabel(r"Predicted Anchor Spread $\sigma$ ($\log P_{\mathrm{app}}$)", fontsize=7.2, fontweight="bold", labelpad=4)
    ax_b.set_ylabel(r"Observed Test MAE ($\log P_{\mathrm{app}}$)", fontsize=7.2, fontweight="bold", labelpad=5)
    ax_b.set_title(r"Epistemic UQ Calibration ($\rho > 0$)", fontsize=7.8, fontweight="bold", pad=7)
    ax_b.set_xlim(0.01, 0.28)
    ax_b.set_ylim(0.16, 0.38)
    ax_b.grid(True, linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=5.0)
    ax_b.text(-0.14, 1.08, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="right")

    # -------------------------------------------------------------------------
    # Panel c: Parity Scatter & Dynamic Range Calibration (Chemprop)
    # -------------------------------------------------------------------------
    t_vals = parity_df["true_logp"].values
    p_vals = parity_df["pair_logp"].values
    
    # Parity scatter
    ax_c.scatter(t_vals, p_vals, color=_COLOR_PAIR, alpha=0.18, s=5, edgecolors="none", rasterized=True)
    
    # Parity line y = x
    ax_c.plot([-8.5, -4.5], [-8.5, -4.5], color="#222222", linestyle="--", lw=1.0, label="Ideal Parity ($y=x$)")
    
    # Best-fit regression line
    slope, intercept, r_value, _, _ = stats.linregress(t_vals, p_vals)
    x_fit = np.linspace(-8.5, -4.5, 50)
    ax_c.plot(x_fit, slope * x_fit + intercept, color="#D55E00", lw=1.4,
              label=f"Fit ($\\beta={slope:.2f}, R^2={r_value**2:.2f}$)")

    ax_c.set_xlabel(r"Experimental $\log P_{\mathrm{app}}$", fontsize=7.2, fontweight="bold", labelpad=4)
    ax_c.set_ylabel(r"Predicted $\log P_{\mathrm{app}}$", fontsize=7.2, fontweight="bold", labelpad=5)
    ax_c.set_title(r"Parity Calibration (Chemprop)", fontsize=7.8, fontweight="bold", pad=7)
    ax_c.set_xlim(-8.5, -4.5)
    ax_c.set_ylim(-8.5, -4.5)
    ax_c.grid(True, linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=5.3)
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
    print(f"Generated Clean Figure 5 ->\n  PNG: {out_png}\n  PDF: {out_pdf}")

if __name__ == "__main__":
    out_dir = _REPO_ROOT / "figs"
    build_figure(
        out_png=out_dir / "fig5.png",
        out_pdf=out_dir / "fig5.pdf"
    )
