"""Render a single 3x3 summary figure for the MMP-graph vs chemprop-baseline
Kelly 10-split experiment. Values are transcribed verbatim from
docs/experiment/mmp-graph-vs-chemprop-baseline-kelly-10splits.md so that the
figure stays editable without re-running training.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Wong colorblind-friendly palette
COLOR_PAIR = "#0072B2"      # blue
COLOR_BASE = "#D55E00"      # vermillion
COLOR_RAND = "#999999"      # gray
COLOR_R2_VAL = "#0072B2"    # blue
COLOR_R2_TEST = "#56B4E9"   # sky blue
COLOR_R3_VAL = "#D55E00"    # vermillion
COLOR_R3_TEST = "#E69F00"   # orange


def plot_per_split_mae(ax, splits, mae):
    ax.plot(splits, mae["R2_val"],  marker="o", lw=2, color=COLOR_R2_VAL,  label="R2_val")
    ax.plot(splits, mae["R2_test"], marker="s", lw=2, color=COLOR_R2_TEST, label="R2_test")
    ax.plot(splits, mae["R3_val"],  marker="o", lw=2, color=COLOR_R3_VAL,  label="R3_val")
    ax.plot(splits, mae["R3_test"], marker="s", lw=2, color=COLOR_R3_TEST, label="R3_test")
    ax.set_title("Pair model: per-split MAE", fontsize=18)
    ax.set_xlabel("Kelly split", fontsize=16)
    ax.set_ylabel("MAE (log10 P_app)", fontsize=16)
    ax.set_xticks(splits)
    ax.tick_params(axis="both", labelsize=13)
    ax.legend(fontsize=13, ncol=2, loc="upper right")
    ax.grid(alpha=0.3)


def plot_grouped_bars(ax, group_labels, series, title, ylabel, errs=None,
                      bar_width=0.27, ylim=None, hline=None, hline_label=None):
    """series: dict label -> array of means; errs: dict label -> array of stds (optional)."""
    n_groups = len(group_labels)
    n_series = len(series)
    x = np.arange(n_groups)
    offsets = (np.arange(n_series) - (n_series - 1) / 2) * bar_width
    palette = {"pair model": COLOR_PAIR, "single model": COLOR_BASE, "random": COLOR_RAND}
    for i, (lab, vals) in enumerate(series.items()):
        err = errs[lab] if errs is not None and lab in errs else None
        ax.bar(x + offsets[i], vals, bar_width, color=palette.get(lab, "k"),
               yerr=err, capsize=3, label=lab,
               edgecolor="black", linewidth=0.5)
    if hline is not None:
        ax.axhline(hline, ls="--", lw=1.5, color=COLOR_RAND,
                   label=hline_label if hline_label else None)
    ax.set_title(title, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, fontsize=13)
    ax.tick_params(axis="y", labelsize=13)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.legend(fontsize=12, loc="best")
    ax.grid(axis="y", alpha=0.3)


def plot_signflip(ax, bucket_labels, pair_rates, base_rates):
    x = np.arange(len(bucket_labels))
    bw = 0.38
    ax.bar(x - bw/2, pair_rates, bw, color=COLOR_PAIR, edgecolor="black",
           linewidth=0.5, label="pair model")
    ax.bar(x + bw/2, base_rates, bw, color=COLOR_BASE, edgecolor="black",
           linewidth=0.5, label="single model")
    ax.set_title("Sign-flip rate among predicted-directional", fontsize=18)
    ax.set_ylabel("flip rate (%)", fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(bucket_labels, fontsize=12, rotation=15)
    ax.tick_params(axis="y", labelsize=13)
    ax.legend(fontsize=13)
    ax.grid(axis="y", alpha=0.3)


def render_figure(out_path):
    # ---- Section 2: per-split MAE (pair model) ----
    splits = np.arange(10)
    pair_per_split = {
        "R2_val":  [0.1362, 0.1549, 0.1319, 0.1399, 0.1307, 0.1278, 0.1381, 0.1512, 0.1453, 0.1342],
        "R3_val":  [0.1897, 0.2242, 0.1923, 0.1968, 0.1832, 0.1739, 0.2113, 0.2075, 0.2069, 0.1758],
        "R2_test": [0.1508, 0.1383, 0.1639, 0.1391, 0.1409, 0.1454, 0.1254, 0.1433, 0.1454, 0.1704],
        "R3_test": [0.2164, 0.2023, 0.2529, 0.1914, 0.2021, 0.2117, 0.1750, 0.2067, 0.2320, 0.2435],
    }

    # ---- Section 3: headline regression ----
    reg_regimes = ["R2_val", "R3_val", "R2_test", "R3_test"]
    mae_pair_mean = [0.139, 0.196, 0.146, 0.213]
    mae_pair_std  = [0.009, 0.016, 0.013, 0.024]
    mae_base_mean = [0.157, 0.177, 0.166, 0.200]
    mae_base_std  = [0.011, 0.012, 0.014, 0.026]

    rmse_pair_mean = [0.190, 0.258, 0.203, 0.287]
    rmse_pair_std  = [0.019, 0.025, 0.025, 0.039]
    rmse_base_mean = [0.210, 0.232, 0.224, 0.269]
    rmse_base_std  = [0.016, 0.018, 0.026, 0.049]

    # ---- Section 4: headline classification (R1 omitted) ----
    cls_regimes = ["R2_val", "R2_test", "R3_val", "R3_test"]
    pair_acc  = [0.864, 0.858, 0.811, 0.794]
    pair_acc_s= [0.011, 0.015, 0.019, 0.034]
    pair_prec = [0.703, 0.698, 0.571, 0.553]
    pair_prec_s=[0.032, 0.028, 0.061, 0.069]
    pair_rec  = [0.661, 0.660, 0.523, 0.513]
    pair_rec_s= [0.032, 0.036, 0.065, 0.057]
    pair_f1   = [0.681, 0.678, 0.543, 0.529]
    pair_f1_s = [0.022, 0.026, 0.048, 0.046]

    base_acc  = [0.847, 0.842, 0.834, 0.808]
    base_acc_s= [0.011, 0.016, 0.019, 0.033]
    base_prec = [0.724, 0.728, 0.687, 0.621]
    base_prec_s=[0.026, 0.028, 0.061, 0.064]
    base_rec  = [0.489, 0.490, 0.428, 0.423]
    base_rec_s= [0.056, 0.056, 0.069, 0.085]
    base_f1   = [0.582, 0.584, 0.524, 0.497]
    base_f1_s = [0.044, 0.038, 0.058, 0.058]

    # Random F1 from sec. 6 (per-regime, mean across splits)
    rand_f1   = [0.221, 0.224, 0.219, 0.223]
    rand_f1_s = [0.005, 0.005, 0.016, 0.015]

    # ---- Section 5: distance-bucketed F1 ----
    bucket_labels = ["d=1 D/L flip", "d=1 methyl", "d=2", "d=3"]
    pair_f1_r2  = [0.465, 0.585, 0.631, 0.695]
    base_f1_r2  = [0.232, 0.413, 0.524, 0.607]
    rand_f1_r2  = [0.120, 0.187, 0.204, 0.235]
    pair_f1_r3  = [0.214, 0.474, 0.461, 0.550]
    base_f1_r3  = [0.105, 0.267, 0.428, 0.523]
    rand_f1_r3  = [0.093, 0.207, 0.205, 0.234]

    # ---- Section 5b: sign-flip rates (% among predicted-directional pairs) ----
    flip_buckets = ["R2 d=2", "R2 d=3", "R3 d=2", "R3 d=3"]
    pair_flip = [0.151, 0.296, 0.877, 1.670]
    base_flip = [0.385, 0.530, 4.494, 1.322]

    # ---- Render ----
    fig, axes = plt.subplots(3, 3, figsize=(22, 18))

    plot_per_split_mae(axes[0, 0], splits, pair_per_split)

    plot_grouped_bars(
        axes[0, 1], reg_regimes,
        series={"pair model": mae_pair_mean, "single model": mae_base_mean},
        errs  ={"pair model": mae_pair_std,  "single model": mae_base_std},
        title="Headline MAE (mean +- std, 10 splits)",
        ylabel="MAE (log10 P_app)",
        ylim=(0, 0.30),
    )
    plot_grouped_bars(
        axes[0, 2], reg_regimes,
        series={"pair model": rmse_pair_mean, "single model": rmse_base_mean},
        errs  ={"pair model": rmse_pair_std,  "single model": rmse_base_std},
        title="Headline RMSE (mean +- std, 10 splits)",
        ylabel="RMSE (log10 P_app)",
        ylim=(0, 0.40),
    )

    plot_grouped_bars(
        axes[1, 0], cls_regimes,
        series={"pair model": pair_f1,  "single model": base_f1,  "random": rand_f1},
        errs  ={"pair model": pair_f1_s,"single model": base_f1_s,"random": rand_f1_s},
        title="Classification F1 by regime",
        ylabel="F1 (positive = DIRECTIONAL)",
        ylim=(0, 1.05),
    )
    plot_grouped_bars(
        axes[1, 1], cls_regimes,
        series={"pair model": pair_prec, "single model": base_prec},
        errs  ={"pair model": pair_prec_s, "single model": base_prec_s},
        title="Precision by regime",
        ylabel="Precision",
        ylim=(0, 1.05),
    )
    plot_grouped_bars(
        axes[1, 2], cls_regimes,
        series={"pair model": pair_rec, "single model": base_rec},
        errs  ={"pair model": pair_rec_s, "single model": base_rec_s},
        title="Recall by regime",
        ylabel="Recall",
        ylim=(0, 1.05),
    )

    plot_grouped_bars(
        axes[2, 0], bucket_labels,
        series={"pair model": pair_f1_r2, "single model": base_f1_r2, "random": rand_f1_r2},
        title="F1 by distance bucket - R2_test (one peptide held-out)",
        ylabel="F1",
        ylim=(0, 0.85),
    )
    plot_grouped_bars(
        axes[2, 1], bucket_labels,
        series={"pair model": pair_f1_r3, "single model": base_f1_r3, "random": rand_f1_r3},
        title="F1 by distance bucket - R3_test (both peptides held-out)",
        ylabel="F1",
        ylim=(0, 0.85),
    )
    plot_signflip(axes[2, 2], flip_buckets, pair_flip, base_flip)

    fig.suptitle(
        "MMP-Graph vs Chemprop Baseline - Kelly 10 splits",
        fontsize=22, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out_path}")


def render_distance_bucket_figure(out_path):
    """Plot the two distance-bucketed classification tables in
    docs/experiment/mmp-graph-vs-chemprop-baseline-kelly-10splits.md (sec. 5):
    R2_test and R3_test, four metrics each (acc, prec, rec, F1)."""
    bucket_labels = ["d=1 D/L flip", "d=1 methyl", "d=2", "d=3", "all"]

    # R2_test
    r2 = {
        "acc":  {"pair": [0.920, 0.871, 0.865, 0.852, 0.858],
                 "base": [0.920, 0.853, 0.856, 0.833, 0.842]},
        "prec": {"pair": [0.515, 0.613, 0.652, 0.713, 0.698],
                 "base": [0.538, 0.587, 0.696, 0.736, 0.726]},
        "rec":  {"pair": [0.424, 0.559, 0.611, 0.678, 0.660],
                 "base": [0.148, 0.318, 0.421, 0.516, 0.489]},
        "f1":   {"pair": [0.465, 0.585, 0.631, 0.695, 0.678],
                 "base": [0.232, 0.413, 0.524, 0.607, 0.584]},
    }
    # R3_test
    r3 = {
        "acc":  {"pair": [0.900, 0.815, 0.808, 0.783, 0.794],
                 "base": [0.923, 0.796, 0.829, 0.797, 0.809]},
        "prec": {"pair": [0.200, 0.529, 0.496, 0.567, 0.549],
                 "base": [0.167, 0.444, 0.589, 0.626, 0.615]},
        "rec":  {"pair": [0.231, 0.429, 0.430, 0.534, 0.508],
                 "base": [0.077, 0.190, 0.336, 0.450, 0.419]},
        "f1":   {"pair": [0.214, 0.474, 0.461, 0.550, 0.528],
                 "base": [0.105, 0.267, 0.428, 0.523, 0.498]},
    }

    metric_keys = ["acc", "prec", "rec", "f1"]
    metric_titles = {"acc": "Accuracy", "prec": "Precision",
                     "rec": "Recall", "f1": "F1"}
    regimes = [("R2_test (one peptide held-out)", r2),
               ("R3_test (both peptides held-out)", r3)]

    fig, axes = plt.subplots(2, 4, figsize=(24, 11), sharey=True)
    for row, (regime_title, data) in enumerate(regimes):
        for col, mk in enumerate(metric_keys):
            ax = axes[row, col]
            plot_grouped_bars(
                ax, bucket_labels,
                series={"pair model":   data[mk]["pair"],
                        "single model": data[mk]["base"]},
                title=f"{regime_title}\n{metric_titles[mk]}",
                ylabel=metric_titles[mk] if col == 0 else "",
                ylim=(0, 1.0),
            )
            ax.tick_params(axis="x", labelsize=12, rotation=15)

    fig.suptitle(
        "Distance-bucket classification - pair model vs single model",
        fontsize=22, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parent.parent.parent
    FIG_DIR = REPO_ROOT / "docs" / "experiment" / "figures"
    render_figure(FIG_DIR / "mmp-graph-vs-chemprop-baseline-kelly-10splits.png")
    render_distance_bucket_figure(
        FIG_DIR / "mmp-graph-vs-chemprop-distance-buckets-kelly-10splits.png"
    )
