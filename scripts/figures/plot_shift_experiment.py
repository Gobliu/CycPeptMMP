"""Single against pair mode on one source whose measurements carry a constant offset.

Plots the stored runs of ``scripts/interlab_shift/run_figure6_shift_experiment.py``:
Chemprop, one panel per shifted source, in-range MAE on that source's test
peptides against the offset applied to it. Error bars are the standard error
over the 10 splits.

These runs predate two fixes and do not measure what the experiment intended.
Pair mode read its labels from the pair-graph pickles, which were built from the
unshifted table, so its training and scoring never saw the offset. The metric
tables were also computed against the canonical table, so pair mode's anchors
were unshifted too. The figure says so in its footer. Rerun the sweep before
using it as evidence.
"""

import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

COLOR_SINGLE = "#888888"
COLOR_PAIR = "#0072B2"
NORM_TO_LOGP = 2.0
SUBSETS = [("Taechalertpaisarn", "Taechalert. (50 peptides)"),
           ("Naylor", "Naylor (54 peptides)"),
           ("Wang", "Wang (62 peptides)")]
FOOTER = ("Stored runs of 2026-09-02, before the label fix: pair mode's labels and anchors were "
          "unshifted in every run, so its flat line is built in, not measured.")


def build_figure(runs_dir: pathlib.Path, out_png: pathlib.Path, out_pdf: pathlib.Path) -> None:
    """One panel per shifted source, single and pair MAE against the offset."""
    table = load_target_source_mae(runs_dir)
    fig, axes = plt.subplots(1, len(SUBSETS), figsize=(16, 5.2), sharey=True)

    for ax, (subset, title) in zip(axes, SUBSETS):
        for mode, color, label in (("single", COLOR_SINGLE, "Single mode"), ("pair", COLOR_PAIR, "Pair mode")):
            rows = table[(table.subset == subset) & (table["mode"] == mode)]
            by = rows.groupby("delta")["mae"].agg(["mean", "std", "count"]).sort_index()
            ax.errorbar(by.index, by["mean"], yerr=by["std"] / np.sqrt(by["count"]),
                        color=color, marker="o", markersize=7, linewidth=2.2, capsize=4,
                        label=label)
        ax.axvline(0.0, color="#333333", linestyle=":", linewidth=1.2)
        ax.set_title(title, fontsize=18)
        ax.set_xlabel(r"Offset applied to the source ($\log P_{\mathrm{app}}$)", fontsize=16)
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.tick_params(labelsize=13)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    axes[0].set_ylabel(r"Test MAE on that source ($\log P_{\mathrm{app}}$)", fontsize=16)
    axes[0].legend(fontsize=14, loc="upper left")

    fig.text(0.5, -0.02, FOOTER, ha="center", va="top", fontsize=12, color="#8B0000")
    fig.tight_layout()
    for path in (out_png, out_pdf):
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}\nwrote {out_pdf}")


def load_target_source_mae(runs_dir: pathlib.Path) -> pd.DataFrame:
    """One row per (mode, subset, offset, split): in-range test MAE on the shifted source.

    The stored tables predate the ``bucket`` column; the y-level rows they hold
    are already in-range only, as ``main_perf.py`` has always scored peptides.
    """
    rows = []
    for path in sorted(runs_dir.glob("*_chemprop_shift_*/perf_metrics.csv")):
        match = re.match(r"(single|pair)_chemprop_shift_(\w+?)_(baseline|[mp]\d\.\d\d)$", path.parent.name)
        if match is None:
            raise ValueError(f"unexpected run name {path.parent.name!r}")
        mode, subset, tag = match.groups()
        delta = 0.0 if tag == "baseline" else (1 if tag[0] == "p" else -1) * float(tag[1:])
        metrics = pd.read_csv(path)
        keep = ((metrics.level == "y") & (metrics.group == "test")
                & (metrics.subset == "all") & (metrics.source == subset.lower()))
        for split, mae in zip(metrics.loc[keep, "split"], metrics.loc[keep, "mae"]):
            rows.append(dict(mode=mode, subset=subset, delta=delta, split=int(split), mae=mae * NORM_TO_LOGP))
    if not rows:
        raise FileNotFoundError(f"no shift runs with perf_metrics.csv under {runs_dir}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    RUNS_DIR = pathlib.Path("/home/liuw/GitHub/EnsemFormer/experiments/fig6_shift_chemprop")
    OUT_DIR = _REPO_ROOT / "figs"

    build_figure(RUNS_DIR, OUT_DIR / "shift_experiment_stored_runs.png", OUT_DIR / "shift_experiment_stored_runs.pdf")
