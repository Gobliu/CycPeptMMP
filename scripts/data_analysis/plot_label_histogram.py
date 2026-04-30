"""Histogram of PAMPA labels for all peptides in CycPeptMPDB-4D."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CSV_PATH = REPO_ROOT / "data" / "CycPeptMPDB-4D.csv"
OUT_PATH = REPO_ROOT / "figures" / "label_histogram.png"

LABEL_MIN = -8.0
LABEL_MAX = -4.0
N_BINS = 41

WONG_BLUE = "#0072B2"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    pampa = df["PAMPA"].to_numpy(dtype=float)
    clamped = np.clip(pampa, LABEL_MIN, LABEL_MAX)
    n_below = int((pampa < LABEL_MIN).sum())
    n_above = int((pampa > LABEL_MAX).sum())

    fig, ax = plt.subplots(figsize=(9, 6))
    bins = np.linspace(LABEL_MIN, LABEL_MAX, N_BINS)
    ax.hist(clamped, bins=bins, color=WONG_BLUE,
            edgecolor="white", linewidth=0.5)
    ax.set_xlabel("PAMPA (clamped to [-8, -4])", fontsize=16)
    ax.set_ylabel("count", fontsize=16)
    ax.set_title(
        f"CycPeptMPDB-4D label distribution  "
        f"(n = {len(pampa)}; var = {clamped.var(ddof=1):.2f})",
        fontsize=18,
    )
    ax.set_xticks(np.arange(LABEL_MIN, LABEL_MAX + 0.01, 0.5))
    ax.tick_params(labelsize=13)
    fig.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=160)
    plt.close(fig)

    print(f"n = {len(pampa)} (clamped from <{LABEL_MIN}: {n_below}, "
          f">{LABEL_MAX}: {n_above})")
    print(f"mean = {clamped.mean():.3f}   var = {clamped.var(ddof=1):.3f}")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
