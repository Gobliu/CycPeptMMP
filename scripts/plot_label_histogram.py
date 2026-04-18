"""Histogram of PAMPA labels clamped to [-8, -4]."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "data" / "CycPeptMPDB-4D.csv"

CLAMP_LO, CLAMP_HI = -8.0, -4.0

df = pd.read_csv(CSV_PATH)
raw = df["PAMPA"].to_numpy(dtype=float)
clamped = np.clip(raw, CLAMP_LO, CLAMP_HI)

# Bins: [-8,-7) | [-7,-6) | [-6,-5) | [-5,-4]
bin_labels = ["[−8, −7)", "[−7, −6)", "[−6, −5)", "[−5, −4]"]
counts = np.zeros(len(bin_labels), dtype=int)

for v in clamped:
    if -8.0 <= v < -7.0:
        counts[0] += 1
    elif -7.0 <= v < -6.0:
        counts[1] += 1
    elif -6.0 <= v < -5.0:
        counts[2] += 1
    elif -5.0 <= v <= -4.0:
        counts[3] += 1

# --- plot ---------------------------------------------------------------
wong_blue = "#0072B2"

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(bin_labels))
bars = ax.bar(x, counts, color=wong_blue, edgecolor="black", linewidth=0.6)

for bar, c in zip(bars, counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(counts) * 0.01,
        str(c),
        ha="center",
        va="bottom",
        fontsize=13,
    )

ax.set_xticks(x)
ax.set_xticklabels(bin_labels, fontsize=13)
ax.set_ylabel("Count", fontsize=16)
ax.set_xlabel("PAMPA (log Papp, clamped to [−8, −4])", fontsize=16)
ax.set_title("Label Distribution", fontsize=18)
ax.tick_params(axis="y", labelsize=13)

fig.tight_layout()
out_path = REPO_ROOT / "figures" / "label_histogram.png"
out_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_path, dpi=150)
print(f"Saved → {out_path}")
print(f"Total: {counts.sum()}  |  per-bin: {dict(zip(bin_labels, counts))}")
