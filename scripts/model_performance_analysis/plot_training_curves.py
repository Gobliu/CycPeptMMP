"""Plot training curves — one subplot per experiment.

Each CSV must have columns: epoch, train_loss, valid_metric
"""

import pathlib

import matplotlib.pyplot as plt
import pandas as pd

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

# Wong palette (colorblind-friendly)
BLUE = "#0072B2"
VERMILLION = "#D55E00"

# ---- Edit these ----
CURVE_CSVS = [
    REPO_ROOT / "experiments/dmpnn/no_pretrain/dmpnn_split0_curve.csv",
    REPO_ROOT / "experiments/painn/run_painn_ensemble_2env_split0/painn_2env_curve.csv",
    REPO_ROOT / "experiments/gemnet/run_gemnet_ensemble_nscc/gemnet_nscc_curve.csv",
]
METRIC_NAME = "Valid RMSE"
# ---------------------


def main():
    n = len(CURVE_CSVS)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, csv_path in zip(axes, CURVE_CSVS):
        df = pd.read_csv(csv_path)

        ax.plot(df["epoch"], df["train_loss"], color=BLUE, label="Train Loss", linewidth=1.5)
        ax.plot(df["epoch"], df["valid_metric"], color=VERMILLION, label=METRIC_NAME, linewidth=1.5)

        ax.set_xlabel("Epoch", fontsize=16)
        ax.set_ylabel("Loss / Metric", fontsize=16)
        ax.set_title(csv_path.stem, fontsize=18)
        ax.legend(fontsize=14)
        ax.tick_params(labelsize=13)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
