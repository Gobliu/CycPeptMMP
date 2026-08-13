"""Delta_y distribution of within-regime pairs, pooled over all 10 splits.

Answers whether the held-out pools carry systematically different permeability
gaps from the training pool. Only WITHIN-regime pairs are counted:

    train  R1       both endpoints in train
    val    R3_val   both endpoints in val
    test   R3_test  both endpoints in test

The cross pairs (R2_val / R2_test, one train endpoint) are excluded, since a
train-vs-heldout pair belongs to neither pool cleanly.

Deltas are read from a run's ``per_pair_predictions.pkl`` because that file
already carries ``delta_y_true`` per edge with its regime label. The values are
a property of the data, not the model, so any run works — but note the
significance runs' loader applied ``clamp_min_absdiff``, so both-clamped and
near-floor one-clamped edges are already gone.

Pooling over splits counts a peptide pair once per split it appears in, under
whichever regime it landed there. That is the intended "average pool" view, not
a set of unique pairs.

Writes a .pt of the raw arrays and a two-panel figure (signed Delta, |Delta|).
"""

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Wong colorblind-safe palette.
_COLORS = {"train": "#0072B2", "val": "#E69F00", "test": "#D55E00"}
_REGIME_OF = {"train": "R1", "val": "R3_val", "test": "R3_test"}


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------
def delta_distribution_report(
    *,
    run_name: str,
    splits: tuple[int, ...],
    decisive_tau: float,
    out_dir: pathlib.Path,
) -> None:
    """Pool within-regime deltas over splits, save the arrays and the figure."""
    deltas = pooled_deltas(run_name=run_name, splits=splits)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'pool':6s} {'n':>10s} {'mean|d|':>9s} {'median|d|':>10s} "
          f"{'q75|d|':>8s} {'q95|d|':>8s} {'frac>tau':>9s}")
    for pool, d in deltas.items():
        a = np.abs(d)
        print(f"{pool:6s} {len(d):>10d} {a.mean():>9.3f} {np.median(a):>10.3f} "
              f"{np.quantile(a, 0.75):>8.3f} {np.quantile(a, 0.95):>8.3f} "
              f"{(a > decisive_tau).mean():>9.3f}")

    pt_path = out_dir / "delta_distribution.pt"
    torch.save(
        {
            "deltas":        {k: torch.from_numpy(v) for k, v in deltas.items()},
            "run_name":      run_name,
            "splits":        list(splits),
            "regime_of":     _REGIME_OF,
            "decisive_tau":  decisive_tau,
        },
        pt_path,
    )
    print(f"\nwrote {pt_path}")

    fig_path = out_dir / "delta_distribution.png"
    plot_delta_distribution(deltas, decisive_tau=decisive_tau, out_path=fig_path)
    print(f"wrote {fig_path}")


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_delta_distribution(
    deltas: dict[str, np.ndarray],
    *,
    decisive_tau: float,
    out_path: pathlib.Path,
) -> None:
    """Two panels: signed Delta (left) and |Delta| (right), density-normalised.

    Density normalisation is required because the train pool is ~60x larger
    than the held-out pools; raw counts would compare sizes, not shapes.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for pool, d in deltas.items():
        axes[0].hist(d, bins=np.linspace(-2, 2, 161), density=True,
                     histtype="step", linewidth=2, color=_COLORS[pool],
                     label=f"{pool} (n={len(d):,})")
        axes[1].hist(np.abs(d), bins=np.linspace(0, 2, 81), density=True,
                     histtype="step", linewidth=2, color=_COLORS[pool],
                     label=f"{pool} (n={len(d):,})")

    axes[0].set_xlabel(r"$\Delta$ (PAMPA_norm difference)", fontsize=16)
    axes[0].set_title(r"Signed $\Delta$", fontsize=18)
    axes[0].set_xticks(np.arange(-2, 2.1, 1.0))

    axes[1].axvline(decisive_tau, color="black", linestyle="--", linewidth=1.5)
    axes[1].text(decisive_tau, axes[1].get_ylim()[1] * 0.92,
                 rf"  $\tau$={decisive_tau}", fontsize=14, va="top")
    axes[1].set_xlabel(r"$|\Delta|$", fontsize=16)
    axes[1].set_title(r"$|\Delta|$", fontsize=18)
    axes[1].set_xticks(np.arange(0, 2.1, 0.5))

    for ax in axes:
        ax.set_ylabel("density", fontsize=16)
        ax.tick_params(labelsize=13)
        ax.legend(fontsize=14)

    fig.suptitle("Within-regime pair deltas, pooled over 10 splits", fontsize=18)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def pooled_deltas(*, run_name: str, splits: tuple[int, ...]) -> dict[str, np.ndarray]:
    """{pool: concatenated delta_y_true} over splits, within-regime pairs only."""
    chunks: dict[str, list[np.ndarray]] = {pool: [] for pool in _REGIME_OF}
    for k in splits:
        pkl = _REPO_ROOT / "experiments" / run_name / f"split{k}" / "run_0" / "per_pair_predictions.pkl"
        if not pkl.exists():
            raise FileNotFoundError(f"missing predictions for split {k}: {pkl}")
        df = pd.read_pickle(pkl)
        for pool, regime in _REGIME_OF.items():
            chunks[pool].append(df.loc[df["regime"] == regime, "delta_y_true"].values)
    return {pool: np.concatenate(v).astype(np.float32) for pool, v in chunks.items()}


if __name__ == "__main__":
    RUN_NAME     = "pair_chemprop_sig_clip_ep3000"
    SPLITS       = tuple(range(10))
    DECISIVE_TAU = 0.21
    OUT_DIR      = _REPO_ROOT / "experiments" / "_delta_distribution"

    delta_distribution_report(
        run_name=RUN_NAME,
        splits=SPLITS,
        decisive_tau=DECISIVE_TAU,
        out_dir=OUT_DIR,
    )
