"""Held-out directional-confidence eval: pair-significance vs single baseline.

The pair significance_bce model emits, per edge, a directional confidence
s = P(i more permeable than j). This script asks the experiment's headline
question on the TEST edges:

    On out-range (clamp-vs-interior) pairs — where one peptide sits at the
    detection-limit floor — does the pair model order/calibrate the direction
    better than single mode can?

Single cannot emit a pair confidence directly, so we POST-PROCESS its
per-peptide predictions into one: for an edge (i, j) with single y-predictions
y_i, y_j, the single confidence is

    s_single = Phi( (y_i - y_j) / SE_DIFF ),   SE_DIFF = 0.13 (scaled noise floor)

— the same Phi(Delta / SE_DIFF) map used to build the pair model's soft labels
(see docs/design/noise-floor-derivation.md), so the two confidences are on the
same scale. The thesis: on clamp-vs-interior edges single's y-prediction for the
clamped peptide is regressed toward the mean (it cannot reach the floor), so its
post-processed confidence is capped, while the pair model was trained (one-sided
censored loss) to push past the floor.

Edges are split by regime (R2_test / R3_test) and by censor bucket:
    in_range           — neither endpoint clamped (|PAMPA_norm| < 1)
    clamp-vs-interior  — exactly one endpoint clamped (the out-range edges)
Per group we report, over DECISIVE edges (|Delta_true| > 0.21), for each model:
    dir_acc   — fraction with the confident side on the true side
    AUC       — ranking of confidence vs the true direction
    mean_conf — average confidence on the true-direction target (how hard the
                model commits); the clamp gap is the point of the experiment
    brier     — mean (conf - 1[true direction])^2, a calibration proxy

The true DIRECTION (sign of Delta_true) is reliable even for a clamp edge: the
clamped endpoint is truly beyond the floor, so the recorded sign is correct (the
magnitude is only a lower bound).

Requires the pair run's per_pair_predictions.pkl to carry a ``confidence``
column (i.e. an inference of a significance_bce run — see main_infer_pair.py).
chemprop2d predictions -> run in any env with pandas/scipy/sklearn (mmp-unified).
Edit the constants below for a different run / backbone / single baseline.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.special import ndtr                 # standard-normal CDF Phi
from sklearn.metrics import average_precision_score, roc_auc_score

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

CSV = pathlib.Path(
    "/home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D_postWuXi.csv"
)
PAIR_SIG_RUN       = "pair_chemprop_sig_clip_ep3000"          # significance_bce pair run
SINGLE_BASELINE_RUN = "single_chemprop_censored_clip_ep3000"  # per-peptide baseline
RUN_VERSION  = 0
N_SPLITS     = 10
TEST_REGIMES = ("R2_test", "R3_test")

SE_DIFF      = 0.13    # scaled pampa_diff noise-floor SE (single confidence + label scale)
DECISIVE_TAU = 0.21    # |Delta_true| decisive threshold = 1.645 * SE_DIFF (90% coverage)
F1_THRESHOLDS = (0.90, 0.95, 0.99)   # confidence cutoffs for the "act only when sure" P/R/F1


def main() -> None:
    rows = _collect_rows()
    if not rows:
        raise FileNotFoundError(
            f"no per-split predictions found for pair run {PAIR_SIG_RUN!r}; "
            "run main_infer_pair.py on it first."
        )
    df = pd.concat(rows, ignore_index=True)
    n_missing_single = int(df["single_conf"].isna().sum())
    print(f"pair run:   {PAIR_SIG_RUN}")
    print(f"single run: {SINGLE_BASELINE_RUN}")
    print(f"test edges pooled over splits: {len(df)} "
          f"(single-conf missing for {n_missing_single})")
    _report(df)
    _report_f1(df)


# ---------------------------------------------------------------------------
# Per-split assembly: pair confidence + single post-processed confidence
# ---------------------------------------------------------------------------
def _collect_rows() -> list[pd.DataFrame]:
    out: list[pd.DataFrame] = []
    for k in range(N_SPLITS):
        pair_pkl = (_REPO_ROOT / "experiments" / PAIR_SIG_RUN
                    / f"split{k}" / f"run_{RUN_VERSION}" / "per_pair_predictions.pkl")
        single_csv = (_REPO_ROOT / "experiments" / SINGLE_BASELINE_RUN
                      / f"split{k}" / f"run_{RUN_VERSION}" / "per_peptide_predictions.csv")
        if not pair_pkl.exists() or not single_csv.exists():
            print(f"  split{k}: skip (missing "
                  f"{'pair pkl' if not pair_pkl.exists() else 'single csv'})")
            continue

        pair = pd.read_pickle(pair_pkl)
        if "confidence" not in pair.columns:
            raise ValueError(
                f"{pair_pkl} has no 'confidence' column — not a significance_bce "
                "inference. Re-run main_infer_pair.py on a significance run."
            )
        pair = pair[pair["regime"].isin(TEST_REGIMES)].copy()
        if len(pair) == 0:
            continue

        y_pred = _load_single_pred(single_csv)
        roles = _load_split_roles(k)
        pair["single_conf"] = [
            _single_conf_edge(int(i), int(j), float(pi), float(pj), reg, y_pred, roles)
            for i, j, pi, pj, reg in zip(
                pair["id_i"], pair["id_j"], pair["pampa_i"], pair["pampa_j"], pair["regime"],
            )
        ]
        pair["split"] = k
        out.append(pair[[
            "split", "regime", "id_i", "id_j", "confidence", "single_conf",
            "delta_y_true", "pampa_i", "pampa_j",
        ]])
    return out


def _load_single_pred(single_csv: pathlib.Path) -> dict[int, float]:
    s = pd.read_csv(single_csv)
    return dict(zip(s["CycPeptMPDB_ID"].astype(int), s["pred"].astype(float)))


def _load_split_roles(k: int) -> dict[int, str]:
    """Per-peptide train/val/test role for split ``k`` (from the split CSV's
    ``strat_split_{k}`` column). Used to find the R2 'anchor' — the one endpoint
    that is in TRAIN and whose true PAMPA_norm is therefore known."""
    s = pd.read_csv(CSV, low_memory=False)
    return dict(zip(s["CycPeptMPDB_ID"].astype(int), s[f"strat_split_{k}"].astype(str)))


def _single_conf_edge(
    id_i: int, id_j: int, pampa_i: float, pampa_j: float,
    regime: str, y_pred: dict[int, float], roles: dict[int, str],
) -> float:
    """Single's directional confidence Phi((y_i - y_j) / SE_DIFF) for the (i, j)
    ordering, regime-aware.

    R2 edges have exactly one TRAIN endpoint (the 'anchor'); in the lead-opt
    scenario its measured PAMPA_norm is KNOWN, so single uses that endpoint's
    TRUTH (pampa_*) and its per-peptide PREDICTION only for the held-out endpoint
    (matches performance_metrics.py::y_to_delta_y). R3 edges are both held out ->
    prediction for both. NaN if a needed prediction is missing.
    """
    if regime.startswith("R2"):
        if roles.get(id_i) == "train":
            y_i, y_j = pampa_i, y_pred.get(id_j)          # i = anchor (truth), j = held-out (pred)
        elif roles.get(id_j) == "train":
            y_i, y_j = y_pred.get(id_i), pampa_j          # j = anchor (truth), i = held-out (pred)
        else:
            # R2 by definition has one train endpoint; fall back to pred/pred if
            # the split roles somehow disagree with the pkl's regime label.
            y_i, y_j = y_pred.get(id_i), y_pred.get(id_j)
    else:  # R3: both endpoints held out
        y_i, y_j = y_pred.get(id_i), y_pred.get(id_j)
    if y_i is None or y_j is None:
        return float("nan")
    return float(ndtr((y_i - y_j) / SE_DIFF))


def _single_conf(y_i: float | None, y_j: float | None) -> float:
    """Phi((y_i - y_j) / SE_DIFF); NaN if either endpoint is unpredicted."""
    if y_i is None or y_j is None:
        return float("nan")
    return float(ndtr((y_i - y_j) / SE_DIFF))


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _censor_bucket(pampa_i: np.ndarray, pampa_j: np.ndarray) -> np.ndarray:
    ci = np.abs(pampa_i) == 1.0
    cj = np.abs(pampa_j) == 1.0
    bucket = np.where(ci ^ cj, "clamp-vs-interior", "in_range")
    bucket = np.where(ci & cj, "both-clamped", bucket)   # filtered upstream; guard
    return bucket


def _group_metrics(conf: np.ndarray, true_dir: np.ndarray, decisive: np.ndarray) -> dict:
    """Confidence metrics over the decisive, non-NaN subset. true_dir is 0/1."""
    keep = decisive & ~np.isnan(conf)
    c = conf[keep]
    t = true_dir[keep].astype(float)
    n = len(c)
    if n == 0:
        return {"n": 0, "dir_acc": float("nan"), "auc": float("nan"),
                "mean_conf": float("nan"), "brier": float("nan")}
    dir_acc = float(np.mean((c > 0.5) == (t > 0.5)))
    # mean confidence expressed on the true-direction target: how hard the model
    # commits to the correct side (== c where t==1, 1-c where t==0).
    mean_conf = float(np.mean(np.where(t > 0.5, c, 1.0 - c)))
    brier = float(np.mean((c - t) ** 2))
    auc = float(roc_auc_score(t, c)) if len(np.unique(t)) == 2 else float("nan")
    return {"n": n, "dir_acc": dir_acc, "auc": auc,
            "mean_conf": mean_conf, "brier": brier}


_HEADERS = ["bucket", "model", "n_tot", "n_dec", "dir_acc", "AUC", "mean_conf", "brier"]


def _report(df: pd.DataFrame) -> None:
    true_dir = (df["delta_y_true"].to_numpy() > 0).astype(int)
    decisive = np.abs(df["delta_y_true"].to_numpy()) > DECISIVE_TAU
    bucket   = _censor_bucket(df["pampa_i"].to_numpy(), df["pampa_j"].to_numpy())
    regime   = df["regime"].to_numpy()
    pair_c   = df["confidence"].to_numpy(dtype=float)
    single_c = df["single_conf"].to_numpy(dtype=float)

    def fmt(x, p=3):
        return f"{x:.{p}f}" if x == x else "—"       # NaN -> em-dash

    def rows_for(label: str, gmask: np.ndarray) -> list[list[str]]:
        dec = decisive[gmask]
        td  = true_dir[gmask]
        n_total = int(gmask.sum())
        out = []
        for model, conf in (("pair", pair_c[gmask]), ("single", single_c[gmask])):
            m = _group_metrics(conf, td, dec)
            out.append([
                label if model == "pair" else "", model, str(n_total), str(m["n"]),
                fmt(m["dir_acc"]), fmt(m["auc"]), fmt(m["mean_conf"]), fmt(m["brier"]),
            ])
        return out

    for reg in list(TEST_REGIMES) + ["ALL"]:
        rmask = np.ones(len(df), dtype=bool) if reg == "ALL" else (regime == reg)
        # TOTAL first (all kept test edges, in-range + clamp) — the headline number
        # when the out-range data must be kept — then the per-bucket breakdown.
        rows = rows_for("TOTAL (all)", rmask)
        for bk in ("in_range", "clamp-vs-interior"):
            rows += rows_for(bk, rmask & (bucket == bk))
        print(f"\n=== {reg} ===")
        _render_table(_HEADERS, rows)


def _pr_f1(conf: np.ndarray, y: np.ndarray, thr: float) -> tuple[float, float, float]:
    """Precision / recall / F1 for detecting the positive class (y==1) by conf>thr."""
    pred = conf > thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    p = tp / (tp + fp) if (tp + fp) else float("nan")
    r = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * p * r / (p + r)) if (p == p and r == r and (p + r) > 0) else float("nan")
    return p, r, f1


def _report_f1(df: pd.DataFrame) -> None:
    """Directional detection as a decision: positive = truly i>j (delta_y_true>0),
    score = confidence P(i>j). Reports PR-AUC (average precision; threshold-free) and
    precision / recall / F1 at confidence cutoffs — "if you only act on >cutoff
    confident calls, how precise, and how many do you catch?" — pair vs single,
    over the pooled (ALL-regime) decisive edges. Exposes single's overconfidence:
    single clears a high cutoff often (high recall) but at lower precision."""
    true_dir = (df["delta_y_true"].to_numpy() > 0).astype(int)
    decisive = np.abs(df["delta_y_true"].to_numpy()) > DECISIVE_TAU
    bucket   = _censor_bucket(df["pampa_i"].to_numpy(), df["pampa_j"].to_numpy())
    confs = {"pair": df["confidence"].to_numpy(dtype=float),
             "single": df["single_conf"].to_numpy(dtype=float)}

    def fmt(x):
        return f"{x:.3f}" if x == x else "—"

    print("\n########## DIRECTIONAL DETECTION  "
          "(positive = truly i>j, score = P(i>j), ALL regime, decisive edges) ##########")
    groups = [("TOTAL (all)",        np.ones(len(df), dtype=bool)),
              ("in_range",           bucket == "in_range"),
              ("clamp-vs-interior",  bucket == "clamp-vs-interior")]
    for label, gmask in groups:
        base = gmask & decisive
        prev = float(true_dir[base].mean()) if base.any() else float("nan")
        ap = {}
        for model, c in confs.items():
            keep = base & ~np.isnan(c)
            yk = true_dir[keep]
            ap[model] = (average_precision_score(yk, c[keep])
                         if len(np.unique(yk)) == 2 else float("nan"))
        print(f"\n=== {label}  |  n_dec={int(base.sum())}  |  "
              f"prevalence(i>j)={prev:.3f}  |  "
              f"PR-AUC: pair={fmt(ap['pair'])}  single={fmt(ap['single'])} ===")
        rows = []
        for thr in F1_THRESHOLDS:
            cells = [f"{thr:.2f}"]
            for c in (confs["pair"], confs["single"]):
                keep = base & ~np.isnan(c)
                p, r, f1 = _pr_f1(c[keep], true_dir[keep], thr)
                cells += [fmt(p), fmt(r), fmt(f1)]
            rows.append(cells)
        _render_table(
            ["cutoff", "pair_P", "pair_R", "pair_F1", "sgl_P", "sgl_R", "sgl_F1"],
            rows,
        )


def _render_table(headers: list[str], rows: list[list[str]]) -> None:
    """Print a Unicode box table, columns auto-sized to the widest cell."""
    w = [max(len(headers[c]), *(len(r[c]) for r in rows)) for c in range(len(headers))]
    def line(l, m, r):
        print(l + m.join("─" * (wi + 2) for wi in w) + r)
    def row(cells):
        print("│" + "│".join(f" {c:<{wi}} " for c, wi in zip(cells, w)) + "│")
    line("┌", "┬", "┐")
    row(headers)
    line("├", "┼", "┤")
    for r in rows:
        row(r)
    line("└", "┴", "┘")


if __name__ == "__main__":
    main()
