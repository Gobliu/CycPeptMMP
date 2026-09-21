"""Can the models tell, before synthesis, which peptides come back off-scale?

PAMPA cannot read below log P_app = -8, so 331 of the 5,426 benchmark peptides
carry a bound instead of a value (``PAMPA_norm == -1``). Their error cannot be
scored, but the decision they represent can: flag the analogues that will be
undetectable and skip them.

This is a way of reading predictions that already exist, not a second model.
Every test peptide gets one predicted value and the question is whether the
floor peptides sit below the measurable ones.

  single   the model's own per-peptide prediction.
  pair     anchor reconstruction, ``y(t) + Delta_hat(q from t)`` averaged over
           the peptide's training anchors. Unlike the in-range evaluation this
           keeps the out-range edges, which are the only edges a floor peptide
           has.

Reported per backbone and per source: ROC AUC, average precision, and the
precision at the operating point that flags exactly as many peptides as are
truly at the floor (there precision equals recall). Both modes are scored on
the same peptides, so a peptide the pair reconstruction cannot reach is
dropped from both.
"""

import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

BACKBONES = {
    "Chemprop":    ("single_chemprop2d_7sources_h1024_cos1000", "pair_chemprop2d_7sources_h1024_cos1000"),
    "GIN-VN":      ("single_gin_vn_7sources_h1024_cos1000", "pair_gin_vn_7sources_h1024_cos1000"),
    "GraphGPS":    ("single_graphgps_lr3e4_7sources_h1024_cos1000", "pair_graphgps_lr3e4_7sources_h1024_cos1000"),
    "AttentiveFP": ("single_attentivefp_7sources_h1024_cos1000", "pair_attentivefp_7sources_h1024_cos1000"),
}
CLAMP_TOL = 1e-5
FLOOR = -1.0


def report_floor_detection(splits: range) -> pd.DataFrame:
    """Score every backbone and split, then print the pooled summary."""
    peptides = pd.read_csv(_REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv")
    y_true = dict(zip(peptides["CycPeptMPDB_ID"], peptides["PAMPA_norm"]))
    source_of = dict(zip(peptides["CycPeptMPDB_ID"], peptides["Source"]))

    rows = []
    for backbone, (single_run, pair_run) in BACKBONES.items():
        for split in splits:
            scored = score_one_split(single_run, pair_run, split, y_true, source_of)
            rows.extend(metric_rows(scored, backbone, split))
    table = pd.DataFrame(rows)

    print("\n=== pooled over sources, mean over 10 splits")
    print(summarize(table[table["source"] == "all"]).to_string())
    print("\n=== by source, mean over 10 splits and 4 backbones")
    print(summarize(table[table["source"] != "all"], by="source").to_string())
    return table


def score_one_split(single_run: str, pair_run: str, split: int,
                    y_true: dict, source_of: dict) -> pd.DataFrame:
    """One row per test peptide: truth, source, and both modes' predictions."""
    single = pd.read_csv(_REPO_ROOT / "experiments" / single_run / f"split{split}" / "run_0"
                         / "per_peptide_predictions.csv")
    test = single[single["role"] == "test"]
    pair_pred = anchor_reconstruction(pair_run, split, y_true)

    frame = pd.DataFrame({
        "pid": test["CycPeptMPDB_ID"].to_numpy(),
        "truth": test["CycPeptMPDB_ID"].map(y_true).to_numpy(),
        "source": test["CycPeptMPDB_ID"].map(source_of).to_numpy(),
        "single": test["pred"].to_numpy(),
        "pair": test["CycPeptMPDB_ID"].map(pair_pred).to_numpy(),
    })
    frame["at_floor"] = frame["truth"] <= FLOOR + CLAMP_TOL
    at_ceiling = frame["truth"] >= -FLOOR - CLAMP_TOL
    return frame[~at_ceiling & frame["pair"].notna()].reset_index(drop=True)


def anchor_reconstruction(pair_run: str, split: int, y_true: dict) -> dict:
    """Mean of y(anchor) + predicted difference over a peptide's R2 test edges.

    Both buckets are kept: a floor peptide's edges are all out-range, so the
    in-range filter used elsewhere would leave it with no prediction at all.
    """
    edges = pd.read_pickle(_REPO_ROOT / "experiments" / pair_run / f"split{split}" / "run_0"
                           / "per_pair_predictions.pkl")
    edges = edges[edges["regime"] == "R2_test"]
    y_i = edges["id_i"].map(y_true)
    y_j = edges["id_j"].map(y_true)
    # The train anchor is whichever endpoint is not the query; recover it from
    # the stored true difference, which is always y_i - y_j.
    from_j = pd.DataFrame({"query": edges["id_i"], "value": y_j + edges["delta_y_pred"]})
    from_i = pd.DataFrame({"query": edges["id_j"], "value": y_i - edges["delta_y_pred"]})
    # Each row pairs a query with the other endpoint's measured value. In R2
    # exactly one endpoint is a training peptide, so the rows keyed on a
    # training pid are the invalid orientation; the caller only ever looks up
    # test pids, which leaves every estimate anchored on a measured value.
    return pd.concat([from_j, from_i]).groupby("query")["value"].mean().to_dict()


def metric_rows(scored: pd.DataFrame, backbone: str, split: int) -> list:
    """AUC, average precision and precision-at-k for each mode, all and per source."""
    out = []
    for source, group in [("all", scored)] + list(scored.groupby("source")):
        n_floor = int(group["at_floor"].sum())
        if n_floor == 0 or n_floor == len(group):
            continue
        for mode in ("single", "pair"):
            score = -group[mode].to_numpy()          # lower prediction -> more likely at floor
            label = group["at_floor"].to_numpy()
            flagged = np.argsort(-score)[:n_floor]   # flag exactly as many as are truly at the floor
            out.append(dict(
                backbone=backbone, split=split, source=source, mode=mode,
                n=len(group), n_floor=n_floor,
                auc=roc_auc_score(label, score),
                ap=average_precision_score(label, score),
                prec_at_k=label[flagged].mean(),
            ))
    return out


def summarize(table: pd.DataFrame, by: str = None) -> pd.DataFrame:
    """Mean of each metric, single beside pair."""
    keys = ([by] if by else []) + ["mode"]
    wide = table.groupby(keys)[["n", "n_floor", "auc", "ap", "prec_at_k"]].mean().round(3)
    return wide.unstack("mode")


if __name__ == "__main__":
    SPLITS = range(10)

    report_floor_detection(SPLITS)
