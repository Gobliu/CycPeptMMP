"""Per-peptide pair-mode predictions, rebuilt from a run's pair predictions.

A pair model predicts differences, so a per-peptide number has to come from the
peptide's measured training anchors::

    y_hat(q | t) = y(t) + Delta_hat(q from t)

averaged over the anchors, with the standard error of that mean as the
uncertainty score ``sigma_q`` of the Methods. That reconstruction was written out four times across
the analysis and figure scripts and got three different answers, so it lives here
once. Three things are easy to get wrong and are handled here:

Orientation. The pair graph stores an edge as ``(id_i, id_j)`` in whatever order
the build happened to enumerate the two peptides, so which column holds the
anchor carries no meaning. Keeping only the rows whose anchor landed in one
column discards about half of every peptide's anchors and drops any peptide
whose anchors all landed in the other one. Both orientations are read, with the
sign set by the side the query sits on.

Roles. Taking a fixed column as the query is worse than arbitrary. In ``R2`` one
endpoint is a training peptide and the other is unseen, so most rows keyed on a
fixed column have a *training* peptide as the query, reconstructed from an unseen
anchor, which is the reverse of the intended measurement. Roles decide which
endpoint is the query.

Censoring. A peptide at the assay floor or ceiling carries a bound, not a value,
and an absolute error against a bound means nothing. In-range anchors and queries
are the default. ``in_range_only=False`` exists for the one question that needs
the censored peptides: whether the model can flag them before synthesis, where
every edge a floor peptide has is out of range.
"""

from __future__ import annotations

import logging
import pathlib

import numpy as np
import pandas as pd

from src.loaders.pair_dataset import clipped_endpoint_mask
from src.metrics.performance_metrics import delta_y_to_y


# Which split role supplies the query peptides of each anchored regime. R3 has no
# entry on purpose: both of its endpoints are unseen, so there is no measured
# anchor to reconstruct from.
_QUERY_ROLE = {"R2_val": "val", "R2_test": "test"}


def reconstruct_from_anchors(
    edges: pd.DataFrame,
    peptides: pd.DataFrame,
    split_k: int,
    *,
    regime: str = "R2_test",
    in_range_only: bool = True,
) -> pd.DataFrame:
    """One row per query peptide that has at least one training anchor.

    Args:
        edges: a run's ``per_pair_predictions`` table, needing ``regime``,
            ``id_i``, ``id_j`` and ``delta_y_pred``.
        peptides: the peptide table the run was trained on. ``PAMPA_norm`` is
            the truth and the anchor value; the split column supplies the roles.
        split_k: which ``strat_split_<k>`` column to read.
        regime: ``R2_test`` or ``R2_val``.
        in_range_only: drop edges with a clipped endpoint, so both the anchor
            and the query are measured values.

    Returns:
        Columns ``pid``, ``source``, ``y_true``, ``y_pred``, ``sigma`` (the
        standard error of ``y_pred`` over its anchors, NaN below two anchors)
        and ``n_anchors``.

    Raises:
        ValueError: ``regime`` is not an anchored regime.
        KeyError: a needed column is missing, or an edge endpoint is absent from
            the peptide table.
    """
    if regime not in _QUERY_ROLE:
        raise ValueError(
            f"regime must be one of {sorted(_QUERY_ROLE)}; got {regime!r}. R3 has no "
            "measured anchor, so there is nothing to reconstruct from."
        )
    role_col = f"strat_split_{split_k}"
    for col, where in ((role_col, "peptide table"), ("PAMPA_norm", "peptide table"),
                       ("Source", "peptide table")):
        if col not in peptides.columns:
            raise KeyError(f"{where} missing column {col!r}")
    for col in ("regime", "id_i", "id_j", "delta_y_pred"):
        if col not in edges.columns:
            raise KeyError(f"pair predictions missing column {col!r}")

    pids = peptides["CycPeptMPDB_ID"].astype(int)
    y_true = dict(zip(pids, peptides["PAMPA_norm"].astype(float)))
    source_of = dict(zip(pids, peptides["Source"]))
    roles = dict(zip(pids, peptides[role_col]))
    train_pids = {p for p, r in roles.items() if r == "train"}
    query_pids = {p for p, r in roles.items() if r == _QUERY_ROLE[regime]}

    pool = edges[edges["regime"] == regime]
    endpoints = set(pool["id_i"].astype(int)) | set(pool["id_j"].astype(int))
    unknown = sorted(endpoints - set(y_true))
    if unknown:
        raise KeyError(
            f"{len(unknown)} {regime} endpoint(s) absent from the peptide table, "
            f"e.g. {unknown[:5]}"
        )

    if in_range_only:
        measured = ~(
            clipped_endpoint_mask(pool["id_i"].map(y_true))
            | clipped_endpoint_mask(pool["id_j"].map(y_true))
        )
        pool = pool[measured]

    recon = delta_y_to_y(
        predictions=pool, pampa_true=y_true,
        train_pids=train_pids, query_pids=query_pids,
    )
    reached = recon[recon["n_neighbors"] >= 1].reset_index(drop=True)
    logging.info(
        "reconstruct_from_anchors %s split %d: %d of %d query peptides reached "
        "(in_range_only=%s), %d with an uncertainty score",
        regime, split_k, len(reached), len(recon), in_range_only,
        int((reached["n_neighbors"] >= 2).sum()),
    )

    return pd.DataFrame({
        "pid":       reached["pid"].astype(int),
        "source":    reached["pid"].map(source_of),
        "y_true":    reached["pid"].map(y_true),
        "y_pred":    reached["y_pred"].to_numpy(dtype=np.float64),
        # Standard error of the anchor mean, not the spread of the estimates: the
        # reported value is the mean, and anchor counts run from 2 to several
        # hundred, so the two are not a constant factor apart.
        "sigma":     (reached["y_pred_std"] / np.sqrt(reached["n_neighbors"])).to_numpy(dtype=np.float64),
        "n_anchors": reached["n_neighbors"].astype(int),
    })


def load_pair_predictions(run_dir: pathlib.Path) -> pd.DataFrame:
    """A run's ``per_pair_predictions.pkl``, with a missing file named plainly.

    Written by ``scripts/main_infer_pair.py``. A run directory that never had
    inference run on it is the usual cause, and the default pandas error does not
    say which run it was.
    """
    path = pathlib.Path(run_dir) / "per_pair_predictions.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run scripts/main_infer_pair.py on this baseline dir first"
        )
    return pd.read_pickle(path)
