"""Tests for src/metrics/performance_metrics.py."""

import numpy as np
import pandas as pd
import pytest

from src.metrics.performance_metrics import (
    compute_brier_score,
    compute_censored_mae_delta,
    compute_directional_accuracy,
    compute_mae,
    compute_metrics_delta,
    compute_metrics_y,
    compute_pr_auc,
    compute_rmse,
    compute_spearman,
    delta_y_to_y,
    y_to_delta_y,
)


# ---------------------------------------------------------------------------
# Generic metrics (work for both y and Delta_y)
# ---------------------------------------------------------------------------
def test_mae_perfect_is_zero():
    pred = np.array([0.1, 0.2, -0.3])
    assert compute_mae(pred, pred) == 0.0


def test_rmse_perfect_is_zero():
    pred = np.array([0.1, 0.2, -0.3])
    assert compute_rmse(pred, pred) == 0.0


def test_rmse_penalises_the_tail_harder_than_mae():
    """Same total absolute error, concentrated in one point instead of spread."""
    true = np.zeros(4)
    spread = np.array([0.4, 0.4, 0.4, 0.4])
    spiked = np.array([1.6, 0.0, 0.0, 0.0])
    assert compute_mae(spread, true) == pytest.approx(compute_mae(spiked, true))
    assert compute_rmse(spiked, true) > compute_rmse(spread, true)


def test_spearman_perfect_is_one():
    rng = np.random.default_rng(0)
    true = rng.standard_normal(50)
    assert compute_spearman(true, true) == pytest.approx(1.0)


def test_spearman_anti_correlated_is_minus_one():
    rng = np.random.default_rng(0)
    true = rng.standard_normal(50)
    assert compute_spearman(-true, true) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# PR-AUC, pair-Delta protocol (reorient=True, cutoff=0.43)
# ---------------------------------------------------------------------------
def test_pr_auc_delta_perfect_pred_is_one():
    # POS pairs have large positive delta; HARD has small.
    delta_true = np.array([0.8, 0.7, 0.1, 0.0, -0.1, -0.7, -0.8])
    ap, n_pos = compute_pr_auc(delta_true, delta_true, cutoff=0.43, reorient=True)
    assert ap == pytest.approx(1.0)
    assert n_pos == 4   # |delta| > 0.43 in both directions, all flipped to POS


def test_pr_auc_delta_perfect_pred_random_mixed_signs():
    # Larger random mix: ~half the directional pairs are originally POS and
    # half NEG. Re-orientation should flip the NEGs onto the +-side; perfect
    # predictor should then give AP = 1.0 and n_pos = total |delta| > tau
    # regardless of original sign.
    rng = np.random.default_rng(7)
    delta_true = rng.uniform(-1.0, 1.0, size=200)
    ap, n_pos = compute_pr_auc(delta_true, delta_true, cutoff=0.43, reorient=True)
    expected_n_pos = int((np.abs(delta_true) > 0.43).sum())
    assert n_pos == expected_n_pos
    assert ap == pytest.approx(1.0)
    # Sanity: both signs really are present.
    assert (delta_true > 0.43).any()
    assert (delta_true < -0.43).any()


def test_pr_auc_delta_sign_flipped_below_baseline():
    # Sign-flipped predictor: |delta_pred| matches but sign is wrong everywhere.
    # Under the re-orientation protocol, sign errors land below 0 -> PR-AUC
    # should be below the random baseline (= n_pos / total).
    rng = np.random.default_rng(0)
    delta_true = rng.standard_normal(200) * 0.6
    ap, n_pos = compute_pr_auc(-delta_true, delta_true, cutoff=0.43, reorient=True)
    baseline = n_pos / len(delta_true)
    assert ap < baseline


def test_pr_auc_delta_no_positives_returns_nan():
    # All deltas inside HARD band -> no directional pairs to detect.
    delta_true = np.array([0.1, 0.2, -0.3, 0.05])
    delta_pred = np.array([0.0, 0.0, 0.0, 0.0])
    ap, n_pos = compute_pr_auc(delta_pred, delta_true, cutoff=0.43, reorient=True)
    assert np.isnan(ap)
    assert n_pos == 0


# ---------------------------------------------------------------------------
# PR-AUC, per-peptide y protocol (reorient=False, cutoff=0.0)
# ---------------------------------------------------------------------------
def test_pr_auc_y_perfect_pred_is_one():
    # High-permeability class is y > 0; perfect predictor places them all
    # at the top of the ranking.
    rng = np.random.default_rng(0)
    y_true = rng.standard_normal(100)   # ~half above 0, ~half below
    ap, n_pos = compute_pr_auc(y_true, y_true, cutoff=0.0, reorient=False)
    assert ap == pytest.approx(1.0)
    assert n_pos == int((y_true > 0).sum())
    # Sanity: positives are a real minority class.
    assert 0 < n_pos < len(y_true)


def test_pr_auc_y_sign_flipped_below_baseline():
    # Negating the predictor inverts the ranking. Without re-orientation
    # this is recoverable nowhere; AP should drop well below baseline.
    rng = np.random.default_rng(0)
    y_true = rng.standard_normal(200)
    ap, n_pos = compute_pr_auc(-y_true, y_true, cutoff=0.0, reorient=False)
    baseline = n_pos / len(y_true)
    assert ap < baseline


def test_pr_auc_y_no_positives_returns_nan():
    y_true = np.array([-0.1, -0.5, -1.0, -0.2])  # all below cutoff = 0
    y_pred = np.array([0.0, 0.0, 0.0, 0.0])
    ap, n_pos = compute_pr_auc(y_pred, y_true, cutoff=0.0, reorient=False)
    assert np.isnan(ap)
    assert n_pos == 0


def test_pr_auc_y_no_reorient_means_signs_matter():
    # Build a case where re-orient would change the result. Two negative-y
    # peptides; their predictions are positive (sign-flip). With reorient=True
    # this would be a "directional class with sign-correct predictions" and
    # score high. With reorient=False (the y protocol) it's a low-class
    # peptide getting an inappropriately high score -> hurts ranking.
    y_true = np.array([-1.0, -0.5, 0.3, 0.6])
    y_pred = np.array([+0.9, +0.8, 0.3, 0.6])   # negatives get high scores
    ap, _ = compute_pr_auc(y_pred, y_true, cutoff=0.0, reorient=False)
    # Baseline = 2/4 = 0.5. Top-ranked are the (wrong) negatives, so AP < baseline.
    assert ap < 0.5


# ---------------------------------------------------------------------------
# Bundle functions
# ---------------------------------------------------------------------------
def test_compute_metrics_delta_keys():
    pred = np.array([0.5, -0.5, 0.0])
    true = np.array([0.5, -0.5, 0.0])
    m = compute_metrics_delta(pred, true, regime="R2_val")
    assert set(m) == {
        "R2_val/n",
        "R2_val/MAE",
        "R2_val/spearman",
        "R2_val/pr_auc",
        "R2_val/n_pos",
    }
    assert m["R2_val/n"] == 3
    assert m["R2_val/MAE"] == 0.0


def test_compute_metrics_delta_empty_regime():
    m = compute_metrics_delta(np.array([]), np.array([]), regime="R3_val")
    assert m == {"R3_val/n": 0}


def test_compute_metrics_y_keys():
    rng = np.random.default_rng(0)
    y_true = rng.standard_normal(20)
    m = compute_metrics_y(y_true, y_true, group="val")
    assert set(m) == {
        "val/n",
        "val/MAE",
        "val/spearman",
        "val/pr_auc",
        "val/n_pos",
    }
    assert m["val/n"] == 20
    assert m["val/MAE"] == 0.0
    assert m["val/spearman"] == pytest.approx(1.0)
    assert m["val/pr_auc"] == pytest.approx(1.0)


def test_compute_metrics_y_empty_group():
    m = compute_metrics_y(np.array([]), np.array([]), group="test")
    assert m == {"test/n": 0}


def test_compute_metrics_y_custom_cutoff():
    # cutoff = 0.5 -> only y_true > 0.5 counts as positive.
    y_true = np.array([0.0, 0.3, 0.6, 0.8, -0.2])
    y_pred = y_true.copy()  # perfect
    m = compute_metrics_y(y_pred, y_true, group="g", cutoff=0.5)
    assert m["g/n"] == 5
    assert m["g/n_pos"] == 2   # only 0.6 and 0.8 are > 0.5
    assert m["g/pr_auc"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# y <-> Delta_y conversion
# ---------------------------------------------------------------------------
def test_y_to_delta_y_r2_i_side_anchor():
    # Canonical edge (3, 1): i=3 (test), j=1 (train). i in train? no, j in train? yes.
    # Δ_pred = y_pred(i) - pampa_true(j).
    y_pred     = {3: 0.45}                       # test side, model pred
    pampa_true = {1: 0.10}                       # train side anchor
    edges = pd.DataFrame({"id_i": [3], "id_j": [1]})
    delta = y_to_delta_y(
        y_pred, edges, regime="R2_test",
        pampa_true=pampa_true, train_pids={1},
    )
    np.testing.assert_allclose(delta, [0.35])    # 0.45 - 0.10


def test_y_to_delta_y_r2_j_side_anchor():
    # Canonical edge (5, 9): i=5 (train), j=9 (test). i in train? yes.
    # Δ_pred = pampa_true(i) - y_pred(j).
    y_pred     = {9: 0.40}                       # test side, model pred
    pampa_true = {5: 0.50}                       # train side anchor
    edges = pd.DataFrame({"id_i": [5], "id_j": [9]})
    delta = y_to_delta_y(
        y_pred, edges, regime="R2_val",
        pampa_true=pampa_true, train_pids={5},
    )
    np.testing.assert_allclose(delta, [0.10])    # 0.50 - 0.40


def test_y_to_delta_y_r3_pure_subtract():
    # R3: neither endpoint in train → pure y_pred(i) - y_pred(j); anchor args ignored.
    y_pred = {1: 0.1, 2: 0.3, 3: 0.6}
    edges = pd.DataFrame({"id_i": [2, 3, 3], "id_j": [1, 1, 2]})
    delta = y_to_delta_y(
        y_pred, edges, regime="R3_test",
        pampa_true={},                # would be irrelevant; ignored on R3
        train_pids=set(),             # ditto
    )
    np.testing.assert_allclose(delta, [0.2, 0.5, 0.3])


def test_y_to_delta_y_r3_ignores_anchor_args():
    # Same R3 dispatch but with non-empty train_pids and pampa_true that would
    # produce a different result on the R2 branch. R3 must still do pure subtract.
    y_pred     = {1: 0.10, 2: 0.30}
    pampa_true = {1: 0.99, 2: 0.99}   # bogus anchors; R3 must NOT use them
    edges = pd.DataFrame({"id_i": [2], "id_j": [1]})
    delta = y_to_delta_y(
        y_pred, edges, regime="R3_val",
        pampa_true=pampa_true, train_pids={1, 2},
    )
    np.testing.assert_allclose(delta, [0.20])    # 0.30 - 0.10, NOT 0.99-0.99=0


def test_y_to_delta_y_r2_no_train_endpoint_raises():
    # R2 sanity check: an edge with neither endpoint in train_pids is not a
    # real R2 edge — the function refuses rather than silently fall through.
    y_pred     = {3: 0.45, 9: 0.40}
    pampa_true = {1: 0.10}
    edges = pd.DataFrame({"id_i": [3], "id_j": [9]})    # neither in train_pids={1}
    with pytest.raises(ValueError, match="neither endpoint"):
        y_to_delta_y(
            y_pred, edges, regime="R2_test",
            pampa_true=pampa_true, train_pids={1},
        )


def test_y_to_delta_y_invalid_regime_raises():
    edges = pd.DataFrame({"id_i": [1], "id_j": [2]})
    with pytest.raises(ValueError, match="regime must start with"):
        y_to_delta_y(
            {1: 0.0, 2: 0.0}, edges, regime="R1",
            pampa_true={}, train_pids=set(),
        )


def test_delta_y_to_y_i_side_query():
    # Canonical edge (i, j) with i > j; query on i-side, train on j-side.
    pampa_true = {1: 0.1, 2: 0.2}
    preds = pd.DataFrame({
        "id_i":         [3,   4  ],
        "id_j":         [1,   2  ],
        "delta_y_pred": [0.4, 0.3],
    })
    out = delta_y_to_y(preds, pampa_true, train_pids={1, 2}, query_pids={3, 4})
    assert out.loc[out.pid == 3, "y_pred"].iloc[0] == pytest.approx(0.5)   # 0.1 + 0.4
    assert out.loc[out.pid == 4, "y_pred"].iloc[0] == pytest.approx(0.5)   # 0.2 + 0.3
    assert (out["n_neighbors"] == 1).all()


def test_delta_y_to_y_j_side_query_sign_flip():
    # Canonical edge (i, j) with i > j; query on j-side, train on i-side.
    pampa_true = {5: 0.5, 6: 0.6}
    preds = pd.DataFrame({
        "id_i":         [5,   6  ],
        "id_j":         [1,   2  ],
        "delta_y_pred": [0.4, 0.4],   # y(i) - y(j) = 0.5-0.1 and 0.6-0.2
    })
    out = delta_y_to_y(preds, pampa_true, train_pids={5, 6}, query_pids={1, 2})
    assert out.loc[out.pid == 1, "y_pred"].iloc[0] == pytest.approx(0.1)   # 0.5 - 0.4
    assert out.loc[out.pid == 2, "y_pred"].iloc[0] == pytest.approx(0.2)   # 0.6 - 0.4


def test_delta_y_to_y_zero_neighbors_returns_nan():
    pampa_true = {1: 0.1, 2: 0.2}
    preds = pd.DataFrame({
        "id_i":         [3],
        "id_j":         [1],
        "delta_y_pred": [0.5],
    })
    # Query pid 99 doesn't appear in any edge.
    out = delta_y_to_y(preds, pampa_true, train_pids={1, 2}, query_pids={3, 99})
    row_99 = out.loc[out.pid == 99].iloc[0]
    assert np.isnan(row_99["y_pred"])
    assert row_99["n_neighbors"] == 0


def test_delta_y_to_y_averages_multiple_neighbors():
    # Two train neighbors per query; averaging should land on the mean of the
    # per-neighbor estimates.
    pampa_true = {1: 0.10, 2: 0.20}
    preds = pd.DataFrame({
        "id_i":         [3,    3   ],
        "id_j":         [1,    2   ],
        "delta_y_pred": [0.30, 0.25],   # estimates: 0.10+0.30=0.40, 0.20+0.25=0.45
    })
    out = delta_y_to_y(preds, pampa_true, train_pids={1, 2}, query_pids={3})
    assert out.loc[out.pid == 3, "y_pred"].iloc[0] == pytest.approx(0.425)
    assert out.loc[out.pid == 3, "n_neighbors"].iloc[0] == 2


def test_round_trip_y_to_delta_to_y_is_exact():
    # Round-trip: y -> delta -> y should recover y exactly when pampa_true
    # is the same dict that produced the deltas.
    rng = np.random.default_rng(0)
    n_peptides = 20
    y_input = {pid: float(rng.standard_normal()) for pid in range(n_peptides)}

    # Build 50 random canonical edges (id_i > id_j) and compute their deltas.
    edge_pairs: set[tuple[int, int]] = set()
    while len(edge_pairs) < 50:
        a, b = rng.integers(0, n_peptides, size=2)
        if a != b:
            edge_pairs.add((int(max(a, b)), int(min(a, b))))
    edges = pd.DataFrame(list(edge_pairs), columns=["id_i", "id_j"])
    # Inline pure subtraction here -- the round-trip is a synthetic test;
    # it has no notion of train/val/test regime, so y_to_delta_y's regime
    # dispatch doesn't apply. The "R3" branch of the library function does
    # the same thing, but going through it would force passing dummy
    # pampa_true / train_pids args that are irrelevant to this test.
    edges["delta_y_pred"] = np.array(
        [y_input[int(i)] - y_input[int(j)]
         for i, j in zip(edges.id_i, edges.id_j)],
        dtype=np.float64,
    )

    # Reconstruct: train = first 10 ids, query = last 10.
    train_pids = set(range(10))
    query_pids = set(range(10, 20))
    out = delta_y_to_y(edges, y_input, train_pids, query_pids)

    # Every query with at least one neighbor must recover y_input exactly.
    for _, row in out.iterrows():
        pid = int(row.pid)
        if row.n_neighbors == 0:
            continue
        assert row.y_pred == pytest.approx(y_input[pid], abs=1e-12)


# ---------------------------------------------------------------------------
# Ranking metrics (Dir-Acc, Brier, Hit@k)
# ---------------------------------------------------------------------------
def test_directional_accuracy():
    pred = np.array([0.5, -0.3, 0.2, -0.8])
    true = np.array([0.6, -0.4, -0.5, -0.9])  # 3rd is mismatch, all |true| > 0.21
    acc, n = compute_directional_accuracy(pred, true, cutoff=0.21)
    assert n == 4
    assert acc == pytest.approx(0.75)


def test_brier_score():
    prob_pred = np.array([0.9, 0.1, 0.8])
    prob_true = np.array([1.0, 0.0, 1.0])
    # errors: 0.1^2, 0.1^2, 0.2^2 -> (0.01 + 0.01 + 0.04) / 3 = 0.02
    score = compute_brier_score(prob_pred, prob_true)
    assert score == pytest.approx(0.02)


def test_compute_mae_and_brier_empty_returns_nan():
    empty = np.array([])
    assert np.isnan(compute_mae(empty, empty))
    assert np.isnan(compute_rmse(empty, empty))
    assert np.isnan(compute_brier_score(empty, empty))


def test_nan_input_raises_rather_than_blanking_the_metric():
    """A NaN must not reach a reported number, in any of the metrics."""
    pred_nan = np.array([np.nan, 0.5])
    true = np.array([1.0, -0.5])
    for call in (
        lambda: compute_pr_auc(pred_nan, true, cutoff=0.21, reorient=True),
        lambda: compute_mae(pred_nan, true),
        lambda: compute_rmse(pred_nan, true),
        lambda: compute_spearman(pred_nan, true),
        lambda: compute_directional_accuracy(pred_nan, true),
    ):
        with pytest.raises(ValueError, match="NaN"):
            call()


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="shape"):
        compute_mae(np.array([0.1, 0.2]), np.array([0.1]))


def test_delta_y_to_y_reports_the_anchor_spread():
    """``y_pred_std`` is the sample sd of the per-anchor estimates, NaN below two."""
    pampa_true = {1: 0.10, 2: 0.20}
    preds = pd.DataFrame({
        "id_i":         [3,    3,    4  ],
        "id_j":         [1,    2,    1  ],
        "delta_y_pred": [0.30, 0.10, 0.5],
    })
    out = delta_y_to_y(preds, pampa_true, train_pids={1, 2}, query_pids={3, 4}).set_index("pid")
    # pid 3 estimates: 0.10 + 0.30 = 0.40 and 0.20 + 0.10 = 0.30
    assert out.loc[3, "y_pred"] == pytest.approx(0.35)
    assert out.loc[3, "y_pred_std"] == pytest.approx(np.std([0.40, 0.30], ddof=1))
    # pid 4 has a single anchor, so it has no spread
    assert out.loc[4, "n_neighbors"] == 1
    assert np.isnan(out.loc[4, "y_pred_std"])


def test_delta_y_to_y_skips_nan_deltas():
    # query 10 connected to train 0 with NaN delta, and to train 1 with valid delta (0.2)
    # query 10's prediction should equal pampa_true[1] + 0.2, not be contaminated by NaN
    predictions = pd.DataFrame([
        {"id_i": 10, "id_j": 0, "delta_y_pred": np.nan},
        {"id_i": 10, "id_j": 1, "delta_y_pred": 0.2},
    ])
    pampa_true = {0: 0.1, 1: 0.4}
    out = delta_y_to_y(predictions, pampa_true, train_pids={0, 1}, query_pids={10})
    assert len(out) == 1
    assert out.iloc[0]["y_pred"] == pytest.approx(0.6)  # 0.4 + 0.2
    assert out.iloc[0]["n_neighbors"] == 1


# ---------------------------------------------------------------------------
# Censored MAE: a clipped edge is scored against its bound, not a value
# ---------------------------------------------------------------------------
def test_censored_mae_delta_is_plain_mae_on_in_range_edges():
    pred = np.array([0.5, -0.2, 0.1])
    true = np.array([0.3, 0.0, 0.3])
    pampa_i = np.array([0.5, 0.2, 0.4])
    pampa_j = np.array([0.2, 0.2, 0.1])
    assert compute_censored_mae_delta(pred, true, pampa_i, pampa_j) == pytest.approx(compute_mae(pred, true))


def test_censored_mae_delta_scores_a_clipped_edge_against_its_bound():
    """i at the ceiling, j at 0.5: the observed gap 0.5 is a lower bound on the true gap."""
    pampa_i = np.array([1.0, 1.0])
    pampa_j = np.array([0.5, 0.5])
    true = pampa_i - pampa_j
    beyond = np.array([0.8, 0.8])                      # past the bound on the allowed side
    short = np.array([0.2, 0.2])                       # 0.3 short of the bound
    assert compute_censored_mae_delta(beyond, true, pampa_i, pampa_j) == 0.0
    assert compute_censored_mae_delta(short, true, pampa_i, pampa_j) == pytest.approx(0.3)


def test_censored_mae_delta_rejects_a_same_end_edge():
    with pytest.raises(ValueError, match="same end"):
        compute_censored_mae_delta(np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([1.0]))


def test_censored_mae_delta_empty_returns_nan():
    empty = np.array([])
    assert np.isnan(compute_censored_mae_delta(empty, empty, empty, empty))

