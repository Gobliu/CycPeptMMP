"""Unit tests for src/evaluation/change_types.py."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.change_types import (
    classify_edge_change_type,
    evaluate_change_type_subgroups,
)


def test_classify_edge_change_type():
    assert classify_edge_change_type([{"axes": ["stereo"]}]) == "stereo"
    assert classify_edge_change_type([{"axes": ["chirality"]}]) == "stereo"
    assert classify_edge_change_type([{"axes": ["methyl"]}]) == "methyl"
    assert classify_edge_change_type([{"axes": ["n_methyl"]}]) == "methyl"
    assert classify_edge_change_type([{"axes": ["residue"]}]) == "sidechain"
    assert classify_edge_change_type([{"axes": ["sidechain"]}]) == "sidechain"
    assert classify_edge_change_type([{"axes": ["stereo", "methyl"]}]) == "multi"
    assert classify_edge_change_type([]) == "multi"


def test_evaluate_change_type_subgroups():
    df = pd.DataFrame({
        "regime": ["R3_test"] * 6,
        "dis": [1, 1, 1, 1, 2, 2],
        "type": ["stereo", "stereo", "methyl", "methyl", "multi", "multi"],
        "delta_y_pred": [0.5, 0.4, -0.6, 0.2, 0.8, -0.4],
        "delta_y_true": [0.6, 0.3, -0.7, -0.5, 0.9, -0.5],
    })

    res = evaluate_change_type_subgroups(df, pred_col="delta_y_pred", true_col="delta_y_true", tau=0.21)
    assert not res.empty
    subsets = set(res["subset"])
    assert "all" in subsets
    assert "dist=1" in subsets
    assert "dist=2" in subsets
    assert "dist=1,stereo" in subsets
    assert "dist=1,methyl" in subsets

    # Check that stereo subset has n=2 and perfect dir_acc
    stereo_row = res[res["subset"] == "dist=1,stereo"].iloc[0]
    assert stereo_row["n"] == 2
    assert stereo_row["dir_acc"] == pytest.approx(1.0)
