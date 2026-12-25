import numpy as np
import pandas as pd

from fraud_demo.stateful_temporal import (
    STATE_FEATURES,
    build_stateful_features,
    run_once,
)
from fraud_demo.temporal import make_temporal_transactions


def test_stateful_graph_features_use_only_prior_transactions():
    frame = make_temporal_transactions(160, seed=31)
    rows, graph = build_stateful_features(frame)
    assert all(rows[0][name] == 0.0 for name in STATE_FEATURES[:3])
    assert rows[0]["customer_mean_amount"] == 0.0
    assert len(graph.members) > 0
    assert sum(len(ids) for ids in graph.members.values()) == 3 * len(frame)


def test_future_rows_and_labels_do_not_change_prior_features():
    frame = make_temporal_transactions(180, seed=32)
    full_rows, _ = build_stateful_features(frame)
    prefix_rows, _ = build_stateful_features(frame.iloc[:90].copy())
    assert full_rows[:90] == prefix_rows

    changed_labels = frame.copy()
    changed_labels["label"] = 1 - changed_labels["label"]
    changed_rows, _ = build_stateful_features(changed_labels)
    assert full_rows == changed_rows


def test_stateful_graph_requires_chronological_input():
    frame = make_temporal_transactions(100, seed=33).iloc[::-1].reset_index(drop=True)
    try:
        build_stateful_features(frame)
    except ValueError as exc:
        assert "event_order" in str(exc)
    else:
        raise AssertionError("out-of-order events must be rejected")


def test_stateful_temporal_smoke_run_compares_models():
    result = run_once(samples=180, seed=34)
    assert result["partition_sizes"] == {"train": 125, "validation": 28, "test": 27}
    assert 0 <= result["baseline_logistic_regression"]["f1"] <= 1
    assert 0 <= result["stateful_graph_logistic_regression"]["average_precision"] <= 1
    assert result["graph_state"]["uses_labels"] is False
