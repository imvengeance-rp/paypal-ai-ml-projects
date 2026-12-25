import numpy as np

from fraud_demo.temporal import (
    chronological_split,
    make_temporal_transactions,
    run_once,
)


def test_temporal_data_is_reproducible_and_ordered():
    first = make_temporal_transactions(120, seed=9)
    second = make_temporal_transactions(120, seed=9)
    assert first.equals(second)
    assert first.event_order.tolist() == list(range(120))


def test_device_degree_uses_only_prior_events():
    frame = make_temporal_transactions(100, seed=5)
    seen = {}
    for row in frame.itertuples():
        assert row.shared_device_degree == seen.get(row.device_id, 0)
        seen[row.device_id] = seen.get(row.device_id, 0) + 1


def test_chronological_split_has_no_overlap_or_reordering():
    frame = make_temporal_transactions(100, seed=7)
    train, validation, test = chronological_split(frame)
    assert train[-1] < validation[0]
    assert validation[-1] < test[0]
    assert len(set(train) & set(validation)) == 0
    assert len(set(validation) & set(test)) == 0


def test_temporal_smoke_run_reports_future_test_metrics():
    result = run_once(samples=120, epochs=2, seed=13)
    assert result["partition_sizes"] == {"train": 84, "validation": 18, "test": 18}
    assert 0 <= result["logistic_regression"]["f1"] <= 1
    assert 0 <= result["inductive_gcn"]["average_precision"] <= 1
