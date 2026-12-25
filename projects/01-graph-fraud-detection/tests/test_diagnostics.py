import numpy as np

from fraud_demo.diagnostics import (
    best_f1_threshold,
    best_f1_threshold_at_max_fpr,
    classification_report,
    probability_summary,
    split_indices,
)


def test_best_f1_threshold_finds_separating_cutoff():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.3, 0.7, 0.9])
    threshold = best_f1_threshold(labels, probabilities)
    assert classification_report(labels, probabilities, threshold)["f1"] == 1.0


def test_probability_summary_reports_ordered_quantiles():
    summary = probability_summary(np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert summary["min"] == 0.0
    assert summary["median"] == 0.5
    assert summary["max"] == 1.0


def test_classification_report_exposes_confusion_counts():
    report = classification_report(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.8, 0.2, 0.9]), 0.5
    )
    assert (report["tn"], report["fp"], report["fn"], report["tp"]) == (1, 1, 1, 1)
    assert report["false_positive_rate"] == 0.5
    assert report["false_negative_rate"] == 0.5


def test_split_indices_are_disjoint_and_cover_dataset():
    labels = np.array([0, 1] * 50)
    train, validation, test = split_indices(labels, 12)
    assert not (set(train) & set(validation))
    assert not (set(train) & set(test))
    assert not (set(validation) & set(test))
    assert len(train) + len(validation) + len(test) == len(labels)



def test_fpr_constrained_threshold_respects_validation_cap():
    labels = np.array([0, 0, 0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.3, 0.9, 0.6, 0.8])
    threshold = best_f1_threshold_at_max_fpr(labels, probabilities, max_fpr=0.25)
    report = classification_report(labels, probabilities, threshold)
    assert report["false_positive_rate"] <= 0.25


def test_classification_report_includes_brier_score():
    report = classification_report(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.8, 0.2, 0.9]), 0.5
    )
    assert 0.0 <= report["brier_score"] <= 1.0
