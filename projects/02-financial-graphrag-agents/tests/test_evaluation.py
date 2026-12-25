from graphrag_demo.evaluation import evaluate


def test_retrieval_evaluation_finds_labeled_sources():
    report = evaluate()
    answerable = [case for case in report["cases"] if case["expected_sources"]]
    assert len(answerable) == 5
    assert all(set(case["expected_sources"]) & set(case["retrieved_sources"]) for case in answerable)


def test_retrieval_evaluation_abstains_on_unsupported_query():
    report = evaluate()
    unsupported = next(case for case in report["cases"] if case["id"] == "unsupported")
    assert unsupported["predicted_abstain"] is True
    assert unsupported["abstention_correct"] is True


def test_evaluation_metrics_are_bounded():
    report = evaluate()
    for key in ("mean_reciprocal_rank", "mean_recall_at_k", "mean_precision_at_k", "abstention_accuracy"):
        assert 0.0 <= report[key] <= 1.0
