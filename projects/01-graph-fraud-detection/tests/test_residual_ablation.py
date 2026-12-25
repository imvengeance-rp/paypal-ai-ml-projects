import numpy as np
import torch

from fraud_demo.residual_ablation import GCNWithoutResidual, run_once


def test_no_skip_gcn_returns_one_logit_per_transaction():
    model = GCNWithoutResidual(input_dim=5, hidden_dim=8)
    features = torch.randn(12, 5)
    adjacency = torch.eye(12)
    output = model(features, adjacency)
    assert output.shape == (12,)
    assert torch.isfinite(output).all()


def test_residual_ablation_runs_with_validation_selected_thresholds():
    result = run_once(samples=240, epochs=2, seed=17)
    assert result["seed"] == 17
    for model_name in ("logistic_regression", "residual_gcn", "no_skip_gcn"):
        assert 0.0 <= result[model_name]["f1"] <= 1.0
        assert 0.0 <= result[model_name]["average_precision"] <= 1.0
        assert np.isfinite(result[model_name]["threshold"])
