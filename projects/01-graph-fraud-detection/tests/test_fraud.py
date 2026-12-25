import numpy as np
import torch

from fraud_demo.data import make_transactions
from fraud_demo.graph import build_graph, transaction_graph_tensors
from fraud_demo.model import GCN
from fraud_demo.train import score, select_f1_threshold


def test_seeded_data_reproducible():
    assert make_transactions(80, 3).equals(make_transactions(80, 3))


def test_graph_has_entity_nodes():
    frame = make_transactions(80, 3)
    graph = build_graph(frame)
    assert graph.number_of_nodes() > len(frame)
    assert graph.nodes["txn_0"]["kind"] == "transaction"


def test_graph_tensor_shapes():
    adjacency, features, labels = transaction_graph_tensors(make_transactions(60, 2))
    assert adjacency.shape == (60, 60)
    assert features.shape == (60, 5)
    assert labels.shape == (60,)


def test_gcn_output_shape():
    assert GCN(5)(torch.randn(8, 5), torch.eye(8)).shape == (8,)


def test_validation_threshold_selects_perfect_separator():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])
    threshold = select_f1_threshold(labels, probabilities)
    metrics = score(labels, probabilities, threshold)
    assert metrics["f1"] == 1.0
    assert 0.4 < threshold <= 0.6


def test_threshold_selection_handles_single_class_validation():
    labels = np.array([0, 0, 0])
    probabilities = np.array([0.1, 0.2, 0.3])
    threshold = select_f1_threshold(labels, probabilities)
    assert 0.0 <= threshold <= 1.0
