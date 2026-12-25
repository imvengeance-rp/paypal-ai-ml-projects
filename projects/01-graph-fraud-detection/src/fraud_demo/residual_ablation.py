import argparse
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

from .data import make_transactions
from .graph import transaction_graph_tensors
from .model import GCN


class GCNWithoutResidual(nn.Module):
    """Same graph encoder without the transaction-feature skip path."""

    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj):
        local = torch.relu(self.fc1(x))
        neighborhood = torch.relu(adj @ local)
        hidden = local + neighborhood
        return self.fc2(adj @ hidden).squeeze(-1)


def select_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if thresholds.size == 0:
        return 0.5
    denom = precision[:-1] + recall[:-1]
    values = np.divide(2 * precision[:-1] * recall[:-1], denom,
                       out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(values))])


def metrics(labels, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 5),
        "f1": round(float(f1_score(labels, predicted, zero_division=0)), 5),
        "average_precision": round(float(average_precision_score(labels, probabilities)), 5),
    }


def run_once(samples=2000, epochs=40, seed=17):
    np.random.seed(seed)
    torch.manual_seed(seed)
    frame = make_transactions(samples, seed)
    labels = frame.label.to_numpy(dtype=np.int64)
    train_val, test = train_test_split(
        np.arange(samples), test_size=0.20, random_state=seed, stratify=labels
    )
    train, validation = train_test_split(
        train_val, test_size=0.25, random_state=seed + 1,
        stratify=labels[train_val]
    )

    adjacency, raw_features, graph_labels = transaction_graph_tensors(frame)
    scaler = StandardScaler().fit(raw_features[train])
    features = scaler.transform(raw_features).astype("float32")

    baseline = LogisticRegression(max_iter=500, class_weight="balanced")
    baseline.fit(features[train], labels[train])
    baseline_val = baseline.predict_proba(features[validation])[:, 1]
    baseline_test = baseline.predict_proba(features[test])[:, 1]
    baseline_threshold = select_threshold(labels[validation], baseline_val)

    x = torch.tensor(features)
    adj = torch.tensor(adjacency)
    y = torch.tensor(graph_labels, dtype=torch.float32)
    train_mask = torch.zeros(samples, dtype=torch.bool)
    train_mask[train] = True
    positives = max(int(labels[train].sum()), 1)
    negatives = max(len(train) - positives, 1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives))

    graph_results = {}
    for name, model in (
        ("residual_gcn", GCN(features.shape[1])),
        ("no_skip_gcn", GCNWithoutResidual(features.shape[1])),
    ):
        torch.manual_seed(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
        for _ in range(epochs):
            model.train()
            optimizer.zero_grad()
            logits = model(x, adj)
            loss = loss_fn(logits[train_mask], y[train])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(model(x, adj)).numpy()
        val_prob, test_prob = probabilities[validation], probabilities[test]
        threshold = select_threshold(labels[validation], val_prob)
        graph_results[name] = metrics(labels[test], test_prob, threshold)

    return {
        "seed": seed,
        "logistic_regression": metrics(labels[test], baseline_test, baseline_threshold),
        **graph_results,
    }


def summarize(rows):
    output = {}
    for name in ("logistic_regression", "residual_gcn", "no_skip_gcn"):
        output[name] = {}
        for metric in ("f1", "average_precision"):
            values = [row[name][metric] for row in rows]
            output[name][metric] = {
                "mean": round(float(np.mean(values)), 5),
                "std": round(float(np.std(values)), 5),
            }
    return output


def run(samples=2000, epochs=40, seed=17, repeats=3):
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    rows = [run_once(samples, epochs, seed + 101 * i) for i in range(repeats)]
    return {
        "samples_per_seed": samples,
        "epochs": epochs,
        "seeds": [row["seed"] for row in rows],
        "per_seed": rows,
        "aggregate": summarize(rows),
        "protocol": (
            "Matched stratified 60/20/20 split; validation-only F1 threshold selection; "
            "held-out test metrics. All models use the same synthetic events and graph. "
            "Graph topology includes unlabeled validation/test nodes (transductive)."
        ),
        "note": "Synthetic-data architecture ablation; not production fraud evidence.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(args.samples, args.epochs, args.seed, args.repeats), indent=2))
