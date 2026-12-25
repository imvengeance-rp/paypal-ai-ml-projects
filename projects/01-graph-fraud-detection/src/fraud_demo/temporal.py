import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, precision_score,
    recall_score, confusion_matrix,
)
from sklearn.preprocessing import StandardScaler

from .data import FEATURES
from .graph import transaction_graph_tensors
from .model import GCN


def make_temporal_transactions(n=2000, seed=17):
    """Generate chronologically ordered synthetic events with causal device counts."""
    if n < 60:
        raise ValueError("n must be at least 60")
    rng = np.random.default_rng(seed)
    customer_count = max(20, n // 8)
    merchant_count = max(8, n // 30)
    device_count = max(15, n // 10)
    merchant_risk_by_id = rng.beta(2, 5, merchant_count)
    device_risk_by_id = rng.beta(1.5, 8, device_count)
    customer = rng.integers(0, customer_count, n)
    merchant = rng.integers(0, merchant_count, n)
    device = rng.integers(0, device_count, n)
    prior_device_count = np.zeros(device_count, dtype=np.int64)
    rows = []
    for i in range(n):
        degree_before_event = int(prior_device_count[device[i]])
        amount = float(rng.lognormal(3.5, 1.0))
        hour = int(rng.integers(0, 24))
        new_device = int(rng.binomial(1, 0.16))
        merchant_risk = float(np.clip(
            merchant_risk_by_id[merchant[i]] + rng.normal(0, 0.06), 0, 1
        ))
        device_risk = float(device_risk_by_id[device[i]])
        z = (
            -4 + 0.0015 * amount + 0.9 * new_device + 1.1 * (hour <= 4)
            + 1.4 * merchant_risk + 0.12 * degree_before_event
            + 2.2 * device_risk
        )
        probability = 1 / (1 + np.exp(-z))
        label = int(rng.binomial(1, probability))
        rows.append({
            "transaction_id": f"temporal_txn_{i}",
            "customer_id": f"c{customer[i]}",
            "merchant_id": f"m{merchant[i]}",
            "device_id": f"d{device[i]}",
            "event_order": i,
            "amount": amount,
            "txn_hour": hour,
            "is_new_device": new_device,
            "merchant_risk": merchant_risk,
            "shared_device_degree": degree_before_event,
            "label": label,
        })
        prior_device_count[device[i]] += 1
    return pd.DataFrame(rows)


def chronological_split(frame, train_fraction=0.70, validation_fraction=0.15):
    n = len(frame)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))
    if train_end < 1 or validation_end <= train_end or validation_end >= n:
        raise ValueError("split fractions must leave non-empty train, validation, and test sets")
    return (
        np.arange(0, train_end),
        np.arange(train_end, validation_end),
        np.arange(validation_end, n),
    )


def choose_threshold(labels, probabilities):
    candidates = np.unique(np.append(probabilities, np.nextafter(probabilities.max(), np.inf)))
    best = (float("-inf"), 0.5)
    for threshold in candidates:
        pred = (probabilities >= threshold).astype(int)
        value = f1_score(labels, pred, zero_division=0)
        if value > best[0]:
            best = (float(value), float(threshold))
    return best[1]


def metrics(labels, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 5),
        "accuracy": round(float(accuracy_score(labels, pred)), 5),
        "precision": round(float(precision_score(labels, pred, zero_division=0)), 5),
        "recall": round(float(recall_score(labels, pred, zero_division=0)), 5),
        "f1": round(float(f1_score(labels, pred, zero_division=0)), 5),
        "average_precision": round(float(average_precision_score(labels, probabilities)), 5),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 5),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 5),
    }


def run_once(samples=2000, epochs=40, seed=17):
    np.random.seed(seed)
    torch.manual_seed(seed)
    frame = make_temporal_transactions(samples, seed)
    train, validation, test = chronological_split(frame)
    labels = frame.label.to_numpy(dtype=np.int64)
    x = frame[FEATURES].to_numpy(dtype=np.float32)

    scaler = StandardScaler().fit(x[train])
    x_scaled = scaler.transform(x).astype(np.float32)
    baseline = LogisticRegression(max_iter=500, class_weight="balanced")
    baseline.fit(x_scaled[train], labels[train])
    val_prob = baseline.predict_proba(x_scaled[validation])[:, 1]
    test_prob = baseline.predict_proba(x_scaled[test])[:, 1]
    baseline_threshold = choose_threshold(labels[validation], val_prob)

    # Inductive protocol: fit message passing only on the training-period graph.
    # Validation and test graphs are constructed independently, with no edges
    # crossing temporal partitions and no future events available to earlier sets.
    adjacency_train, _, _ = transaction_graph_tensors(frame.iloc[train])
    adjacency_val, _, _ = transaction_graph_tensors(frame.iloc[validation])
    adjacency_test, _, _ = transaction_graph_tensors(frame.iloc[test])
    x_train = torch.tensor(x_scaled[train])
    x_val = torch.tensor(x_scaled[validation])
    x_test = torch.tensor(x_scaled[test])
    a_train = torch.tensor(adjacency_train)
    a_val = torch.tensor(adjacency_val)
    a_test = torch.tensor(adjacency_test)
    y_train = torch.tensor(labels[train], dtype=torch.float32)

    model = GCN(x.shape[1])
    positives = max(int(labels[train].sum()), 1)
    negatives = max(len(train) - positives, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives))
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(x_train, a_train), y_train)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        val_gcn = torch.sigmoid(model(x_val, a_val)).numpy()
        test_gcn = torch.sigmoid(model(x_test, a_test)).numpy()
    gcn_threshold = choose_threshold(labels[validation], val_gcn)

    return {
        "seed": seed,
        "partition_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "positive_rates": {
            "train": round(float(labels[train].mean()), 5),
            "validation": round(float(labels[validation].mean()), 5),
            "test": round(float(labels[test].mean()), 5),
        },
        "logistic_regression": metrics(labels[test], test_prob, baseline_threshold),
        "inductive_gcn": metrics(labels[test], test_gcn, gcn_threshold),
    }


def run(samples=2000, epochs=40, seed=17, repeats=3):
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    results = [run_once(samples, epochs, seed + 101 * i) for i in range(repeats)]
    summary = {}
    for model_name in ("logistic_regression", "inductive_gcn"):
        summary[model_name] = {}
        for metric in ("accuracy", "precision", "recall", "f1", "average_precision",
                       "false_positive_rate", "false_negative_rate"):
            values = [item[model_name][metric] for item in results]
            summary[model_name][metric] = {
                "mean": round(float(np.mean(values)), 5),
                "std": round(float(np.std(values)), 5),
            }
    return {
        "protocol": (
            "Chronological 70/15/15 split. Synthetic event features use only prior "
            "device history. Train, validation, and test transaction graphs are "
            "partition-isolated; GCN message passing has no cross-period edges. "
            "Thresholds are selected on validation only; metrics are on future test events."
        ),
        "samples_per_seed": samples,
        "epochs": epochs,
        "seeds": [item["seed"] for item in results],
        "per_seed": results,
        "aggregate": summary,
        "limitations": (
            "Synthetic data only. Partition-isolated inference does not carry learned "
            "entity embeddings or historical graph state from training into future periods; "
            "this tests unseen-period transfer, not a production streaming graph."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(args.samples, args.epochs, args.seed, args.repeats), indent=2))
