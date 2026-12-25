import argparse
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .data import make_transactions
from .graph import transaction_graph_tensors
from .model import GCN


def select_f1_threshold(y_true, probabilities):
    """Choose a threshold on validation data only; never inspect test labels."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if thresholds.size == 0:
        return 0.5
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    return float(thresholds[int(np.argmax(f1))])


def score(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "average_precision": round(float(average_precision_score(y_true, probabilities)), 4),
    }


def run_once(samples=2000, epochs=40, seed=17):
    np.random.seed(seed)
    torch.manual_seed(seed)
    frame = make_transactions(samples, seed)
    adjacency, features, labels = transaction_graph_tensors(frame)

    # 60/20/20 stratified train/validation/test split. Validation alone selects
    # each model's F1 threshold; the test partition is held out until scoring.
    train_val, test = train_test_split(
        np.arange(samples), test_size=0.20, random_state=seed, stratify=labels
    )
    train, validation = train_test_split(
        train_val, test_size=0.25, random_state=seed + 1, stratify=labels[train_val]
    )

    scaler = StandardScaler().fit(features[train])
    features = scaler.transform(features).astype("float32")

    baseline = LogisticRegression(max_iter=500, class_weight="balanced")
    baseline.fit(features[train], labels[train])
    baseline_val = baseline.predict_proba(features[validation])[:, 1]
    baseline_test = baseline.predict_proba(features[test])[:, 1]
    baseline_threshold = select_f1_threshold(labels[validation], baseline_val)

    x_tensor = torch.tensor(features)
    adjacency_tensor = torch.tensor(adjacency)
    y_tensor = torch.tensor(labels, dtype=torch.float32)
    model = GCN(features.shape[1])
    positives = max(int(labels[train].sum()), 1)
    negatives = max(len(train) - positives, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negatives / positives)
    )
    train_mask = torch.zeros(samples, dtype=torch.bool)
    train_mask[train] = True

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(x_tensor, adjacency_tensor)[train_mask], y_tensor[train])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(x_tensor, adjacency_tensor)).numpy()
    gcn_val = probabilities[validation]
    gcn_test = probabilities[test]
    gcn_threshold = select_f1_threshold(labels[validation], gcn_val)

    return {
        "seed": seed,
        "positive_rate": round(float(labels.mean()), 4),
        "baseline": {
            "fixed_0_5": score(labels[test], baseline_test),
            "validation_tuned": score(labels[test], baseline_test, baseline_threshold),
        },
        "gcn": {
            "fixed_0_5": score(labels[test], gcn_test),
            "validation_tuned": score(labels[test], gcn_test, gcn_threshold),
        },
    }


def aggregate(results):
    summary = {}
    for model_name in ("baseline", "gcn"):
        for evaluation in ("fixed_0_5", "validation_tuned"):
            metric_names = ("accuracy", "precision", "recall", "f1", "average_precision")
            summary[f"{model_name}_{evaluation}"] = {
                metric: {
                    "mean": round(float(np.mean([r[model_name][evaluation][metric] for r in results])), 4),
                    "std": round(float(np.std([r[model_name][evaluation][metric] for r in results])), 4),
                }
                for metric in metric_names
            }
    return summary


def run(samples=2000, epochs=40, seed=17, repeats=5):
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    results = [
        run_once(samples=samples, epochs=epochs, seed=seed + offset * 101)
        for offset in range(repeats)
    ]
    return {
        "samples_per_seed": samples,
        "epochs": epochs,
        "seeds": [result["seed"] for result in results],
        "repeats": repeats,
        "protocol": (
            "Stratified 60/20/20 train/validation/test; F1 threshold selected on "
            "validation only; reported test metrics are untouched by threshold selection. "
            "Graph adjacency is transductive and includes unlabeled validation/test topology."
        ),
        "per_seed": results,
        "aggregate": aggregate(results),
        "note": "Synthetic-data metrics only; not production evidence.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.samples, args.epochs, args.seed, args.repeats), indent=2))
