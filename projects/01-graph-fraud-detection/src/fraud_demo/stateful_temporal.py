"""Online temporal entity-graph features with strictly prior-event state.

The graph stores transaction membership and observable feature aggregates for
customer, merchant, and device entities. Each event is scored from state before
that event is inserted. Labels are never read by the state builder.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import FEATURES
from .temporal import chronological_split, choose_threshold, make_temporal_transactions, metrics


STATE_FEATURES = [
    "log_prior_customer_transactions",
    "log_prior_merchant_transactions",
    "log_prior_device_transactions",
    "customer_mean_amount",
    "merchant_mean_amount",
    "merchant_mean_risk",
    "device_mean_amount",
    "device_new_device_rate",
]
ENTITY_COLUMNS = ("customer_id", "merchant_id", "device_id")


class StatefulEntityGraph:
    """Incremental entity-to-transaction graph with observable-only aggregates."""

    def __init__(self):
        self.members = defaultdict(list)
        self.sums = defaultdict(lambda: defaultdict(float))
        self.counts = defaultdict(int)

    @staticmethod
    def _key(entity_type, entity_id):
        return f"{entity_type}:{entity_id}"

    def features_before(self, event):
        """Return graph features using only transactions already in graph state."""
        customer = self._key("customer", event["customer_id"])
        merchant = self._key("merchant", event["merchant_id"])
        device = self._key("device", event["device_id"])

        def count(key):
            return self.counts[key]

        def mean(key, field):
            n = count(key)
            return self.sums[key][field] / n if n else 0.0

        return {
            "log_prior_customer_transactions": float(np.log1p(count(customer))),
            "log_prior_merchant_transactions": float(np.log1p(count(merchant))),
            "log_prior_device_transactions": float(np.log1p(count(device))),
            "customer_mean_amount": mean(customer, "amount"),
            "merchant_mean_amount": mean(merchant, "amount"),
            "merchant_mean_risk": mean(merchant, "merchant_risk"),
            "device_mean_amount": mean(device, "amount"),
            "device_new_device_rate": mean(device, "is_new_device"),
        }

    def observe(self, event):
        """Insert an event after scoring; never reads its label."""
        transaction_id = str(event["transaction_id"])
        for entity_type, column in zip(ENTITY_COLUMNS, ENTITY_COLUMNS):
            key = self._key(entity_type.removesuffix("_id"), event[column])
            self.members[key].append(transaction_id)
            self.counts[key] += 1
            self.sums[key]["amount"] += float(event["amount"])
            if entity_type == "merchant_id":
                self.sums[key]["merchant_risk"] += float(event["merchant_risk"])
            if entity_type == "device_id":
                self.sums[key]["is_new_device"] += float(event["is_new_device"])


def build_stateful_features(frame):
    """Replay events in order and materialize pre-event graph features."""
    if "event_order" not in frame or not frame["event_order"].is_monotonic_increasing:
        raise ValueError("frame must be sorted by nondecreasing event_order")
    graph = StatefulEntityGraph()
    rows = []
    for event in frame.to_dict("records"):
        rows.append(graph.features_before(event))
        graph.observe(event)
    return rows, graph


def run_once(samples=2000, seed=17):
    frame = make_temporal_transactions(samples, seed)
    train, validation, test = chronological_split(frame)
    labels = frame.label.to_numpy(dtype=np.int64)
    base_x = frame[FEATURES].to_numpy(dtype=np.float32)

    state_rows, graph_state = build_stateful_features(frame)
    state_x = np.asarray(
        [[row[name] for name in STATE_FEATURES] for row in state_rows],
        dtype=np.float32,
    )
    combined_x = np.concatenate([base_x, state_x], axis=1)

    base_scaler = StandardScaler().fit(base_x[train])
    base_train = base_scaler.transform(base_x[train])
    base_validation = base_scaler.transform(base_x[validation])
    base_test = base_scaler.transform(base_x[test])

    graph_scaler = StandardScaler().fit(combined_x[train])
    graph_train = graph_scaler.transform(combined_x[train])
    graph_validation = graph_scaler.transform(combined_x[validation])
    graph_test = graph_scaler.transform(combined_x[test])

    baseline = LogisticRegression(max_iter=500, class_weight="balanced")
    baseline.fit(base_train, labels[train])
    baseline_threshold = choose_threshold(
        labels[validation], baseline.predict_proba(base_validation)[:, 1]
    )
    baseline_test = baseline.predict_proba(base_test)[:, 1]

    graph_model = LogisticRegression(max_iter=500, class_weight="balanced")
    graph_model.fit(graph_train, labels[train])
    graph_threshold = choose_threshold(
        labels[validation], graph_model.predict_proba(graph_validation)[:, 1]
    )
    graph_test = graph_model.predict_proba(graph_test)[:, 1]

    return {
        "seed": seed,
        "partition_sizes": {
            "train": len(train), "validation": len(validation), "test": len(test)
        },
        "positive_rates": {
            "train": round(float(labels[train].mean()), 5),
            "validation": round(float(labels[validation].mean()), 5),
            "test": round(float(labels[test].mean()), 5),
        },
        "baseline_logistic_regression": metrics(
            labels[test], baseline_test, baseline_threshold
        ),
        "stateful_graph_logistic_regression": metrics(
            labels[test], graph_test, graph_threshold
        ),
        "graph_state": {
            "entity_nodes": len(graph_state.members),
            "transaction_memberships": sum(len(ids) for ids in graph_state.members.values()),
            "uses_labels": False,
            "features": STATE_FEATURES,
        },
    }


def run(samples=2000, seed=17, repeats=3):
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    results = [run_once(samples, seed + 101 * i) for i in range(repeats)]
    summary = {}
    for model_name in ("baseline_logistic_regression", "stateful_graph_logistic_regression"):
        summary[model_name] = {}
        for metric_name in (
            "accuracy", "precision", "recall", "f1", "average_precision",
            "false_positive_rate", "false_negative_rate",
        ):
            values = [item[model_name][metric_name] for item in results]
            summary[model_name][metric_name] = {
                "mean": round(float(np.mean(values)), 5),
                "std": round(float(np.std(values)), 5),
            }
    return {
        "protocol": (
            "Chronological 70/15/15 evaluation. Entity-to-transaction membership and "
            "observable feature aggregates persist across the full event stream. Each "
            "event's graph features are computed before insertion; model parameters are "
            "fit on train only and thresholds are selected on validation only. No labels "
            "are read by graph-state construction or updates."
        ),
        "samples_per_seed": samples,
        "seeds": [item["seed"] for item in results],
        "per_seed": results,
        "aggregate": summary,
        "limitations": (
            "Synthetic data only. This is a stateful, label-free entity-feature experiment "
            "with logistic regression, not a streaming GCN or production fraud system. "
            "Entity aggregates are computed from observable transaction attributes; "
            "no delayed fraud-label feedback is modeled."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(args.samples, args.seed, args.repeats), indent=2))
