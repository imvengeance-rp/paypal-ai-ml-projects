import argparse
import json

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, make_transactions
from .graph import transaction_graph_tensors
from .model import GCN


FEATURE_SETS = {
    "all": list(FEATURES),
    "behavior_only": ["amount", "txn_hour", "is_new_device"],
    "without_merchant_risk": [name for name in FEATURES if name != "merchant_risk"],
    "without_device_degree": [name for name in FEATURES if name != "shared_device_degree"],
}


def best_f1_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if thresholds.size == 0:
        return 0.5
    denom = precision[:-1] + recall[:-1]
    values = np.divide(2 * precision[:-1] * recall[:-1], denom,
                       out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(values))])


def best_f1_threshold_at_max_fpr(labels, probabilities, max_fpr=0.20):
    """Choose an F1-maximizing threshold on validation data under an FPR cap."""
    candidates = np.unique(np.append(
        probabilities, np.nextafter(float(np.max(probabilities)), np.inf)
    ))
    feasible = []
    for threshold in candidates:
        predicted = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
        fpr = fp / max(fp + tn, 1)
        if fpr <= max_fpr:
            f1 = f1_score(labels, predicted, zero_division=0)
            feasible.append((float(f1), -float(fpr), float(threshold)))
    if not feasible:
        return best_f1_threshold(labels, probabilities)
    return max(feasible)[2]


def probability_summary(probabilities):
    q = np.quantile(probabilities, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
    return {key: round(float(value), 5) for key, value in zip(
        ("min", "p10", "p25", "median", "p75", "p90", "max"), q
    )}


def classification_report(labels, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 5),
        "f1": round(float(f1_score(labels, predicted, zero_division=0)), 5),
        "average_precision": round(float(average_precision_score(labels, probabilities)), 5),
        "brier_score": round(float(brier_score_loss(labels, probabilities)), 5),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 5),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 5),
    }


def split_indices(labels, seed):
    train_val, test = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=seed, stratify=labels
    )
    train, validation = train_test_split(
        train_val, test_size=0.25, random_state=seed + 1,
        stratify=labels[train_val]
    )
    return train, validation, test


def run_once(samples=2000, epochs=40, seed=17):
    np.random.seed(seed)
    torch.manual_seed(seed)
    frame = make_transactions(samples, seed)
    labels = frame.label.to_numpy(dtype=np.int64)
    train, validation, test = split_indices(labels, seed)
    output = {"seed": seed, "positive_rate": round(float(labels.mean()), 5),
              "feature_ablations": {}, "tabular_models": {}}

    for ablation, columns in FEATURE_SETS.items():
        scaler = StandardScaler().fit(frame.loc[train, columns])
        x_train = scaler.transform(frame.loc[train, columns])
        x_val = scaler.transform(frame.loc[validation, columns])
        x_test = scaler.transform(frame.loc[test, columns])
        model = LogisticRegression(max_iter=500, class_weight="balanced")
        model.fit(x_train, labels[train])
        val_prob = model.predict_proba(x_val)[:, 1]
        test_prob = model.predict_proba(x_test)[:, 1]
        threshold = best_f1_threshold(labels[validation], val_prob)
        capped_threshold = best_f1_threshold_at_max_fpr(labels[validation], val_prob, 0.20)
        output["feature_ablations"][ablation] = {
            "features": columns,
            "fixed_0_5": classification_report(labels[test], test_prob, 0.5),
            "validation_tuned": classification_report(labels[test], test_prob, threshold),
            "validation_fpr_capped_0_20": classification_report(labels[test], test_prob, capped_threshold),
        }

    all_features = frame[FEATURES].to_numpy(dtype=np.float32)
    model_specs = {
        "logistic_regression": LogisticRegression(max_iter=500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced",
            random_state=seed, n_jobs=-1
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=seed
        ),
    }
    for name, model in model_specs.items():
        if name == "logistic_regression":
            scaler = StandardScaler().fit(all_features[train])
            x_train = scaler.transform(all_features[train])
            x_val = scaler.transform(all_features[validation])
            x_test = scaler.transform(all_features[test])
        else:
            x_train, x_val, x_test = all_features[train], all_features[validation], all_features[test]
        model.fit(x_train, labels[train])
        val_prob = model.predict_proba(x_val)[:, 1]
        test_prob = model.predict_proba(x_test)[:, 1]
        threshold = best_f1_threshold(labels[validation], val_prob)
        capped_threshold = best_f1_threshold_at_max_fpr(labels[validation], val_prob, 0.20)
        output["tabular_models"][name] = {
            "probability_distribution": probability_summary(test_prob),
            "fixed_0_5": classification_report(labels[test], test_prob, 0.5),
            "validation_tuned": classification_report(labels[test], test_prob, threshold),
            "validation_fpr_capped_0_20": classification_report(labels[test], test_prob, capped_threshold),
        }

    adjacency, graph_features, graph_labels = transaction_graph_tensors(frame)
    x_tensor = torch.tensor(graph_features)
    a_tensor = torch.tensor(adjacency)
    y_tensor = torch.tensor(graph_labels, dtype=torch.float32)
    scaler = StandardScaler().fit(graph_features[train])
    x_tensor = torch.tensor(scaler.transform(graph_features).astype("float32"))
    gcn = GCN(graph_features.shape[1])
    positives = max(int(labels[train].sum()), 1)
    negatives = max(len(train) - positives, 1)
    optimizer = torch.optim.Adam(gcn.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives))
    train_mask = torch.zeros(samples, dtype=torch.bool)
    train_mask[train] = True
    for _ in range(epochs):
        gcn.train()
        optimizer.zero_grad()
        loss = loss_fn(gcn(x_tensor, a_tensor)[train_mask], y_tensor[train])
        loss.backward()
        optimizer.step()
    gcn.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(gcn(x_tensor, a_tensor)).numpy()
    val_prob, test_prob = probabilities[validation], probabilities[test]
    threshold = best_f1_threshold(labels[validation], val_prob)
    capped_threshold = best_f1_threshold_at_max_fpr(labels[validation], val_prob, 0.20)
    output["gcn"] = {
        "probability_distribution": probability_summary(test_prob),
        "fixed_0_5": classification_report(labels[test], test_prob, 0.5),
        "validation_tuned": classification_report(labels[test], test_prob, threshold),
        "validation_fpr_capped_0_20": classification_report(labels[test], test_prob, capped_threshold),
        "note": "Transductive graph includes unlabeled validation/test topology.",
    }
    return output


def run(samples=2000, epochs=40, seed=17, repeats=3):
    results = [run_once(samples, epochs, seed + 101 * i) for i in range(repeats)]
    return {
        "samples_per_seed": samples, "epochs": epochs,
        "seeds": [item["seed"] for item in results], "per_seed": results,
        "methodology": (
            "Stratified 60/20/20 split. Feature ablations and model thresholds are "
            "selected using validation data only, including an FPR<=0.20 constrained policy; "
            "all reported metrics use held-out test data. "
            "All data are synthetic; graph evaluation is transductive."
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
