"""Small, deterministic retrieval evaluation for the fictional demo corpus."""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import Retriever

CASES = [
    {"id": "refund", "query": "How long does a card purchase refund take?", "relevant": ["POL-001"]},
    {"id": "dispute", "query": "What details should I submit for a payment dispute?", "relevant": ["POL-002"]},
    {"id": "security", "query": "How do I protect my account with MFA and one-time passcodes?", "relevant": ["POL-003"]},
    {"id": "merchant-risk", "query": "Which signals are considered in a merchant chargeback risk review?", "relevant": ["POL-004"]},
    {"id": "cross-border", "query": "What affects international transfer currency conversion and fees?", "relevant": ["POL-005"]},
    {"id": "unsupported", "query": "What is the weather forecast on Mars tomorrow?", "relevant": []},
]

def evaluate(k: int = 3, abstain_threshold: float = 0.06) -> dict:
    if k < 1:
        raise ValueError("k must be at least 1")
    retriever = Retriever()
    rows = []
    reciprocal_ranks, recalls, precisions, abstention_correct = [], [], [], []
    for case in CASES:
        hits = retriever.search(case["query"], k=k)
        ranked_ids = [hit["document"]["id"] for hit in hits]
        relevant = set(case["relevant"])
        matching = [i for i, doc_id in enumerate(ranked_ids, start=1) if doc_id in relevant]
        rr = 1.0 / matching[0] if matching else 0.0
        recall = len(set(ranked_ids) & relevant) / len(relevant) if relevant else None
        precision = len(set(ranked_ids) & relevant) / k if relevant else None
        predicted_abstain = not hits or max(hit["score"] for hit in hits) < abstain_threshold
        abstain_correct = predicted_abstain == (not relevant)
        reciprocal_ranks.append(rr)
        if recall is not None:
            recalls.append(recall)
            precisions.append(precision)
        abstention_correct.append(float(abstain_correct))
        rows.append({
            "id": case["id"], "query": case["query"], "expected_sources": sorted(relevant),
            "retrieved_sources": ranked_ids, "scores": [round(hit["score"], 4) for hit in hits],
            "reciprocal_rank": round(rr, 4), "recall_at_k": None if recall is None else round(recall, 4),
            "precision_at_k": None if precision is None else round(precision, 4),
            "predicted_abstain": predicted_abstain, "abstention_correct": abstain_correct,
        })
    answerable = [row for row in rows if row["expected_sources"]]
    return {
        "protocol": "fixed labeled queries over fictional corpus; TF-IDF plus entity-linked graph expansion; no model training",
        "k": k, "abstain_threshold": abstain_threshold, "case_count": len(rows),
        "answerable_case_count": len(answerable),
        "mean_reciprocal_rank": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
        "mean_recall_at_k": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "mean_precision_at_k": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        "abstention_accuracy": round(sum(abstention_correct) / len(abstention_correct), 4),
        "cases": rows,
        "limitations": ["tiny hand-authored evaluation set", "fictional policy corpus", "lexical retrieval rather than a production embedding index", "metrics do not establish financial answer correctness"],
    }

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--abstain-threshold", type=float, default=0.06)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(k=args.k, abstain_threshold=args.abstain_threshold)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)

if __name__ == "__main__":
    main()
