# Multi-Agent Financial Intelligence with GraphRAG

Offline-first prototype over fictional payments-policy snippets. Uses TF-IDF retrieval, a NetworkX entity graph, source-aware grounded responses and a staged agent pipeline.

```bash
pip install -e .
python -m graphrag_demo.cli "What is the refund window for card purchases?"
uvicorn graphrag_demo.api:app --reload
```
Optional integrations: `pip install -e ".[agents]"` for LangGraph, `.[neo4j]` for Neo4j persistence, and `.[transformers]` for Hugging Face model tooling. Default workflow needs no API key or model download.

## Retrieval and abstention evaluation

Run the fixed, labeled evaluation set:

```bash
python -m graphrag_demo.evaluation --k 3 --abstain-threshold 0.06
```

The benchmark evaluates five answerable queries mapped to the five fictional policy snippets and one unsupported query. It reports Recall@3, Precision@3, mean reciprocal rank (MRR), and abstention accuracy. The benchmark workflow stores the full per-case report as `financial-graphrag-evaluation.json` in the `paypal-ai-ml-benchmark-results` artifact.

[Project Benchmarks #38](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51709170013) completed successfully, including the new retrieval evaluation. Its artifact reported:

| Metric | Result |
|---|---:|
| Answerable source Recall@3 | 1.0000 |
| Precision@3 | 0.3333 |
| MRR (all six cases, including unsupported) | 0.8333 |
| Abstention accuracy | 1.0000 |

All five answerable cases retrieved their expected source at rank 1. The unsupported Mars-weather query returned no documents and was correctly marked for abstention. Precision@3 is lower because the denominator is fixed at three even when fewer than three documents are returned.

This is a small hand-authored evaluation over a fictional corpus, not evidence of general financial accuracy. The default retriever is TF-IDF with entity-linked graph expansion, not a production embedding/vector index. The answer generator now applies a minimum retrieval-score gate and an allowlist of known corpus source IDs before returning evidence. Low-scoring or unknown-source hits trigger abstention. Retrieval scores are ranking signals, not calibrated probabilities, and the answer generator still concatenates retrieved document text; this is not source entailment or factual verification.

## Limitations and production requirements

A production-grade system still needs robust entity extraction, hybrid/vector retrieval, richer graph traversal, prompt-injection defenses, source entailment checks, tenant isolation, PII controls, calibrated abstention, broader human-reviewed evaluation data and human escalation. Tests cover weak-score abstention and rejection of unknown source IDs. Optional LangGraph, Neo4j and Hugging Face integrations are starter paths and are not claimed as deployed or benchmarked here. The supplied corpus is fictional; this is not financial or legal advice.
