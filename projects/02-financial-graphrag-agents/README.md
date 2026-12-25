# Multi-Agent Financial Intelligence with GraphRAG

Offline-first prototype over fictional payments-policy snippets. Uses TF-IDF retrieval, a NetworkX entity graph, source-aware grounded responses and a staged agent pipeline.

```bash
pip install -e .
python -m graphrag_demo.cli "What is the refund window for card purchases?"
uvicorn graphrag_demo.api:app --reload
```
Optional integrations: `pip install -e ".[agents]"` for LangGraph, `.[neo4j]` for Neo4j persistence, and `.[transformers]` for Hugging Face model tooling. Default workflow needs no API key or model download.

A production-grade system still needs robust entity extraction, hybrid/vector retrieval, GraphRAG traversal, prompt-injection defenses, source entailment checks, tenant isolation, PII controls and human escalation. The supplied corpus is fictional; this is not financial or legal advice.