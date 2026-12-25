# PayPal AI/ML Engineering Portfolio

Three reproducible portfolio projects aligned to payments AI: graph-based fraud detection, multi-agent financial GraphRAG, and LLM evaluation/LoRA fine-tuning.

> **Evidence policy:** Synthetic/demo data only. No PayPal or real customer data is used. No model performance claims are prefilled; run the experiments and CI before quoting results on a resume.

| Project | Focus | Technologies |
|---|---|---|
| [01 — Graph Fraud Detection](projects/01-graph-fraud-detection/) | Transaction graph, PyTorch GCN, tabular baseline, API | PyTorch, NetworkX, scikit-learn, FastAPI |
| [02 — Financial GraphRAG Agents](projects/02-financial-graphrag-agents/) | Entity graph, grounded retrieval, agent workflow, optional Neo4j/LangGraph/HF | NetworkX, LangGraph, Neo4j, Transformers |
| [03 — LLM Evaluation & Fine-tuning](projects/03-llm-evaluation-finetuning/) | Quality/safety/cost evaluation and LoRA starter | Transformers, PEFT, PyTorch, MLflow |

## Quick start
Python 3.10+:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
```
See each project README for its commands and optional integrations.

## Responsible-use boundaries
- Synthetic examples are not representative of real fraud or payment operations.
- Fraud scores are research signals, never automatic adverse decisions.
- Financial answers are limited to a fictional corpus and return source IDs.
- Never commit credentials, payment data, customer data, or private documents.
- Human review, access control, privacy, fairness, drift and false-positive analysis are required before any real deployment.

## Reproducibility
Seeded data and deterministic evaluation examples are included. Scripts generate metrics at runtime; there are no fabricated benchmark results. GitHub Actions runs automated tests on pushes and pull requests.

MIT License.