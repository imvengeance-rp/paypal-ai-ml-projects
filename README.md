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

## Latest verified CI and benchmark snapshot

Verified from GitHub Actions on commit `e12e130b1fc8ca4e653d6a0cf5cfa1e114a5a42c` (25 Dec 2026):
- Python CI: 14 tests passed on each of Python 3.10, 3.11 and 3.12 (42 successful test executions).
- Project Benchmarks: all three project benchmark steps completed and the JSON reports were uploaded as the `paypal-ai-ml-benchmark-results` artifact.
- [Python CI run #46](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51695313609) · [Project Benchmarks run #8](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51695313561)

### Benchmark snapshot (seeded synthetic/demo inputs)

| Experiment | Result |
|---|---|
| Fraud data | 2,000 synthetic transactions; positive rate 19.6% |
| Logistic-regression baseline | Accuracy 0.618; precision 0.2915; recall 0.6633; F1 0.4050; average precision 0.3651 |
| Residual GCN | Accuracy 0.622; precision 0.2802; recall 0.5918; F1 0.3803; average precision 0.3635 |
| Financial GraphRAG | Refund-window query retrieved fictional source `POL-001` (retrieval score 0.3849); answer did not abstain |
| LLM evaluation | 4 deterministic demo cases; keyword coverage 1.0; abstention accuracy 1.0; unsafe-flag rate 0.0 |

The residual GCN has marginally higher accuracy, but the logistic-regression baseline is stronger on precision, recall, F1 and average precision. Do not claim that the GCN outperforms the baseline overall. GraphRAG results use a fictional corpus, and the LLM report uses deterministic demo responses—not a pretrained model or LoRA-fine-tuned model. All fraud metrics are synthetic and are not production evidence.

## Responsible-use boundaries
- Synthetic examples are not representative of real fraud or payment operations.
- Fraud scores are research signals, never automatic adverse decisions.
- Financial answers are limited to a fictional corpus and return source IDs.
- Never commit credentials, payment data, customer data, or private documents.
- Human review, access control, privacy, fairness, drift and false-positive analysis are required before any real deployment.

## Reproducibility
Seeded data and deterministic evaluation examples are included. Scripts generate metrics at runtime; there are no fabricated benchmark results. GitHub Actions runs automated tests on pushes and pull requests.

MIT License.