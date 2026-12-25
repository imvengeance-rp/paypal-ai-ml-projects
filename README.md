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

Verified from GitHub Actions on commit `2c917ce352f24f8086f280fb797d977fdbbff9ea` (25 Dec 2026):
- Python CI: **16 tests passed** on each of Python 3.10, 3.11 and 3.12 (48 successful test executions).
- Project Benchmarks: all three project benchmark steps completed; JSON reports uploaded as the `paypal-ai-ml-benchmark-results` artifact.
- [Python CI run #48](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51696148577) · [Project Benchmarks run](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51696148448)
- [Validation-tuned multi-seed evaluation commit](https://github.com/imvengeance-rp/paypal-ai-ml-projects/commit/44983942740a0111cbf82dc99de8c754c668e966) · [Threshold regression-test commit](https://github.com/imvengeance-rp/paypal-ai-ml-projects/commit/2c917ce352f24f8086f280fb797d977fdbbff9ea)

### Fraud benchmark: five-seed held-out test results

Each seed uses 2,000 synthetic transactions, a stratified 60/20/20 train/validation/test split, and 40 GCN epochs. Tuned thresholds are selected on validation data only; all reported metrics are on the held-out test partition.

| Model / threshold | Accuracy (mean ± std) | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| Logistic regression, fixed 0.5 | 0.6435 ± 0.0221 | 0.2920 | 0.6166 | 0.3960 | 0.3545 |
| Logistic regression, validation-tuned | 0.5800 ± 0.1066 | 0.2803 | 0.7072 | 0.3951 | 0.3545 |
| Residual GCN, fixed 0.5 | 0.5435 ± 0.0312 | 0.1917 | 0.4353 | 0.2657 | 0.1907 |
| Residual GCN, validation-tuned | 0.1890 ± 0.0093 | 0.1885 | 0.9917 | 0.3166 | 0.1907 |

The logistic-regression baseline is stronger on mean F1 and average precision under both threshold policies. Validation tuning raises recall but does not improve mean F1; for the GCN, it selects thresholds that classify nearly every test transaction as positive, sharply reducing accuracy. This highlights poor score separation/calibration and threshold instability rather than a GCN win. Do not claim that the GCN outperforms the baseline.

The graph is transductive: validation/test graph topology is present during message passing, while their labels are not used for gradient updates or threshold selection. This is a controlled synthetic experiment, not a strict temporal or inductive production evaluation. Future work should test inductive/temporal splits, calibration, feature ablations, class-conditional error analysis, and stronger graph baselines.

### Other project smoke-test results

| Experiment | Verified result |
|---|---|
| Financial GraphRAG | Refund-window query retrieved fictional source `POL-001` (retrieval score 0.3849); response included merchant/issuer timing caveat and did not abstain. |
| LLM evaluation | 4 deterministic demo cases; keyword coverage 1.0; abstention accuracy 1.0; unsafe-flag rate 0.0. |

GraphRAG results use a fictional corpus. The LLM report uses deterministic demo responses—not a pretrained model or LoRA-fine-tuned model. Neither result is evidence of production financial accuracy or pretrained-LLM safety.

## Responsible-use boundaries

- Synthetic examples are not representative of real fraud or payment operations.
- Fraud scores are research signals, never automatic adverse decisions.
- Financial answers are limited to a fictional corpus and return source IDs.
- Never commit credentials, payment data, customer data, or private documents.
- Human review, access control, privacy, fairness, drift and false-positive analysis are required before any real deployment.

## Reproducibility

Seeded data and deterministic evaluation examples are included. Scripts generate metrics at runtime; there are no fabricated benchmark results. GitHub Actions runs automated tests on pushes and pull requests.

MIT License.
