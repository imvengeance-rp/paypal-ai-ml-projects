# PayPal AI/ML Engineering Portfolio

Three reproducible portfolio projects aligned to payments AI: graph-based fraud detection, multi-agent financial GraphRAG, and LLM evaluation/LoRA fine-tuning.

> **Evidence policy:** Synthetic/demo data only. No PayPal or real customer data is used. Reported metrics below are reproducible offline experiments, not production performance.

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

Verified from GitHub Actions on commit `5938b71e0afdeb937dca27162f4ec333787add03` (25 Dec 2026):
- Python CI: **22 tests passed** on each of Python 3.10, 3.11 and 3.12 (**66 successful test executions**); one expected scikit-learn warning per run for the single-class validation edge-case test.
- Project Benchmarks: fraud benchmark, fraud diagnostics, GraphRAG smoke test, and deterministic LLM evaluation all completed successfully.
- [Python CI run #58](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51698749869) · [Project Benchmarks run #18](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51698749849)
- [Benchmark artifact](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51698749849) (`paypal-ai-ml-benchmark-results`, JSON reports; expires 24 Jan 2027).

### Fraud benchmark: five-seed held-out test results

Each seed uses 2,000 synthetic transactions, a stratified 60/20/20 train/validation/test split, and 40 GCN epochs. Tuned thresholds are selected on validation data only; all reported metrics are on the held-out test partition.

| Model / threshold | Accuracy (mean ± std) | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| Logistic regression, fixed 0.5 | 0.6435 ± 0.0221 | 0.2920 | 0.6166 | 0.3960 | 0.3545 |
| Logistic regression, validation-tuned | 0.5800 ± 0.1066 | 0.2803 | 0.7072 | 0.3951 | 0.3545 |
| Residual GCN, fixed 0.5 | 0.5435 ± 0.0312 | 0.1917 | 0.4353 | 0.2657 | 0.1907 |
| Residual GCN, validation-tuned | 0.1890 ± 0.0093 | 0.1885 | 0.9917 | 0.3166 | 0.1907 |

The logistic-regression baseline is stronger on mean F1 and average precision under both threshold policies. Validation tuning raises recall but does not improve mean F1; for the GCN, it selects thresholds that classify nearly every test transaction as positive, sharply reducing accuracy. This highlights poor score separation/threshold stability rather than a GCN win. Do not claim that the GCN outperforms the baseline.

### Fraud diagnostics: validation FPR-constrained operating point

A second diagnostic run evaluates three seeds (17, 118, 219), each with 2,000 synthetic transactions. For each model, the operating threshold is selected using the validation partition to maximize F1 subject to **validation FPR <= 20%**. The following are means across the three untouched test partitions:

| Model / feature set | Test F1 | Average precision | Brier score | Test FPR | Test FNR |
|---|---:|---:|---:|---:|---:|
| Logistic regression, all features | 0.3424 | 0.3421 | 0.2306 | 0.2071 | 0.6074 |
| Logistic regression, behavior only | 0.3518 | 0.3326 | 0.2406 | 0.1760 | 0.6281 |
| Logistic regression, without merchant risk | 0.3244 | 0.3323 | 0.2334 | 0.2040 | 0.6366 |
| Logistic regression, without shared-device degree | 0.3534 | 0.3310 | 0.2379 | 0.2152 | 0.5882 |
| Random forest | 0.3317 | 0.2944 | 0.1939 | 0.1749 | 0.6475 |
| Histogram gradient boosting | 0.3216 | 0.2843 | 0.1591 | 0.1943 | 0.6476 |
| Residual GCN | 0.1704 | 0.1848 | 0.2504 | 0.1849 | 0.8320 |

The 20% constraint applies to **validation FPR**, not test FPR; held-out test FPR is an independent estimate and can exceed 20% (for example, 20.71% for all-feature logistic regression). These are operating-point metrics, so F1/recall/FPR/FNR depend on the selected threshold; average precision and Brier score evaluate ranking/probability quality and do not depend on that threshold. The logistic-regression all-feature model has the strongest mean average precision in this comparison, while behavior-only logistic regression has slightly higher mean F1 at this constrained operating point. No single metric establishes a universally best model.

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
