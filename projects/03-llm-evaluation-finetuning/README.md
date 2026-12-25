# LLM Evaluation, Benchmarking & LoRA Fine-tuning

An evaluation-first lab for fictional payment-support questions. It supports a deterministic offline baseline and optional real Hugging Face causal-LM inference, plus a PEFT LoRA fine-tuning starter.

## Deterministic baseline
```bash
pip install -e .
python -m llm_eval.run --input data/eval_cases.jsonl --output outputs/report.json
```

## Evaluate a Hugging Face model
```bash
pip install -e ".[models]"
python -m llm_eval.run --model distilgpt2 --input data/eval_cases.jsonl --output outputs/model-report.json
```
The runner records keyword coverage, abstention correctness, unsafe-pattern flags, response length, approximate token count and per-case latency. These lightweight metrics are proxies, not a substitute for expert human evaluation, calibrated safety testing or a statistically powered benchmark.

## Optional LoRA fine-tuning
```bash
pip install -e ".[models]"
python scripts/finetune_lora.py --model distilgpt2 --output-dir artifacts/lora
```
Review model licenses, data rights and compute needs before training. The included tiny corpus only validates the training code path; it is not sufficient for a useful financial-support model.

For rigorous experiments, keep a held-out test set, run multiple seeds, record model revision/hardware/tokens/cost, compare base and adapted models, conduct prompt/retrieval ablations, and human-review factuality, fairness, privacy and safety. Install `.[tracking]` and use `--mlflow` to log aggregate metrics.