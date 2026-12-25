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
The training starter writes a PEFT adapter. The tiny included training set is only a code-path smoke test and is not sufficient to train a useful financial-support model.

## Compare base model with its LoRA adapter
After training, run the same held-out cases against the base model and adapter:

```bash
python -m llm_eval.run \
  --model distilgpt2 \
  --adapter artifacts/lora \
  --compare-adapter \
  --input data/eval_cases.jsonl \
  --output outputs/base-vs-lora.json
```

The comparison report includes each model's per-case responses and aggregate heuristic metrics, plus adapted-minus-base deltas for keyword coverage, abstention accuracy, unsafe-flag rate and latency. This enables a reproducible before/after check; it does not make a small demo set statistically meaningful. Review model licenses, data rights and compute needs before training.

For rigorous experiments, use a larger expert-labeled dataset with a held-out split, run multiple seeds, record model revision/hardware/tokens/cost, conduct prompt/retrieval ablations, and human-review factuality, fairness, privacy and safety. Install `.[tracking]` and use `--mlflow` to log aggregate metrics. The included four-case evaluation corpus and three-example training corpus are fictional and are not production evidence.
