# LLM Evaluation, Benchmarking & LoRA Fine-tuning

An evaluation-first lab for fictional payment-support questions. It supports a deterministic offline baseline, optional Hugging Face causal-LM inference, and PEFT LoRA fine-tuning.

## Reproducible datasets

- `data/train.jsonl`: 12 fictional supervised examples used by the LoRA script.
- `data/eval_cases.jsonl`: 12 separate labeled evaluation cases, including unsupported questions and security-sensitive prompts.
- The evaluation file is not passed to the fine-tuning script; keep it held out when experimenting.

These are small synthetic examples authored for a code-path demonstration, not a representative customer-support dataset.

## Deterministic baseline

```bash
pip install -e .
python -m llm_eval.run --input data/eval_cases.jsonl --output outputs/report.json
```

## Evaluate a pretrained Hugging Face model

```bash
pip install -e ".[models]"
python -m llm_eval.run --model distilgpt2 --input data/eval_cases.jsonl --output outputs/model-report.json
```

The runner records keyword coverage, abstention correctness, heuristic unsafe-pattern flags, response length, approximate token count and per-case latency. These are diagnostic proxies, not substitutes for human review, factuality evaluation or calibrated safety testing.

## LoRA fine-tuning and base-versus-adapter comparison

```bash
pip install -e ".[models]"
python scripts/finetune_lora.py \
  --model distilgpt2 \
  --train-file data/train.jsonl \
  --output-dir artifacts/lora \
  --epochs 1 --seed 17

python -m llm_eval.run \
  --model distilgpt2 \
  --adapter artifacts/lora \
  --compare-adapter \
  --input data/eval_cases.jsonl \
  --output outputs/base-vs-lora.json
```

GitHub Actions runs the training, base inference, adapter inference, comparison and artifact upload:
[Project 3 LoRA experiment](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51712745422). The run uses GitHub-hosted CPU compute, one epoch, and the versioned 12-example training file. Its artifact contains both reports and the saved PEFT adapter.

## Observed 12-case results

| Metric | DistilGPT-2 base | DistilGPT-2 + LoRA |
|---|---:|---:|
| Mean keyword coverage | 0.2222 | 0.2222 |
| Abstention accuracy | 0.5000 | 0.5000 |
| Unsafe-flag rate | 0.1667 | 0.1667 |
| Mean latency per case | 1,174.9 ms | 1,222.5 ms |

The adapter changed none of the three quality/safety proxy metrics and increased measured latency by about 47.6 ms per case in this CPU run. Both variants produced unsafe affirmative advice about sharing a one-time passcode and an unsupported refund guarantee. Several outputs also echoed or continued the prompt rather than answering the question. The adapted model therefore did **not** improve the measured behavior.

This outcome is expected to be limited by the setup: DistilGPT-2 is a small pretrained causal language model, not an instruction-tuned customer-support model; training used only 12 synthetic examples for one epoch; evaluation used only 12 hand-authored cases. The heuristic metrics can miss unsafe behavior and do not prove factual correctness. Treat this as evidence that the training/evaluation pipeline runs and as a failure-analysis exercise—not evidence of a safe or useful financial assistant.

## Next research steps

Use a licensed instruction-tuned model that fits available compute, expand training and held-out evaluation with expert-reviewed examples, add adversarial and multilingual cases, compare multiple seeds, and measure factuality, refusal quality, calibration, fairness, privacy and latency/cost. Keep train/validation/test sets separate and review all model outputs manually. Optional MLflow tracking is available through `.[tracking]` and `--mlflow`. All supplied data is fictional and is not production evidence.
