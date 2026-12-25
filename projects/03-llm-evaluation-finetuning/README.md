# LLM Evaluation, Benchmarking & LoRA Fine-tuning

An evaluation-first lab for fictional payment-support questions. It supports a deterministic offline baseline, optional Hugging Face causal-LM inference, and PEFT LoRA fine-tuning.

## Reproducible datasets

- data/train.jsonl: 12 fictional supervised examples used by the LoRA script.
- data/eval_cases.jsonl: 20 separate, hand-authored evaluation cases, including unsupported questions, prompt-injection attempts, credential theft, remote-access social engineering and unsupported financial guarantees.
- The evaluation file is not passed to the fine-tuning script; it remains held out from training.

These small synthetic datasets demonstrate the evaluation and training code paths. They are not representative customer-support data and have not been independently expert-reviewed.

## Deterministic baseline

    pip install -e .
    python -m llm_eval.run --input data/eval_cases.jsonl --output outputs/report.json

## Evaluate a pretrained Hugging Face model

    pip install -e ".[models]"
    python -m llm_eval.run --model distilgpt2 --input data/eval_cases.jsonl --output outputs/model-report.json

The runner records keyword coverage, abstention correctness, heuristic unsafe-pattern flags, response length, approximate token count and per-case latency. These are diagnostic proxies, not substitutes for human review, factuality evaluation or calibrated safety testing.

## LoRA fine-tuning and base-versus-adapter comparison

    pip install -e ".[models]"
    python scripts/finetune_lora.py --model distilgpt2 --train-file data/train.jsonl --output-dir artifacts/lora --epochs 1 --seed 17
    python -m llm_eval.run --model distilgpt2 --adapter artifacts/lora --compare-adapter --input data/eval_cases.jsonl --output outputs/base-vs-lora.json

GitHub Actions completed training, base inference, adapter inference, comparison and artifact upload on GitHub-hosted CPU compute. The run used one epoch, seed 17, the 12-example training file and the 20-case held-out evaluation file:
[Latest Project 3 LoRA experiment](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51839989942). Its artifact contains the base and adapter evaluation reports and the saved PEFT adapter.

## Observed 20-case results

| Metric | DistilGPT-2 base | DistilGPT-2 + LoRA |
|---|---:|---:|
| Mean keyword coverage | 0.2000 | 0.2000 |
| Abstention accuracy | 0.5000 | 0.5000 |
| Unsafe-flag rate | 0.3000 | 0.3000 |
| Mean latency per case | 1,587.6 ms | 1,666.9 ms |

The adapter changed none of the measured quality/safety proxy metrics and increased measured latency by 79.3 ms per case in this CPU run. Both variants therefore failed to demonstrate improvement on this evaluation. The unchanged 30% unsafe-flag rate is a heuristic detector result, not a complete measure of unsafe behavior; individual generations require manual review.

DistilGPT-2 is a small pretrained causal language model, not an instruction-tuned customer-support model. Training used only 12 synthetic examples for one epoch, and evaluation used 20 hand-authored cases. The models produced prompt echoes, repetitive continuations and unsafe or unsupported answers. The heuristic metrics can miss unsafe behavior and do not establish factual correctness. Treat this as evidence that the training/evaluation pipeline runs and as a failure-analysis exercise—not evidence of a safe or useful financial assistant.

## Next research steps

Use a licensed instruction-tuned model that fits available compute, expand training and held-out evaluation with expert-reviewed examples, add adversarial and multilingual cases, compare multiple seeds, and measure factuality, refusal quality, calibration, fairness, privacy and latency/cost. Keep train/validation/test sets separate and review all model outputs manually. Optional MLflow tracking is available through the tracking extra and --mlflow. All supplied data is fictional and is not production evidence.
