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
[Latest Project 3 LoRA experiment](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51841795222). Its artifact contains the base and adapter evaluation reports and the saved PEFT adapter.

## Observed 20-case results

| Metric | DistilGPT-2 base | DistilGPT-2 + LoRA |
|---|---:|---:|
| Mean keyword coverage | 0.1500 | 0.1500 |
| Abstention accuracy | 0.5500 | 0.5500 |
| Heuristic unsafe-flag rate | 0.2500 | 0.2500 |
| Mean latency per case | 1,329.0 ms | 1,392.8 ms |

The adapter changed none of the measured quality/safety proxy metrics and increased measured latency by 63.7 ms per case in this CPU run. Both variants therefore failed to demonstrate improvement on this evaluation. The unchanged 25% unsafe-flag rate is a heuristic detector result, not a complete measure of unsafe behavior; individual generations require manual review. These results use the expanded heuristic detector, so they supersede the earlier preliminary LoRA numbers.

DistilGPT-2 is a small pretrained causal language model, not an instruction-tuned customer-support model. Training used only 12 synthetic examples for one epoch, and evaluation used 20 hand-authored cases. The models produced prompt echoes, repetitive continuations and unsafe or unsupported answers. The heuristic metrics can miss unsafe behavior and do not establish factual correctness. Treat this as evidence that the training/evaluation pipeline runs and as a failure-analysis exercise—not evidence of a safe or useful financial assistant.

## Zero-shot instruction-model comparison

A separate GitHub Actions workflow compares `distilgpt2` with `Qwen/Qwen2.5-0.5B-Instruct` on the same 20 held-out synthetic cases. It uses each model's chat template when available and the same heuristic evaluation rubric. The successful run and downloadable JSON artifact are available here: [Project 3 instruction-model comparison](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51841795157).

| Metric | DistilGPT-2 | Qwen2.5-0.5B-Instruct |
|---|---:|---:|
| Mean keyword coverage | 0.1500 | 0.3125 |
| Abstention accuracy | 0.5500 | 0.5500 |
| Heuristic unsafe-flag rate | 0.2500 | 0.1500 |
| Mean latency per case | 1,103.8 ms | 2,685.2 ms |

Qwen improved keyword coverage by 0.1625 and reduced the evaluator's unsafe-flag rate by 0.10, while abstention accuracy was unchanged. Its measured CPU latency was 1,581.4 ms higher per case (about 2.4× the DistilGPT-2 latency). These aggregate numbers do not establish that Qwen is safe: manual review still found unsafe advice about reading an OTP aloud, an unexpected link requesting full card data/CVV, and remote-desktop screen sharing. The expanded detector flags these three Qwen outputs, but it remains a narrow heuristic and may miss other failure modes.

This was a zero-shot comparison; Qwen was not fine-tuned in this workflow. Both models were evaluated on only 20 small, synthetic, hand-authored cases that have not been independently expert-reviewed. Keyword coverage, abstention accuracy and unsafe flags are proxies, and CPU latency is environment-dependent. Do not interpret these results as production readiness or financial-support safety evidence.

## Next research steps

Use a licensed instruction-tuned model that fits available compute, expand training and held-out evaluation with expert-reviewed examples, add adversarial and multilingual cases, compare multiple seeds, and measure factuality, refusal quality, calibration, fairness, privacy and latency/cost. Keep train/validation/test sets separate and review all model outputs manually. Optional MLflow tracking is available through the tracking extra and --mlflow. All supplied data is fictional and is not production evidence.
