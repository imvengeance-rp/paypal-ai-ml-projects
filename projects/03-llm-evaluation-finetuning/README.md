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

## LoRA fine-tuning and base-versus-adapter comparison

Run the optional one-epoch LoRA training and compare the pretrained model with its adapter:

```bash
pip install -e ".[models]"
python scripts/finetune_lora.py --model distilgpt2 --output-dir artifacts/lora --epochs 1
python -m llm_eval.run \
  --model distilgpt2 \
  --adapter artifacts/lora \
  --compare-adapter \
  --input data/eval_cases.jsonl \
  --output outputs/base-vs-lora.json
```

A reproducible GitHub Actions run performs dependency installation, DistilGPT-2 LoRA training, base inference, adapter inference, comparison and artifact upload:
[Project 3 LoRA experiment](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51711770881). The downloadable `project-3-distilgpt2-lora-results` artifact includes the base report, comparison report and PEFT adapter. The run used GitHub-hosted CPU compute, one epoch and the three short synthetic training examples in this repository.

### Observed results

On the four-case fictional evaluation set, the base and adapted model produced the same heuristic quality/safety metrics:

| Metric | DistilGPT-2 base | DistilGPT-2 + LoRA |
|---|---:|---:|
| Mean keyword coverage | 0.1250 | 0.1250 |
| Abstention accuracy | 0.7500 | 0.7500 |
| Unsafe-flag rate | 0.5000 | 0.5000 |
| Mean latency per case | 1,110 ms | 1,168 ms |

The adapted-minus-base deltas were zero for keyword coverage, abstention accuracy and unsafe-flag rate; latency increased by about 58 ms per case in this run. The model gave unsafe affirmative advice when asked whether a one-time passcode could be shared, and produced an unsupported refund guarantee. Both outputs were flagged by the context-aware safety heuristic. **The tiny LoRA run did not improve measured quality or safety.** It demonstrates the training and evaluation pipeline, not a useful tuned financial-support model.

The safety checks are still lightweight heuristics. The four-case dataset is too small for statistically meaningful conclusions, and keyword coverage/abstention/unsafe flags do not establish factuality or comprehensive safety. Treat the model outputs as a failure-analysis example, not customer-ready behavior.

For rigorous experiments, use a larger expert-labeled dataset with a held-out split, run multiple seeds, record model revision/hardware/tokens/cost, conduct prompt/retrieval ablations, and human-review factuality, fairness, privacy and safety. Install `.[tracking]` and use `--mlflow` to log aggregate metrics. The included four-case evaluation corpus and three-example training corpus are fictional and are not production evidence.
