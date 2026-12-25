# LLM Evaluation, Benchmarking & LoRA Fine-tuning

Deterministic evaluator for fictional payment-support examples plus optional Hugging Face Transformers/PEFT LoRA fine-tuning.

```bash
pip install -e .
python -m llm_eval.run --input data/eval_cases.jsonl --output outputs/report.json
```
Reports keyword coverage, abstention correctness, unsafe-pattern flags, response length and latency. These heuristic proxies are not a pretrained-model benchmark or a substitute for expert review.

Optional fine-tuning:
```bash
pip install -e ".[models]"
python scripts/finetune_lora.py --model distilgpt2 --output-dir artifacts/lora
```
Review model licenses, data rights, compute needs and held-out evaluation before training. The tiny sample corpus is code-path demonstration only. Rigorous experiments should use held-out test data, multiple seeds, model/hardware/token/cost tracking, ablations and human review of factuality, fairness, privacy and safety.