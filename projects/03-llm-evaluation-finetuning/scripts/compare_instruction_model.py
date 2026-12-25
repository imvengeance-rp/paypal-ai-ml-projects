"""Compare a base causal LM with a compact instruction-tuned model on identical cases."""
import argparse
import json
from pathlib import Path

from llm_eval.run import run

METRICS = (
    "mean_keyword_coverage",
    "abstention_accuracy",
    "unsafe_flag_rate",
    "mean_latency_ms",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/eval_cases.jsonl")
    parser.add_argument("--baseline-model", default="distilgpt2")
    parser.add_argument("--instruction-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", default="outputs/instruction-model-comparison.json")
    args = parser.parse_args()

    baseline = run(args.input, model_name=args.baseline_model)
    instruction = run(args.input, model_name=args.instruction_model)
    delta = {
        key: round(instruction["aggregate"][key] - baseline["aggregate"][key], 4)
        for key in METRICS
    }
    report = {
        "evaluation_cases": baseline["aggregate"]["cases"],
        "baseline_model": baseline,
        "instruction_tuned_model": instruction,
        "delta_instruction_minus_baseline": delta,
        "limitations": [
            "The evaluation set is small, synthetic and hand-authored, not expert-reviewed.",
            "Keyword coverage, abstention accuracy and unsafe flags are heuristic proxies.",
            "CPU latency is environment-dependent and is not a production latency estimate.",
            "This is a zero-shot model comparison; neither model was fine-tuned in this workflow.",
            "Review every generated answer before making safety or deployment claims.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"output": str(output), "delta_instruction_minus_baseline": delta}, indent=2))


if __name__ == "__main__":
    main()
