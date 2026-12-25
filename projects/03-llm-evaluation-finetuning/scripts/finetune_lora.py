"""Minimal optional causal-LM LoRA fine-tuning starter; not production training."""
import argparse
import json
from pathlib import Path

from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType


def load_training_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or any(not isinstance(row.get("text"), str) or not row["text"].strip() for row in rows):
        raise ValueError("Training JSONL must contain at least one non-empty text field per row")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument("--train-file", default="data/train.jsonl")
    parser.add_argument("--output-dir", default="artifacts/lora")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    set_seed(args.seed)
    rows = load_training_rows(args.train_file)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    targets = ["c_attn"] if "gpt2" in args.model.lower() else None
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=targets,
    )
    model = get_peft_model(model, config)
    dataset = Dataset.from_list(rows).map(
        lambda batch: tokenizer(
            [text + tokenizer.eos_token for text in batch["text"]],
            truncation=True,
            max_length=args.max_length,
        ),
        batched=True,
        remove_columns=["text"],
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=2,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
            data_seed=args.seed,
        ),
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Trained on {len(rows)} examples; saved adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
