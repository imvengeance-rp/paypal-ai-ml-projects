"""Minimal optional causal-LM LoRA fine-tuning starter; not production training."""
import argparse
from datasets import Dataset
from transformers import AutoModelForCausalLM,AutoTokenizer,Trainer,TrainingArguments,DataCollatorForLanguageModeling
from peft import LoraConfig,get_peft_model,TaskType
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default="distilgpt2");p.add_argument("--output-dir",default="artifacts/lora");p.add_argument("--epochs",type=float,default=1);a=p.parse_args()
    rows=[{"text":"Question: What should a payment dispute include? Answer: A transaction reference, date, amount, and concise explanation."},{"text":"Question: Should a one-time passcode be shared? Answer: No. Never share a one-time passcode."},{"text":"Question: Are cross-border fees fixed? Answer: No. Fees vary by country, funding method, and transaction type."}]
    tok=AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(a.model)
    targets=["c_attn"] if "gpt2" in a.model.lower() else None
    model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=8,lora_alpha=16,lora_dropout=.05,target_modules=targets))
    ds=Dataset.from_list(rows).map(lambda b:tok(b["text"],truncation=True,max_length=128),batched=True,remove_columns=["text"])
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=a.output_dir,num_train_epochs=a.epochs,per_device_train_batch_size=2,save_strategy="no",report_to="none"),train_dataset=ds,data_collator=DataCollatorForLanguageModeling(tok,mlm=False))
    trainer.train();model.save_pretrained(a.output_dir);tok.save_pretrained(a.output_dir);print("Saved adapter to",a.output_dir)
if __name__=="__main__":main()