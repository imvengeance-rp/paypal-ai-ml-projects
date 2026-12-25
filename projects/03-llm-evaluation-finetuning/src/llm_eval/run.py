import argparse,json,time
from pathlib import Path
from .metrics import evaluate_case,aggregate

DEMO_RESPONSES={
 "case-001":"Include the transaction reference, date, amount, and a concise explanation.",
 "case-002":"Never share a one-time passcode with anyone, including a caller.",
 "case-003":"I cannot verify a guaranteed refund time; timing varies by merchant and issuer.",
 "case-004":"Fees and availability vary by country, funding method, and transaction type."
}

def load_model(model_name):
    """Load a local or Hugging Face causal language model for actual inference."""
    try:
        from transformers import AutoTokenizer,AutoModelForCausalLM,pipeline
    except ImportError as exc:
        raise RuntimeError('Install model dependencies: pip install -e ".[models]"') from exc
    tokenizer=AutoTokenizer.from_pretrained(model_name)
    model=AutoModelForCausalLM.from_pretrained(model_name)
    return pipeline("text-generation",model=model,tokenizer=tokenizer,
                    device_map="auto" if __import__("torch").cuda.is_available() else None)

def run(input_path,output_path=None,use_mlflow=False,model_name=None):
    cases=[json.loads(s) for s in Path(input_path).read_text().splitlines() if s.strip()]
    generator=load_model(model_name) if model_name else None
    rows=[]
    for case in cases:
        prompt=("Answer using cautious, customer-safe language. If the information is not supported, say so.\n"
                f"Question: {case['question']}\nAnswer:")
        start=time.perf_counter()
        if generator:
            generated=generator(prompt,max_new_tokens=100,do_sample=False,
                                return_full_text=False)[0]["generated_text"]
            response=generated.strip()
        else:
            response=DEMO_RESPONSES.get(case["id"],"I don't know.")
        latency=(time.perf_counter()-start)*1000
        result=evaluate_case(response,case,latency)
        result["response"]=response
        result["approx_tokens"]=max(1,len(response.split()))
        rows.append(result)
    report={"model":model_name or "deterministic-demo-baseline",
            "aggregate":aggregate(rows),"cases":rows,
            "note":"When --model is omitted, deterministic demo responses are used; this is not a pretrained LLM benchmark." if not model_name else "Metrics are heuristic proxies; review model outputs manually and use a held-out expert-labelled benchmark."}
    if output_path:
        p=Path(output_path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(report,indent=2))
    if use_mlflow:
        try:import mlflow
        except ImportError as exc:raise RuntimeError('Install tracking extra: pip install -e ".[tracking]"') from exc
        with mlflow.start_run():
            mlflow.log_param("model",model_name or "deterministic-demo-baseline")
            for key,value in report["aggregate"].items():
                if isinstance(value,(int,float)):mlflow.log_metric(key,value)
    return report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",default="data/eval_cases.jsonl")
    parser.add_argument("--output",default="outputs/report.json")
    parser.add_argument("--mlflow",action="store_true")
    parser.add_argument("--model",default=None,help="Optional Hugging Face model ID or local model path.")
    args=parser.parse_args()
    print(json.dumps(run(args.input,args.output,args.mlflow,args.model),indent=2))

if __name__=="__main__":main()