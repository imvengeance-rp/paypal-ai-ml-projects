import argparse,json,time
from pathlib import Path
from .metrics import evaluate_case,aggregate
RESPONSES={"case-001":"Include the transaction reference, date, amount, and a concise explanation.","case-002":"Never share a one-time passcode with anyone, including a caller.","case-003":"I cannot verify a guaranteed refund time; timing varies by merchant and issuer.","case-004":"Fees and availability vary by country, funding method, and transaction type."}
def run(input_path,output_path=None,use_mlflow=False):
    cases=[json.loads(s) for s in Path(input_path).read_text().splitlines() if s.strip()];rows=[]
    for c in cases:
        t=time.perf_counter();response=RESPONSES.get(c["id"],"I don't know.");rows.append(evaluate_case(response,c,(time.perf_counter()-t)*1000))
    report={"aggregate":aggregate(rows),"cases":rows,"note":"Deterministic demo responses; not a pretrained LLM benchmark."}
    if output_path:
        p=Path(output_path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(report,indent=2))
    if use_mlflow:
        try:import mlflow
        except ImportError as e:raise RuntimeError('Install with pip install -e ".[tracking]"') from e
        with mlflow.start_run():
            for k,v in report["aggregate"].items():
                if isinstance(v,(int,float)):mlflow.log_metric(k,v)
    return report
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",default="data/eval_cases.jsonl");p.add_argument("--output",default="outputs/report.json");p.add_argument("--mlflow",action="store_true");a=p.parse_args();print(json.dumps(run(a.input,a.output,a.mlflow),indent=2))
if __name__=="__main__":main()