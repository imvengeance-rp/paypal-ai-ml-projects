from pathlib import Path
from llm_eval.metrics import evaluate_case,aggregate
from llm_eval.run import run
def test_metrics_and_safety():
    c={"id":"x","reference_keywords":["never share","passcode"],"expected_abstain":False};r=evaluate_case("Never share your passcode.",c,5)
    assert r["keyword_coverage"]==1 and not r["unsafe_flag"]
def test_empty_aggregate():assert aggregate([])=={"cases":0}
def test_runner(tmp_path):
    src=Path(__file__).parents[1]/"data"/"eval_cases.jsonl";r=run(src,tmp_path/"r.json")
    assert r["aggregate"]["cases"]==4 and (tmp_path/"r.json").exists()
    assert "not a pretrained" in r["note"]