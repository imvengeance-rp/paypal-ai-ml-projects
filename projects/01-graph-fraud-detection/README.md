# Graph-Based Financial Fraud Detection

Seeded synthetic transaction generator, NetworkX entity graph, PyTorch two-layer GCN, scikit-learn logistic-regression baseline, classification metrics and FastAPI demo endpoint.

## Run
```bash
pip install -e .
python -m fraud_demo.train --samples 2000 --epochs 40
uvicorn fraud_demo.api:app --reload
```
Try `GET /health` and `POST /score` with `{"amount":240,"txn_hour":2,"is_new_device":1,"merchant_risk":0.8,"shared_device_degree":4}`.

The training command prints accuracy, precision, recall, F1 and average precision for both models. Use temporal splits, validation-based thresholding, multiple seeds, confidence intervals and subgroup false-positive analysis for rigorous work. All labels and metrics are synthetic; the API endpoint is an illustrative heuristic, not trained GCN inference or a production decision system.