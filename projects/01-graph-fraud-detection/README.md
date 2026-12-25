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

## Model diagnostics

Run the diagnostic comparison separately from the primary five-seed benchmark:

```bash
python -m fraud_demo.diagnostics --samples 2000 --epochs 40 --seed 17 --repeats 3
```

The report includes:
- Logistic-regression feature ablations (all features, behavioral-only, without merchant risk, and without shared-device degree).
- Logistic regression, random forest, and histogram gradient boosting comparisons.
- Held-out test confusion counts, false-positive/false-negative rates, average precision, and probability quantiles.
- A diagnostic GCN score distribution and threshold comparison.

Each seed uses a stratified 60/20/20 train/validation/test split. Thresholds are selected on validation data only; reported metrics are from the held-out test partition. The GCN remains transductive because the graph contains unlabeled validation/test topology. These results use synthetic data and must not be interpreted as production fraud performance or evidence of real-world generalization.
