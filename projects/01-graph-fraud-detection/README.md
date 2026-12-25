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


### Latest diagnostic snapshot (3 seeds)

The successful [Project Benchmarks run #14](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51698035207) uploaded `graph-fraud-diagnostics.json` (artifact: `paypal-ai-ml-benchmark-results`). Across seeds 17, 118 and 219, mean held-out test results were:

| Model / feature set | F1 | Average precision |
|---|---:|---:|
| Logistic regression, all features | 0.3853 | **0.3421** |
| Logistic regression, behavior only | **0.3872** | 0.3326 |
| Logistic regression, without merchant risk | 0.3899 | 0.3323 |
| Logistic regression, without shared-device degree | 0.3755 | 0.3310 |
| Random forest | 0.3359 | 0.2944 |
| Histogram gradient boosting | 0.1787 | 0.2843 |
| Residual GCN | 0.2462 | 0.1848 |

These are averages over three diagnostic seeds, not the separate five-seed primary benchmark. The all-feature logistic model has the highest average precision in this comparison. Removing shared-device degree lowers average precision by about 0.011, suggesting that feature contributes ranking signal in this synthetic setup; this ablation alone does not establish causal or real-world value.

The GCN's validation-tuned operating point has mean test false-positive rate about 0.998, meaning it labels nearly every negative as positive. Its recall is high because of this degenerate operating point, not because it is a useful detector. Random forest and histogram gradient boosting also trail logistic regression on average precision in this small comparison.

The successful [Python CI #54](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51698035102) passed on Python 3.10, 3.11 and 3.12. All results use generated synthetic data; no live payments data or production fraud outcomes were used.


## Operating-point and calibration diagnostics

The diagnostic report also evaluates a validation-selected threshold constrained to false-positive rate (FPR) no greater than 0.20, then reports its performance on the untouched test partition. This makes the trade-off explicit instead of allowing an unconstrained F1 threshold to classify almost every transaction as suspicious. Test-set FPR can differ from the validation cap and is reported rather than assumed. The report includes Brier score as a probability-calibration diagnostic; lower is better, but comparisons should account for the synthetic label distribution and should not be treated as production calibration.


## Chronological and inductive evaluation

Run the separate future-period experiment:

```bash
python -m fraud_demo.temporal --samples 2000 --epochs 40 --seed 17 --repeats 3
```

This experiment differs from the stratified benchmark:
- Transactions are generated in event order and split chronologically into 70% train, 15% validation, and 15% future test.
- The shared-device-degree feature is calculated from transactions observed **before** the current event, not from the full dataset.
- Logistic regression is fitted on the train period; its operating threshold is selected on validation.
- The GCN is trained on the training-period graph. Validation and test graphs are independently constructed, with no edges crossing periods; the validation threshold is selected without test labels.
- The benchmark reports held-out future-period metrics across multiple seeds.

This is a deliberately strict, partition-isolated inductive test: the GCN does not carry learned entity embeddings or historical graph state into later partitions. It therefore measures transfer to independently constructed future-period graphs, not the performance of a production streaming graph with a maintained historical entity store. Data and outcomes remain synthetic. The benchmark workflow stores its report as `graph-fraud-temporal.json`.


### Temporal benchmark snapshot (3 seeds)

The successful [Python CI #63](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51700049241) passed on Python 3.10, 3.11 and 3.12. [Project Benchmarks #22](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51700049290) completed all benchmark steps and uploaded `graph-fraud-temporal.json`.

Across seeds 17, 118 and 219 (2,000 synthetic events per seed), mean future-test metrics were:

| Model | F1 | Average precision | Recall | False-positive rate |
|---|---:|---:|---:|---:|
| Logistic regression | **0.3852 ± 0.0484** | **0.3301 ± 0.0426** | **0.7016 ± 0.0875** | 0.4288 ± 0.0742 |
| Inductive GCN | 0.3517 ± 0.0191 | 0.3159 ± 0.0580 | 0.6451 ± 0.1830 | 0.4777 ± 0.2579 |

The tabular baseline outperformed the partition-isolated GCN on mean F1 and average precision in this experiment. The GCN also had a higher mean false-positive rate and substantially more variable recall. This is negative comparative evidence, not a reason to claim graph-model superiority.

All results are synthetic. The partition-isolated protocol does not carry learned entity embeddings or historical graph state from training into future periods, so it is not a production streaming-graph evaluation.


## Stateful temporal entity-graph evaluation

Run the stateful event-stream experiment:

```bash
python -m fraud_demo.stateful_temporal --samples 2000 --seed 17 --repeats 3
```

Unlike the partition-isolated experiment above, this protocol retains entity-to-transaction membership across the full chronological stream. Before each event is inserted, it derives features from the already observed customer, merchant, and device histories: prior transaction counts and observable-attribute aggregates. The event is then added to graph state. This ordering prevents the current event and future events from contributing to its own features.

The experiment compares the existing logistic-regression baseline (the original five transaction features) against logistic regression augmented with stateful entity-history features. Both models are trained on the training period, thresholds are selected on validation only, and metrics are reported on the future test period. Graph-state updates never read transaction labels; no fraud-label feedback or delayed-label process is modeled.

The benchmark workflow stores the result as `graph-fraud-stateful.json`. All data are synthetic. This is a stateful, label-free entity-feature experiment, not a streaming GCN or a production fraud system. Report results only after the workflow artifact has been inspected.


### Stateful temporal benchmark snapshot (3 seeds)

The successful [Project Benchmarks run #29](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51701770281) uploaded `graph-fraud-stateful.json`. Across seeds 17, 118 and 219 (2,000 synthetic events per seed), the mean future-test metrics were:

| Model | F1 | Average precision | Recall | False-positive rate |
|---|---:|---:|---:|---:|
| Baseline logistic regression | **0.3852 ± 0.0484** | **0.3301 ± 0.0426** | **0.7016 ± 0.0875** | 0.4288 ± 0.0742 |
| Stateful entity-history logistic regression | 0.3809 ± 0.0510 | 0.3274 ± 0.0616 | 0.5894 ± 0.0562 | **0.3313 ± 0.0396** |

The stateful features reduced mean test false-positive rate by about 9.75 percentage points and improved mean accuracy, while mean F1 and average precision were slightly lower than the baseline. This is a measurable operating-point trade-off, not a universal model improvement. The state builder uses prior observable event attributes only and never reads labels; the model is logistic regression with stateful entity-history features, not a streaming GCN. Results are synthetic and do not establish production fraud performance.
