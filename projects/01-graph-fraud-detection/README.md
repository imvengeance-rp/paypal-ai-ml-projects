

## Residual skip-path architecture ablation

Run the matched architecture comparison:

```bash
python -m fraud_demo.residual_ablation --samples 2000 --epochs 40 --seed 17 --repeats 3
```

The benchmark compares logistic regression, the residual GCN, and a matched GCN with the direct input-to-logit skip path removed. All models use the same generated events and graph for each seed. Each run uses a stratified 60/20/20 split, train-only feature scaling, validation-only F1 threshold selection, and held-out test metrics. The graph is transductive: unlabeled validation/test topology is present during message passing. Results are synthetic.

The successful [Python CI #75](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51703162001) passed on Python 3.10, 3.11 and 3.12. [Project Benchmarks #32](https://github.com/imvengeance-rp/paypal-ai-ml-projects/actions/runs/51703161983) completed the residual ablation and uploaded `graph-fraud-residual-ablation.json` in the `paypal-ai-ml-benchmark-results` artifact.

Across seeds 17, 118 and 219 (2,000 synthetic transactions per seed), mean held-out test metrics were:

| Model | F1 | Average precision |
|---|---:|---:|
| Logistic regression | 0.3935 ± 0.0163 | **0.3421 ± 0.0099** |
| Residual GCN | **0.3149 ± 0.0169** | 0.1848 ± 0.0166 |
| GCN without skip path | 0.3085 ± 0.0165 | 0.2045 ± 0.0379 |

The residual skip path produced a small mean F1 increase over the no-skip GCN (about 0.0064), but its mean average precision was lower (about 0.0197). The tabular logistic-regression baseline remained stronger on both metrics. This ablation therefore supports only a limited F1 benefit for the skip path in this synthetic setup; it does not establish graph-model superiority or production value.
