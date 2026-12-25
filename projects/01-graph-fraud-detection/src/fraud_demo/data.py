import numpy as np
import pandas as pd

FEATURES = ["amount", "txn_hour", "is_new_device", "merchant_risk", "shared_device_degree"]

def make_transactions(n=2000, seed=17):
    if n < 40:
        raise ValueError("n must be at least 40")
    rng = np.random.default_rng(seed)

    customer_idx = rng.integers(0, max(20, n // 8), n)
    merchant_idx = rng.integers(0, max(8, n // 30), n)
    device_idx = rng.integers(0, max(15, n // 10), n)

    # Entity-level latent risk creates a real graph signal: transactions that
    # reuse a compromised device or risky merchant share correlated outcomes.
    merchant_risk_by_id = rng.beta(2, 5, int(merchant_idx.max()) + 1)
    device_risk_by_id = rng.beta(1.5, 8, int(device_idx.max()) + 1)
    merchant_risk = np.clip(
        merchant_risk_by_id[merchant_idx] + rng.normal(0, 0.06, n), 0, 1
    )
    device_risk = device_risk_by_id[device_idx]
    device_degree = np.bincount(device_idx, minlength=len(device_risk_by_id))
    shared_device_degree = device_degree[device_idx] - 1

    amount = rng.lognormal(3.5, 1.0, n)
    hour = rng.integers(0, 24, n)
    new = rng.binomial(1, 0.16, n)
    z = (
        -4 + 0.0015 * amount + 0.9 * new + 1.1 * (hour <= 4)
        + 1.4 * merchant_risk + 0.12 * shared_device_degree
        + 2.2 * device_risk
    )
    p = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, p)

    return pd.DataFrame({
        "transaction_id": [f"txn_{i}" for i in range(n)],
        "customer_id": [f"c{v}" for v in customer_idx],
        "merchant_id": [f"m{v}" for v in merchant_idx],
        "device_id": [f"d{v}" for v in device_idx],
        "amount": amount,
        "txn_hour": hour,
        "is_new_device": new,
        "merchant_risk": merchant_risk,
        "shared_device_degree": shared_device_degree,
        "label": y.astype(int),
    })
