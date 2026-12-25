import numpy as np
import pandas as pd
FEATURES = ["amount","txn_hour","is_new_device","merchant_risk","shared_device_degree"]

def make_transactions(n=2000, seed=17):
    if n < 40: raise ValueError("n must be at least 40")
    rng=np.random.default_rng(seed)
    amount=rng.lognormal(3.5,1.0,n); hour=rng.integers(0,24,n)
    new=rng.binomial(1,.16,n); risk=rng.beta(2,5,n); degree=rng.poisson(1.2,n)
    z=-4+.0015*amount+.9*new+1.1*(hour<=4)+1.4*risk+.22*degree
    p=1/(1+np.exp(-z)); y=rng.binomial(1,p)
    return pd.DataFrame({"transaction_id":[f"txn_{i}" for i in range(n)],
      "customer_id":[f"c{v}" for v in rng.integers(0,max(20,n//8),n)],
      "merchant_id":[f"m{v}" for v in rng.integers(0,max(8,n//30),n)],
      "device_id":[f"d{v}" for v in rng.integers(0,max(15,n//10),n)],
      "amount":amount,"txn_hour":hour,"is_new_device":new,"merchant_risk":risk,
      "shared_device_degree":degree,"label":y.astype(int)})