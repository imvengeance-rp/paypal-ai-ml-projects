from fastapi import FastAPI
from pydantic import BaseModel,Field
import math
app=FastAPI(title="Graph Fraud Demo API")
class Txn(BaseModel):
    amount:float=Field(ge=0); txn_hour:int=Field(ge=0,le=23); is_new_device:int=Field(ge=0,le=1); merchant_risk:float=Field(ge=0,le=1); shared_device_degree:int=Field(ge=0)
@app.get("/health")
def health(): return {"status":"ok","service":"graph-fraud-demo"}
@app.post("/score")
def score(x:Txn):
    z=-4+.0015*x.amount+.9*x.is_new_device+1.1*(x.txn_hour<=4)+1.4*x.merchant_risk+.22*x.shared_device_degree
    return {"risk_score":round(1/(1+math.exp(-z)),6),"model":"demo_heuristic","warning":"Not trained GCN inference or a production decision."}