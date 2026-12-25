import networkx as nx
import numpy as np
from .data import FEATURES

def build_graph(frame):
    required={"transaction_id","customer_id","merchant_id","device_id",*FEATURES,"label"}
    missing=required-set(frame.columns)
    if missing: raise ValueError(f"missing columns: {sorted(missing)}")
    g=nx.Graph()
    for r in frame.to_dict("records"):
        t=r["transaction_id"]; g.add_node(t,kind="transaction",label=int(r["label"]),features=[float(r[k]) for k in FEATURES])
        for k in ("customer_id","merchant_id","device_id"):
            e=f"{k}:{r[k]}"; g.add_node(e,kind=k); g.add_edge(t,e)
    return g

def transaction_graph_tensors(frame):
    g=build_graph(frame); ids=frame.transaction_id.tolist(); index={v:i for i,v in enumerate(ids)}
    a=np.zeros((len(ids),len(ids)),dtype=np.float32)
    for node,data in g.nodes(data=True):
        if data.get("kind")=="transaction": continue
        ns=[n for n in g.neighbors(node) if n in index]
        for left in ns:
            for right in ns: a[index[left],index[right]]=1
    a+=np.eye(len(ids),dtype=np.float32)
    d=np.maximum(a.sum(1),1)**-.5
    a=d[:,None]*a*d[None,:]
    return a,frame[FEATURES].to_numpy(dtype=np.float32),frame.label.to_numpy(dtype=np.int64)