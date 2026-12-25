import argparse,json
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .data import make_transactions
from .graph import transaction_graph_tensors
from .model import GCN

def score(y,p):
    pred=(p>=.5).astype(int)
    return {k:round(float(fn(y,pred)),4) for k,fn in [("accuracy",accuracy_score),("precision",lambda a,b:precision_score(a,b,zero_division=0)),("recall",lambda a,b:recall_score(a,b,zero_division=0)),("f1",lambda a,b:f1_score(a,b,zero_division=0))]} | {"average_precision":round(float(average_precision_score(y,p)),4)}

def run(samples=2000,epochs=40,seed=17):
    np.random.seed(seed); torch.manual_seed(seed)
    f=make_transactions(samples,seed); adj,x,y=transaction_graph_tensors(f)
    tr,te=train_test_split(np.arange(samples),test_size=.25,random_state=seed,stratify=y)
    scaler=StandardScaler().fit(x[tr]); x=scaler.transform(x).astype("float32")
    base=LogisticRegression(max_iter=500,class_weight="balanced").fit(x[tr],y[tr])
    xt=torch.tensor(x); at=torch.tensor(adj); yt=torch.tensor(y,dtype=torch.float32)
    model=GCN(x.shape[1]); pos=max(int(y[tr].sum()),1); neg=max(len(tr)-pos,1)
    opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=1e-4)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg/pos))
    mask=torch.zeros(samples,dtype=torch.bool); mask[tr]=True
    for _ in range(epochs):
        model.train(); opt.zero_grad(); loss=loss_fn(model(xt,at)[mask],yt[mask]); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): gp=torch.sigmoid(model(xt,at)[te]).numpy()
    bp=base.predict_proba(x[te])[:,1]
    return {"samples":samples,"positive_rate":round(float(y.mean()),4),"baseline":score(y[te],bp),"gcn":score(y[te],gp),"note":"Synthetic-data metrics only; not production evidence."}

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--samples",type=int,default=2000); p.add_argument("--epochs",type=int,default=40); p.add_argument("--seed",type=int,default=17); a=p.parse_args()
    print(json.dumps(run(a.samples,a.epochs,a.seed),indent=2))