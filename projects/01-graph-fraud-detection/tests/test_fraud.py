import torch
from fraud_demo.data import make_transactions
from fraud_demo.graph import build_graph,transaction_graph_tensors
from fraud_demo.model import GCN

def test_seeded_data_reproducible(): assert make_transactions(80,3).equals(make_transactions(80,3))
def test_graph_has_entity_nodes():
    f=make_transactions(80,3); g=build_graph(f)
    assert g.number_of_nodes()>len(f)
    assert g.nodes["txn_0"]["kind"]=="transaction"
def test_graph_tensor_shapes():
    a,x,y=transaction_graph_tensors(make_transactions(60,2))
    assert a.shape==(60,60) and x.shape==(60,5) and y.shape==(60,)
def test_gcn_output_shape(): assert GCN(5)(torch.randn(8,5),torch.eye(8)).shape==(8,)