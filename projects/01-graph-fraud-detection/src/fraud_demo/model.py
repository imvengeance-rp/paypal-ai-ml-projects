import torch
from torch import nn
class GCN(nn.Module):
    """Two-layer graph convolution using normalized adjacency."""
    def __init__(self,input_dim,hidden_dim=16):
        super().__init__(); self.fc1=nn.Linear(input_dim,hidden_dim); self.fc2=nn.Linear(hidden_dim,1)
    def forward(self,x,adj):
        h=torch.relu(adj@self.fc1(x))
        return self.fc2(adj@h).squeeze(-1)