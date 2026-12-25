import torch
from torch import nn

class GCN(nn.Module):
    """Residual two-layer GCN retaining transaction-level feature signal."""
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.skip = nn.Linear(input_dim, 1)

    def forward(self, x, adj):
        local = torch.relu(self.fc1(x))
        neighborhood = torch.relu(adj @ local)
        h = local + neighborhood
        graph_logits = self.fc2(adj @ h).squeeze(-1)
        return graph_logits + self.skip(x).squeeze(-1)
