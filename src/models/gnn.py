"""GCN / GAT / GIN / MPNN for molecular graph regression (PyTorch Geometric).

Edge (bond) features: GAT (edge_dim), GIN (GINEConv) and MPNN (NNConv) use bond
types. Plain GCN does not use them (GCNConv has no edge-feature support) - this
is a documented property of the baseline.
Dropout layers are real nn.Dropout modules so Monte-Carlo Dropout works.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GCNConv, GATConv, GINEConv, NNConv,
                                global_add_pool, global_mean_pool)


class MolGNN(nn.Module):
    def __init__(self, kind="gcn", in_dim=11, edge_dim=4, hidden=128,
                 layers=4, dropout=0.1, heads=4):
        super().__init__()
        assert kind in {"gcn", "gat", "gin", "mpnn"}
        self.kind, self.layers = kind, layers
        self.embed = nn.Linear(in_dim, hidden)
        self.drop = nn.Dropout(dropout)

        if kind == "mpnn":
            enet = nn.Sequential(nn.Linear(edge_dim, 128), nn.ReLU(),
                                 nn.Linear(128, hidden * hidden))
            self.conv = NNConv(hidden, hidden, enet, aggr="mean")
            self.gru = nn.GRU(hidden, hidden)
        else:
            self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
            for _ in range(layers):
                if kind == "gcn":
                    c = GCNConv(hidden, hidden)
                elif kind == "gat":
                    c = GATConv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim)
                else:  # gin
                    mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                        nn.Linear(hidden, hidden))
                    c = GINEConv(mlp, train_eps=True, edge_dim=edge_dim)
                self.convs.append(c)
                self.norms.append(nn.BatchNorm1d(hidden))

        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = F.relu(self.embed(x))

        if self.kind == "mpnn":
            hid = h.unsqueeze(0)
            for _ in range(self.layers):
                m = self.drop(F.relu(self.conv(h, edge_index, edge_attr)))
                h, hid = self.gru(m.unsqueeze(0), hid)
                h = h.squeeze(0)
        else:
            for conv, norm in zip(self.convs, self.norms):
                if self.kind == "gcn":
                    out = conv(h, edge_index)
                else:
                    out = conv(h, edge_index, edge_attr)
                out = self.drop(F.relu(norm(out)))
                h = h + out  # residual connection

        g = torch.cat([global_mean_pool(h, batch), global_add_pool(h, batch)], dim=1)
        return self.head(g).squeeze(-1)


def build_model(kind, **kw):
    return MolGNN(kind, **kw)
