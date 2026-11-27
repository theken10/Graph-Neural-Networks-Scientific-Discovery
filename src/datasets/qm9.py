"""QM9 loading, fixed splits, nested training subsets, target normalisation."""
import torch
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader

GAP_IDX = 4  # HOMO-LUMO gap (eV) in PyG's QM9 target ordering


class SelectTarget:
    """Keep a single regression target as data.y with shape [1, 1]."""

    def __init__(self, idx=GAP_IDX):
        self.idx = idx

    def __call__(self, data):
        data.y = data.y[:, self.idx:self.idx + 1]
        return data


def load_qm9(root="data/QM9", target=GAP_IDX):
    return QM9(root, transform=SelectTarget(target))


def make_splits(n, seed=42, n_train=110_000, n_val=10_000):
    """Fixed split (seed 42) shared by EVERY model so comparisons are fair."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def train_subset(train_idx, frac):
    """Nested subsets: the 10% set is contained in the 25% set, etc."""
    k = max(1, int(round(frac * len(train_idx))))
    return train_idx[:k]


def target_stats(ds, idx, target=GAP_IDX):
    y = ds._data.y[:, target][idx]
    return y.mean().item(), y.std().item()


def get_loaders(ds, tr, va, te, batch_size=128, num_workers=0):
    mk = lambda i, sh: DataLoader(ds[i], batch_size=batch_size, shuffle=sh, num_workers=num_workers)
    return mk(tr, True), mk(va, False), mk(te, False)


def graph_level_features(ds):
    """Fast per-molecule aggregate features for the RF / MLP baselines:
    sum of node features (atom-type counts, aromatic, hybridisation, #H ...),
    sum of bond-type counts, number of atoms and bonds."""
    d, s = ds._data, ds.slices
    n_nodes = s["x"][1:] - s["x"][:-1]
    n_edges = s["edge_index"][1:] - s["edge_index"][:-1]
    N = len(n_nodes)
    gn = torch.repeat_interleave(torch.arange(N), n_nodes)
    ge = torch.repeat_interleave(torch.arange(N), n_edges)
    xs = torch.zeros(N, d.x.size(1)).index_add_(0, gn, d.x.float())
    es = torch.zeros(N, d.edge_attr.size(1)).index_add_(0, ge, d.edge_attr.float())
    feats = torch.cat([xs, es, n_nodes[:, None].float(), n_edges[:, None].float()], 1)
    return feats.numpy()
