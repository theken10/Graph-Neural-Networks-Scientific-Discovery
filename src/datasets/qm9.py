"""QM9 loading, fixed splits, nested training subsets, target normalisation."""
import operator

import torch
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader

GAP_IDX = 4  # HOMO-LUMO gap (eV) in PyG's QM9 target ordering


def _validate_target_index(target):
    """Return a Python int for a non-negative integer QM9 target index."""
    if isinstance(target, bool):
        raise ValueError("target must be a non-negative integer")
    try:
        index = operator.index(target)
    except TypeError as exc:
        raise ValueError("target must be a non-negative integer") from exc
    if index < 0:
        raise ValueError("target must be a non-negative integer")
    return index


class SelectTarget:
    """Keep a single regression target as data.y with shape [1, 1]."""

    def __init__(self, idx=GAP_IDX):
        self.idx = _validate_target_index(idx)

    def __call__(self, data):
        data.y = data.y[:, self.idx:self.idx + 1]
        return data


def load_qm9(root="data/QM9", target=GAP_IDX):
    return QM9(root, transform=SelectTarget(target))


def make_splits(n, seed=42, n_train=110_000, n_val=10_000):
    """Fixed split (seed 42) shared by EVERY model so comparisons are fair."""
    if n <= 0:
        raise ValueError("dataset size n must be positive")
    if n_train <= 0 or n_val < 0 or n_train + n_val > n:
        raise ValueError("require n_train > 0, n_val >= 0, and n_train + n_val <= n")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def train_subset(train_idx, frac):
    """Nested subsets: the 10% set is contained in the 25% set, etc."""
    if not 0 < frac <= 1:
        raise ValueError("training fraction must be in the interval (0, 1]")
    if len(train_idx) == 0:
        raise ValueError("train_idx must contain at least one sample")
    k = max(1, int(round(frac * len(train_idx))))
    return train_idx[:k]


def target_stats(ds, idx, target=GAP_IDX):
    if len(idx) == 0:
        raise ValueError("cannot compute target statistics from an empty training subset")
    y = ds._data.y[:, target][idx]
    mean, std = y.mean().item(), y.std().item()
    if not torch.isfinite(torch.tensor(mean)) or not torch.isfinite(torch.tensor(std)):
        raise ValueError("target statistics must be finite")
    if std <= 0:
        raise ValueError("target standard deviation must be positive for normalization")
    return mean, std


def get_loaders(ds, tr, va, te, batch_size=128, num_workers=0):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if len(tr) == 0:
        raise ValueError("training indices must contain at least one sample")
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
