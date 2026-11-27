"""Synthetic stand-in for PyG's QM9 (same fields/shapes) used to test the pipeline offline.
Target column 4 depends on molecular structure so a working model must be able to learn it."""
import sys, runpy
import torch
from torch_geometric.data import Data, InMemoryDataset

ZS = [1, 6, 7, 8, 9]


class FakeQM9(InMemoryDataset):
    def __init__(self, root=None, transform=None, n=3000, seed=0):
        super().__init__(None, transform)
        g = torch.Generator().manual_seed(seed)
        lst = []
        for _ in range(n):
            na = int(torch.randint(5, 16, (1,), generator=g))
            zi = torch.randint(0, 5, (na,), generator=g)
            z = torch.tensor(ZS)[zi]
            x = torch.zeros(na, 11)
            x[torch.arange(na), zi] = 1
            x[:, 5] = z.float()
            x[:, 6:11] = torch.randint(0, 2, (na, 5), generator=g).float()
            e = [(i, int(torch.randint(0, i, (1,), generator=g))) for i in range(1, na)]
            e += [(int(torch.randint(0, na, (1,), generator=g)), int(torch.randint(0, na, (1,), generator=g))) for _ in range(2)]
            e = [(a, b) for a, b in e if a != b]
            ei = torch.tensor(e + [(b, a) for a, b in e]).t().contiguous()
            bt = torch.randint(0, 4, (len(e),), generator=g)
            ea = torch.nn.functional.one_hot(torch.cat([bt, bt]), 4).float()
            y = torch.randn(1, 19, generator=g) * 0.1
            y[0, 4] = 5 + 0.3 * (z == 6).sum() - 0.4 * (z == 8).sum() + 0.15 * ea[:, 1].sum() \
                      + 0.05 * torch.randn(1, generator=g)
            lst.append(Data(x=x, z=z, pos=torch.randn(na, 3, generator=g), edge_index=ei,
                            edge_attr=ea, y=y))
        self._data, self.slices = self.collate(lst)


def patch():
    import src.datasets.qm9 as q
    q.QM9 = FakeQM9
    q.make_splits.__defaults__ = (42, 2000, 300)  # seed, n_train, n_val on 3000 molecules


def run_module(mod, argv):
    patch()
    sys.argv = [mod] + argv
    runpy.run_module(mod, run_name="__main__")


if __name__ == "__main__":
    run_module(sys.argv[1], sys.argv[2:])
