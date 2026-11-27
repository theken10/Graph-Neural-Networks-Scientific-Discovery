"""Monte-Carlo Dropout uncertainty (Gal & Ghahramani, 2016)."""
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr


def enable_dropout(model):
    model.eval()  # BatchNorm stays in eval mode
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def mc_predict(model, loader, device, mean, std, T=20):
    """Returns predictive mean, predictive std (both in eV) and true targets."""
    enable_dropout(model)
    runs, ys = [], None
    for _ in range(T):
        ps, yy = [], []
        for b in loader:
            b = b.to(device)
            ps.append(model(b.x, b.edge_index, b.edge_attr, b.batch).cpu())
            yy.append(b.y.view(-1).cpu())
        runs.append(torch.cat(ps) * std + mean)
        ys = torch.cat(yy)
    runs = torch.stack(runs)
    model.eval()
    return runs.mean(0).numpy(), runs.std(0).numpy(), ys.numpy()


def uncertainty_error_correlation(mu, sigma, y):
    """Spearman correlation between predicted uncertainty and |error|.
    High positive value = uncertainty is informative."""
    rho, _ = spearmanr(sigma, np.abs(mu - y))
    return float(rho)
