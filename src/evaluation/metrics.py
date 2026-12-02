import numpy as np
import torch


def regression_metrics(pred, y):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if pred.size == 0 or y.size == 0:
        raise ValueError("pred and y must contain at least one value")
    if pred.shape != y.shape:
        raise ValueError(f"pred and y must have the same shape; got {pred.shape} and {y.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(y).all():
        raise ValueError("pred and y must contain only finite values")

    err = pred - y
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))
    total = float(np.sum((y - y.mean()) ** 2))
    # R² is undefined for a constant target; return NaN rather than divide by zero.
    r2 = float(1 - np.sum(err ** 2) / total) if total > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2}


@torch.no_grad()
def predict(model, loader, device, mean, std):
    model.eval()
    ps, ys = [], []
    for b in loader:
        b = b.to(device)
        ps.append(model(b.x, b.edge_index, b.edge_attr, b.batch).cpu())
        ys.append(b.y.view(-1).cpu())
    if not ps:
        raise ValueError("cannot evaluate an empty data loader")
    return (torch.cat(ps) * std + mean).numpy(), torch.cat(ys).numpy()


def evaluate(model, loader, device, mean, std):
    p, y = predict(model, loader, device, mean, std)
    return regression_metrics(p, y)
