import numpy as np
import torch


def regression_metrics(pred, y):
    pred, y = np.asarray(pred, dtype=np.float64), np.asarray(y, dtype=np.float64)
    err = pred - y
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    r2 = float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"mae": mae, "rmse": rmse, "r2": r2}


@torch.no_grad()
def predict(model, loader, device, mean, std):
    model.eval()
    ps, ys = [], []
    for b in loader:
        b = b.to(device)
        ps.append(model(b.x, b.edge_index, b.edge_attr, b.batch).cpu())
        ys.append(b.y.view(-1).cpu())
    return (torch.cat(ps) * std + mean).numpy(), torch.cat(ys).numpy()


def evaluate(model, loader, device, mean, std):
    p, y = predict(model, loader, device, mean, std)
    return regression_metrics(p, y)
