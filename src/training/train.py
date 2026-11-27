"""Shared training loop (L1 loss on standardised target, early stopping on val MAE)."""
import copy
import torch
import torch.nn.functional as F
from src.evaluation.metrics import evaluate


def fit(model, train_loader, val_loader, device, mean, std, epochs=100,
        lr=1e-3, patience=15, verbose=True):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-5)
    best, best_state, bad, hist = float("inf"), None, 0, []

    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for b in train_loader:
            b = b.to(device)
            opt.zero_grad()
            pred = model(b.x, b.edge_index, b.edge_attr, b.batch)
            loss = F.l1_loss(pred, (b.y.view(-1) - mean) / std)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            tot += loss.item() * b.num_graphs
            n += b.num_graphs
        val = evaluate(model, val_loader, device, mean, std)
        sched.step(val["mae"])
        hist.append({"epoch": ep, "train_loss": tot / n, "val_mae": val["mae"]})
        if verbose:
            print(f"ep {ep:3d} | train(L1,norm) {tot/n:.4f} | val MAE {val['mae']:.4f} eV", flush=True)
        if val["mae"] < best:
            best, bad = val["mae"], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist, best
