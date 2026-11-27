"""Train one GNN on QM9 (HOMO-LUMO gap).  Example:
    python -m src.training.run --model gin --frac 0.25 --seed 0
    python -m src.training.run --model gcn --smoke        # quick sanity check
"""
import argparse, json, os, time
import torch
from src.utils import set_seed, get_device
from src.datasets.qm9 import (load_qm9, make_splits, train_subset, target_stats,
                              get_loaders, GAP_IDX)
from src.models.gnn import build_model
from src.training.train import fit
from src.evaluation.metrics import evaluate, predict
from src.evaluation.uncertainty import mc_predict, uncertainty_error_correlation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gcn", "gat", "gin", "mpnn"])
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--mc-samples", type=int, default=20)
    ap.add_argument("--root", default="data/QM9")
    ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true", help="tiny run to verify the pipeline")
    a = ap.parse_args()

    set_seed(a.seed)
    dev = get_device()
    ds = load_qm9(a.root)
    tr, va, te = make_splits(len(ds))
    if a.smoke:
        tr, va, te, a.epochs = tr[:2000], va[:500], te[:500], 2
    tr = train_subset(tr, a.frac)
    mean, std = target_stats(ds, tr)
    tl, vl, el = get_loaders(ds, tr, va, te, a.batch_size)

    model = build_model(a.model, in_dim=ds.num_node_features, edge_dim=ds.num_edge_features,
                        hidden=a.hidden, layers=a.layers, dropout=a.dropout)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"{a.model} | params {nparams:,} | train {len(tr)} val {len(va)} test {len(te)} | {dev}")

    t0 = time.time()
    model, hist, best_val = fit(model, tl, vl, dev, mean, std, a.epochs, a.lr, a.patience)
    test = evaluate(model, el, dev, mean, std)

    mu, sig, y = mc_predict(model, el, dev, mean, std, a.mc_samples)
    rho = uncertainty_error_correlation(mu, sig, y)

    tag = f"{a.model}_f{a.frac}_s{a.seed}" + ("_smoke" if a.smoke else "")
    os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)
    torch.save({"state": model.state_dict(), "args": vars(a), "mean": mean, "std": std},
               os.path.join(a.out, "checkpoints", tag + ".pt"))
    res = {"model": a.model, "frac": a.frac, "seed": a.seed, "n_train": len(tr),
           "params": nparams, "best_val_mae": best_val, "test_mae": test["mae"],
           "test_rmse": test["rmse"], "test_r2": test["r2"],
           "mc_unc_error_spearman": rho, "train_seconds": time.time() - t0, "history": hist}
    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"TEST  MAE {test['mae']:.4f} eV | RMSE {test['rmse']:.4f} | R2 {test['r2']:.4f} | "
          f"uncertainty-vs-error Spearman {rho:.3f}")


if __name__ == "__main__":
    main()
