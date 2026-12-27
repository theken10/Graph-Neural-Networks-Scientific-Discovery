"""Hypothesis test: does uncertainty-guided selection of molecules beat random
selection when the labelled budget is small?

Round 0: both strategies start from the SAME random labelled set (init_frac).
Each round: train from scratch -> evaluate on the fixed test set -> add `step_frac`
more molecules, chosen either
   random      : uniformly from the unlabelled pool
   uncertainty : the molecules with the highest MC-Dropout predictive std.
Run:  python -m src.training.active_learning --model gin --seed 0
"""
import argparse, json, math, os
import torch
from torch_geometric.loader import DataLoader
from src.utils import set_seed, get_device
from src.datasets.qm9 import load_qm9, make_splits, target_stats, get_loaders
from src.models.gnn import build_model
from src.training.train import fit
from src.evaluation.metrics import evaluate
from src.evaluation.uncertainty import mc_predict


def validate_args(args, parser):
    """Reject invalid numeric types and configurations before loading QM9."""
    for name in ("pool_size", "epochs", "mc_samples"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int):
            parser.error(f"--{name.replace('_', '-')} must be an integer")
        if value < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")

    for name in ("init_frac", "step_frac", "max_frac"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be a finite number")

    if not 0 < args.init_frac < args.max_frac <= 1:
        parser.error("require 0 < --init-frac < --max-frac <= 1")
    if not 0 < args.step_frac <= 1:
        parser.error("--step-frac must be in (0, 1]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gin", choices=["gcn", "gat", "gin", "mpnn"])
    ap.add_argument("--init-frac", type=float, default=0.05)
    ap.add_argument("--step-frac", type=float, default=0.05)
    ap.add_argument("--max-frac", type=float, default=0.25)
    ap.add_argument("--pool-size", type=int, default=30000, help="unlabelled candidates scored per round")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--mc-samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="data/QM9")
    ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    validate_args(a, ap)

    dev = get_device()
    ds = load_qm9(a.root)
    tr_all, va, te = make_splits(len(ds))
    if a.smoke:
        tr_all, va, te, a.epochs = tr_all[:4000], va[:500], te[:500], 2
    n_all = len(tr_all)
    if n_all == 0:
        ap.error("the training split is empty; check the dataset and split configuration")
    out = {}

    for strategy in ["random", "uncertainty"]:
        set_seed(a.seed)
        g = torch.Generator().manual_seed(a.seed)
        perm = tr_all[torch.randperm(n_all, generator=g)]
        # Keep at least one labelled molecule for very small training pools.
        k0 = min(max(1, int(a.init_frac * n_all)), n_all)
        labelled, pool = perm[:k0], perm[k0:]
        rows = []
        while True:
            mean, std = target_stats(ds, labelled)
            tl, vl, el = get_loaders(ds, labelled, va, te)
            model = build_model(a.model, in_dim=ds.num_node_features, edge_dim=ds.num_edge_features)
            model, _, _ = fit(model, tl, vl, dev, mean, std, a.epochs, verbose=False)
            m = evaluate(model, el, dev, mean, std)
            rows.append({"n_labelled": len(labelled), "frac": len(labelled) / n_all, **m})
            print(f"[{strategy}] n={len(labelled):6d} test MAE {m['mae']:.4f} eV", flush=True)
            if len(labelled) >= a.max_frac * n_all or len(pool) == 0:
                break
            # int(step_frac * n_all) can be zero on small datasets, stalling the loop.
            k = min(max(1, int(a.step_frac * n_all)), len(pool))
            if strategy == "random":
                pick = torch.randperm(len(pool), generator=g)[:k]
            else:
                cand = pool[torch.randperm(len(pool), generator=g)[:a.pool_size]]
                cl = DataLoader(ds[cand], batch_size=256)
                _, sig, _ = mc_predict(model, cl, dev, mean, std, a.mc_samples)
                top = torch.from_numpy(sig).argsort(descending=True)[:k]
                chosen = cand[top]
                mask = ~torch.isin(pool, chosen)
                labelled = torch.cat([labelled, chosen]); pool = pool[mask]
                continue
            labelled = torch.cat([labelled, pool[pick]])
            keep = torch.ones(len(pool), dtype=torch.bool); keep[pick] = False
            pool = pool[keep]
        out[strategy] = rows

    os.makedirs(a.out, exist_ok=True)
    tag = f"active_{a.model}_s{a.seed}" + ("_smoke" if a.smoke else "")
    json.dump(out, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    print("saved", tag)


if __name__ == "__main__":
    main()
