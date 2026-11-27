"""Random Forest and MLP baselines on aggregated molecular features."""
import argparse, json, os
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from src.datasets.qm9 import load_qm9, make_splits, train_subset, graph_level_features, GAP_IDX
from src.evaluation.metrics import regression_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="data/QM9")
    ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    ds = load_qm9(a.root)
    X = graph_level_features(ds)
    y = ds._data.y[:, GAP_IDX].numpy()
    tr, va, te = make_splits(len(ds))
    if a.smoke:
        tr, te = tr[:2000], te[:500]
    os.makedirs(a.out, exist_ok=True)

    for frac in a.fracs:
        idx = train_subset(tr, frac).numpy()
        sc = StandardScaler().fit(X[idx])
        Xtr, Xte = sc.transform(X[idx]), sc.transform(X[te.numpy()])
        models = {
            "rf": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=a.seed),
            "mlp": MLPRegressor(hidden_layer_sizes=(256, 256, 128), early_stopping=True,
                                max_iter=200, random_state=a.seed),
        }
        for name, m in models.items():
            m.fit(Xtr, y[idx])
            r = regression_metrics(m.predict(Xte), y[te.numpy()])
            res = {"model": name, "frac": frac, "seed": a.seed, "n_train": len(idx),
                   "test_mae": r["mae"], "test_rmse": r["rmse"], "test_r2": r["r2"]}
            tag = f"{name}_f{frac}_s{a.seed}" + ("_smoke" if a.smoke else "")
            json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
            print(f"{name:4s} frac {frac:<5} MAE {r['mae']:.4f} RMSE {r['rmse']:.4f} R2 {r['r2']:.4f}")


if __name__ == "__main__":
    main()
