"""Collect results/*.json -> results/summary.csv + figures (data efficiency, active learning)."""
import glob, json, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(res="results", fig="figures"):
    os.makedirs(fig, exist_ok=True)
    rows = []
    for f in glob.glob(os.path.join(res, "*.json")):
        if os.path.basename(f).startswith("active_") or "_smoke" in f:
            continue
        r = json.load(open(f)); r.pop("history", None); rows.append(r)
    if rows:
        df = pd.DataFrame(rows)
        g = df.groupby(["model", "frac"]).agg(n_train=("n_train", "first"),
                runs=("seed", "count"), mae=("test_mae", "mean"), mae_std=("test_mae", "std"),
                rmse=("test_rmse", "mean"), r2=("test_r2", "mean")).reset_index()
        g.to_csv(os.path.join(res, "summary.csv"), index=False)
        print(g.round(4).to_string(index=False))
        plt.figure(figsize=(6, 4.5))
        for m, d in g.groupby("model"):
            plt.errorbar(d["frac"] * 100, d["mae"], yerr=d["mae_std"].fillna(0), marker="o", label=m.upper())
        plt.xscale("log"); plt.yscale("log"); plt.xlabel("training data (%)"); plt.ylabel("test MAE, HOMO-LUMO gap (eV)")
        plt.legend(); plt.grid(alpha=.3); plt.title("Data efficiency")
        plt.savefig(os.path.join(fig, "data_efficiency.png"), dpi=150, bbox_inches="tight"); plt.close()

    for f in glob.glob(os.path.join(res, "active_*.json")):
        if "_smoke" in f:
            continue
        d = json.load(open(f))
        plt.figure(figsize=(6, 4.5))
        for strat, r in d.items():
            plt.plot([x["frac"] * 100 for x in r], [x["mae"] for x in r], marker="o", label=strat)
        plt.xlabel("labelled data (% of training pool)"); plt.ylabel("test MAE (eV)")
        plt.legend(); plt.grid(alpha=.3); plt.title("Random vs uncertainty-guided selection")
        plt.savefig(os.path.join(fig, os.path.basename(f).replace(".json", ".png")), dpi=150, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    main()
