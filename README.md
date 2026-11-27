# Explainable and Data-Efficient Graph Neural Networks for Molecular Property Prediction

Predict the **HOMO-LUMO gap** of molecules in **QM9** (~130k molecules) from their molecular graphs
(atoms = nodes, bonds = edges), compare **GCN / GAT / GIN(E) / MPNN** against **RF / MLP** baselines,
and study two research questions:

1. **Data efficiency** - accuracy with 10 / 25 / 50 / 100 % of the training data.
2. **Explainability + uncertainty** - which atoms/bonds drive a prediction (GNNExplainer, Integrated Gradients)
   and whether **Monte-Carlo-Dropout uncertainty** can guide which molecules to label next.

> **Hypothesis (to be tested, not assumed):** uncertainty-guided selection of molecules improves learning
> efficiency over random selection when labelled data is limited.

## Status
Pipeline verified end-to-end (all 4 GNNs, baselines, MC-Dropout, active learning, aggregation, GNNExplainer,
Integrated Gradients) on a **synthetic QM9-shaped dataset** (`tests/fake_qm9.py`, torch 2.15 / PyG 2.8.1, CPU).
The **real QM9 download/processing and full-scale training have NOT been run** by the author of this code.
Run `python -m src.training.run --model gin --smoke` first on real data.
Offline check without QM9: `python -m tests.fake_qm9 src.training.run --model gin --epochs 4 --frac 0.25 --out /tmp/res`.
**No results are included** - run the experiments to get them, and fill in
`research_report/report.md`. Do not claim novelty before comparing with the literature (active learning for
molecular GNNs and MC-Dropout / ensembles on QM9 already exist).

## Setup (Colab GPU recommended)
```bash
pip install -r requirements.txt        # torch_geometric may need the wheels matching your torch version
python -m src.training.run --model gin --smoke      # 2-epoch sanity check (downloads QM9 ~ 100 MB)
```

## Run
```bash
python -m src.training.baselines                                  # RF + MLP
python -m src.training.run --model gcn --frac 0.1 --seed 0        # one GNN run (gcn|gat|gin|mpnn)
python -m src.training.active_learning --model gin --seed 0       # random vs uncertainty-guided
python -m src.evaluation.aggregate                                # results/summary.csv + figures/
python -m src.explainability.explain --ckpt results/checkpoints/gin_f1.0_s0.pt --method gnnexplainer --n 5
bash scripts/run_all.sh                                           # everything (EPOCHS / SEEDS env vars)
```

## Protocol (fair comparison)
- Fixed random split (seed 42): 110,000 train / 10,000 val / remainder (~10.8k) test, same for all models.
- Data-efficiency subsets are nested prefixes of the training split.
- Target standardised with training-set statistics; L1 loss; Adam + ReduceLROnPlateau; early stopping on val MAE.
- Metrics (eV): MAE, RMSE, R^2 on the test set; mean +- std over seeds.
- Model selection is by validation MAE only.

## Design notes / honest caveats
- Models use 2-D topology (atom + bond features) only; 3-D coordinates are used only for plotting. Expect
  MAE well above 3-D models such as SchNet/DimeNet++.
- GCN ignores bond types (GCNConv has no edge features); GAT/GINE/MPNN use them.
- MC-Dropout uncertainty is approximate; the script reports the Spearman correlation between predicted
  uncertainty and absolute error so you can check whether it is informative.
- PyG's `QM9` target index 4 = gap in eV.

## Structure
```
src/datasets      QM9 loading, splits, graph-level features
src/models        MolGNN (GCN, GAT, GIN, MPNN)
src/training      train loop, run.py, baselines.py, active_learning.py
src/evaluation    metrics, MC-Dropout, aggregation
src/explainability GNNExplainer / Integrated Gradients + plots
notebooks/        01-08 walkthrough notebooks
```

## References
Gilmer et al. 2017 *Neural Message Passing for Quantum Chemistry*; Wu et al. 2018 *MoleculeNet*;
Xu et al. 2019 *How Powerful are GNNs?*; Ying et al. 2019 *GNNExplainer*; Gal & Ghahramani 2016 *Dropout as a
Bayesian Approximation*; Ramakrishnan et al. 2014 *QM9*.
