# Explainable and Data-Efficient Graph Neural Networks for Molecular Property Prediction

This repository contains a research-code project for predicting the HOMO–LUMO gap of QM9 molecules from molecular graphs.

## Research questions
1. How does model performance change when training data is limited to 10%, 25%, 50%, or 100%?
2. Can uncertainty estimates and graph explanations help analyze molecular-property predictions and guide data selection?

## Methods included
- Baselines: Random Forest and MLP
- Graph neural networks: GCN, GAT, GIN/GINE, and MPNN
- Evaluation: MAE, RMSE, R²
- Uncertainty: Monte-Carlo Dropout
- Explainability: GNNExplainer and Integrated Gradients
- Data selection: random versus uncertainty-guided selection

## Current status — read before using
The supplied project notes state that the pipeline was tested end-to-end on a **synthetic QM9-shaped dataset**. Real QM9 download/processing and full-scale experiments have **not** been run. No scientific results are included. Run a smoke test on the real dataset before starting full experiments.

The hypothesis about uncertainty-guided selection is a question to test, not an established result. Do not claim novelty or report performance numbers until experiments have been run and compared with prior literature.

## Source bundle
The original project archive is intended to be available at:

`source_bundle/Graph-Neural-Networks-Scientific-Discovery.zip`

Download that ZIP from the repository and extract it to obtain the notebooks, source modules, scripts, and report template.

## Suggested first run (Colab GPU recommended)
```bash
pip install -r requirements.txt
python -m src.training.run --model gin --smoke
```

See the included README in the source archive for additional commands and experimental protocol.
