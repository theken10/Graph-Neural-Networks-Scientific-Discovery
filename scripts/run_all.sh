#!/usr/bin/env bash
# Full experiment suite. On a free Colab T4 expect several hours; reduce SEEDS/EPOCHS if needed.
set -e
EPOCHS=${EPOCHS:-100}
SEEDS=${SEEDS:-"0 1 2"}
python -m src.training.baselines
for s in $SEEDS; do
  for m in gcn gat gin mpnn; do
    for f in 0.1 0.25 0.5 1.0; do
      python -m src.training.run --model $m --frac $f --seed $s --epochs $EPOCHS
    done
  done
done
python -m src.training.active_learning --model gin --seed 0
python -m src.training.active_learning --model gin --seed 1
python -m src.evaluation.aggregate
echo "Now run: python -m src.explainability.explain --ckpt results/checkpoints/<best>.pt"
