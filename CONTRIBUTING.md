# Contributing

Thanks for helping improve this molecular graph-learning research pipeline.

## Development setup

Use Python 3.11 or newer. Install PyTorch using the build appropriate for your
CPU or CUDA environment, then install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch Geometric may require installation steps that match your installed
PyTorch and CUDA versions. Follow the official installation instructions if
the default package installation does not provide compatible wheels.

## Run the unit tests

From the repository root:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The unit tests cover regression metric edge cases, deterministic QM9 splits,
nested training subsets, and active-learning CLI argument validation.

## Run an offline smoke test

The synthetic dataset helper can exercise the training pipeline without
downloading the real QM9 dataset:

```bash
python -m tests.fake_qm9 src.training.run --model gin --epochs 4 --frac 0.25 --out /tmp/res
```

This is a pipeline smoke test only. It is not a substitute for training and
evaluating on the real QM9 dataset.

## Research integrity

- Keep generated datasets, model checkpoints, and large result files out of Git.
- Record seeds, dataset splits, model settings, and software versions for experiments.
- Do not report synthetic smoke-test metrics as real QM9 results.
- Do not claim an experiment or ablation is complete until it has actually run.
- Keep test-set data separate from model selection and hyperparameter tuning.

## Continuous integration

GitHub Actions runs the unit-test suite on pushes and pull requests targeting
`main`. Check the workflow result before merging changes.
