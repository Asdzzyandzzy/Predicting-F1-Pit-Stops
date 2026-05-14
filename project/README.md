# Project Notes

This folder contains the actual experiment code. I kept the scripts split by responsibility so I can rerun or change one part without turning everything into a notebook.

## Main files

- `run_experiment.py`: experiment entry point. Reads data, builds features, trains folds, writes OOF and submission files.
- `features.py`: feature engineering. Most features are based on lap position, tyre life, race progress, and categorical frequency.
- `models.py`: model wrappers for LightGBM, XGBoost, CatBoost, and sklearn checks.
- `validation.py`: CV logic. The main split is `Race + Year` grouped CV.
- `submit.py`: final submission writer and format checker.
- `utils.py`: small helpers for logging, JSON, seeds, and submission validation.

## Current best run

The current best config is stored in:

```text
best_config.json
```

The final file to submit is:

```text
outputs/submissions/submission.csv
```

## Running

```powershell
cd project
& 'C:\Users\zhouz\AppData\Local\Programs\Python\Python310\python.exe' run_experiment.py --config baseline_lgbm_group
```

The full experiment history is in:

```text
experiment_log.md
```

