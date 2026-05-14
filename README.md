# Predicting F1 Pit Stops

This repository contains my work for Kaggle Playground Series S6E5, **Predicting F1 Pit Stops**. The task is to predict whether a driver will pit on the next lap.

I treated this as a small modeling project rather than a one-shot notebook: set up a repeatable experiment pipeline, compared validation strategies, kept OOF predictions, and used the final script to generate a submission file.

## Result

My current best local validation setup is a `Race + Year` grouped CV. I used this as the main score because rows from the same race are strongly related, and random folds looked too optimistic.

| Item | Value |
| --- | --- |
| Target | `PitNextLap` |
| Metric used locally | ROC AUC |
| Main CV | `GroupKFold` by `Race + Year` |
| Best single-seed OOF AUC | `0.933085` |
| Final submission | average of 5 LightGBM seeds |

Final submission file:

```text
project/outputs/submissions/submission.csv
```

## What I Tried

The strongest setup so far is fairly simple:

- Basic race/lap/tyre features
- Frequency encoding for categorical columns
- LightGBM with stronger regularization
- Five-seed averaging for the final test prediction

I also tried group-level statistics, XGBoost, CatBoost, and OOF target encoding. They did not beat the simpler LightGBM setup under grouped CV. Random `StratifiedKFold` gave a much higher score, but I did not use it for model selection because it likely leaks race-level structure across folds.

## Repository Layout

```text
project/
├── run_experiment.py
├── features.py
├── models.py
├── validation.py
├── submit.py
├── utils.py
├── experiment_log.md
├── best_config.json
└── outputs/submissions/
    ├── submission.csv
    ├── best_submission.csv
    ├── best_multiseed.csv
    └── conservative_submission.csv
```

## Reproduce

Place the competition files in the repository root:

```text
train.csv
test.csv
sample_submission.csv
```

Then run:

```powershell
cd project
& 'C:\Users\zhouz\AppData\Local\Programs\Python\Python310\python.exe' run_experiment.py --config baseline_lgbm_group
```

The scripts copy/read the data, run CV, save OOF files locally, and write the final submission.

## Notes on Data and Artifacts

I did not keep raw Kaggle data, model binaries, or OOF files in normal Git history. They make the repository slow to clone and are easy to regenerate locally. The repo keeps the code, configs, logs, and final submission files.

For large artifacts, see [docs/large_files.md](docs/large_files.md).

