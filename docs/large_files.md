# Large Files

I keep the GitHub repo focused on code and final lightweight outputs. The raw competition data, model binaries, and OOF files stay local unless I have a specific reason to publish them.

## What stays out of normal Git

- `train.csv`, `test.csv`, `sample_submission.csv`
- `project/data/*.csv`
- `project/outputs/models/`
- `project/outputs/oof/`
- intermediate submission files
- Python cache and local runtime files

This keeps the repository fast to clone and avoids pushing hundreds of megabytes of generated files.

## If I need to upload large files

Git LFS is already configured for common artifact formats:

```text
*.joblib
*.pkl
*.pickle
*.parquet
*.feather
*.onnx
*.zip
*.7z
*.tar.gz
/train.csv
/test.csv
/sample_submission.csv
project/data/*.csv
```

Because most of these paths are ignored, adding one intentionally needs `-f`:

```powershell
git add -f project/outputs/models/best_model.joblib
git commit -m "Add trained model artifact"
git push origin main
```

To check that a file is really tracked through LFS:

```powershell
git lfs ls-files
```

For a one-time bundle of models and OOF files, I would rather use a GitHub Release than commit everything into the repository history.

