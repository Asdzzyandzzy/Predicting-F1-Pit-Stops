# Large File Guide

GitHub 普通 Git 仓库不适合直接提交模型、OOF、原始数据和完整实验包。这个项目已经配置了 Git LFS，可以在确实需要版本化大文件时使用。

## 方案一：Git LFS

适合：需要和代码一起版本化的大文件，例如固定模型权重、特征缓存、压缩包。

当前已配置为 LFS 的模式：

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

因为 `.gitignore` 默认忽略原始数据和实验产物，如果你确实要把某个大文件上传到 GitHub LFS，需要使用 `-f` 强制添加：

```powershell
git lfs install
git add -f train.csv
git add -f project/outputs/models/best_model.joblib
git commit -m "Add large artifacts with Git LFS"
git push origin main
```

检查是否真的走了 LFS：

```powershell
git lfs ls-files
```

如果能看到文件列表，说明 Git 仓库里保存的是指针，真实文件由 LFS 存储。

## 方案二：GitHub Releases

适合：模型压缩包、OOF 压缩包、完整实验产物包。Release 不会把二进制文件塞进 Git 历史，仓库会更干净。

当前机器没有安装 GitHub CLI `gh`。如果之后安装了，可以这样发 Release：

```powershell
gh release create v0.1-artifacts project_artifacts.zip --title "Experiment artifacts" --notes "Models, OOF and submissions"
```

没有 `gh` 时，也可以在 GitHub 网页仓库里进入 **Releases -> Draft a new release**，手动拖拽上传压缩包。

## 本项目建议

- GitHub 仓库：放代码、README、配置、最终 submission。
- Kaggle 原始数据：从 Kaggle 重新下载，不建议塞进普通 Git 历史。
- 模型和 OOF：如果只是备份，优先用 Release 或网盘；如果需要随代码版本化，再用 Git LFS。

