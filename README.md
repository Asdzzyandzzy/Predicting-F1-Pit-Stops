# Predicting F1 Pit Stops

Kaggle Playground Series S6E5 - Predicting F1 Pit Stops 的本地实验项目。项目目标是预测下一圈是否进站，并生成可直接上传 Kaggle 的 `submission.csv`。

## 当前结果

- 任务类型：二分类
- 目标列：`PitNextLap`
- 最终验证策略：`Race + Year` 的 `GroupKFold`
- 最佳单 seed OOF AUC：`0.933085`
- 最终提交：五个 LightGBM seed 的测试预测平均
- 最终文件：`project/outputs/submissions/submission.csv`

普通 `StratifiedKFold` 的分数明显更高，但它会把同一比赛中的相似样本混到训练和验证两边，因此这里只把它作为过乐观诊断，不用于最终模型选择。

## 项目结构

```text
project/
├── best_config.json
├── experiment_log.md
├── features.py
├── models.py
├── README.md
├── run_experiment.py
├── submit.py
├── utils.py
├── validation.py
└── outputs/
    └── submissions/
        ├── submission.csv
        ├── best_submission.csv
        ├── best_multiseed.csv
        └── conservative_submission.csv
```

## 本地运行

先把 Kaggle 下载的 `train.csv`、`test.csv`、`sample_submission.csv` 放在仓库根目录，或者复制到 `project/data/`。

```powershell
cd project
& 'C:\Users\zhouz\AppData\Local\Programs\Python\Python310\python.exe' run_experiment.py --config baseline_lgbm_group
```

运行完成后会生成：

```text
project/outputs/submissions/submission.csv
```

## 为什么不直接提交大文件

GitHub 普通 Git 仓库适合放代码、配置、日志摘要和最终小型产物，不适合放大量模型、OOF、原始数据和中间提交文件。这些文件会让 clone/push 变慢，也容易触发 GitHub 的大文件限制。

本仓库已通过 `.gitignore` 忽略：

- Python 缓存
- 本地运行时下载
- 重复的 `project/data/*.csv`
- 模型文件
- OOF 文件
- 历史实验 submission

保留在 GitHub 上的提交文件只有最终版本，方便直接查看和下载。

## 大文件上传建议

如果一定要把大文件放到 GitHub，优先级建议如下：

1. **GitHub Releases**：适合模型文件、OOF、完整实验包、数据压缩包。不会污染 Git 历史，下载也直观。
2. **Git LFS**：适合需要和代码一起版本化的大文件，例如固定模型权重或较大的特征文件。
3. **外部数据源**：Kaggle Dataset、Google Drive、OneDrive、Hugging Face Dataset 更适合竞赛原始数据和多轮实验产物。

对这个项目来说，我建议：代码和最终 submission 放 GitHub；原始数据从 Kaggle 获取；模型和 OOF 如果要共享，用 GitHub Release 或 Kaggle Dataset。

更具体的命令见 [docs/large_files.md](docs/large_files.md)。
