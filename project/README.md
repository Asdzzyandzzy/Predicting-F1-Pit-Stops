# Project Notes

这是项目代码目录。根目录的 `README.md` 面向 GitHub 首页展示；本文件只保留运行说明和模块说明。

## 运行命令

```powershell
cd project
& 'C:\Users\zhouz\AppData\Local\Programs\Python\Python310\python.exe' run_experiment.py --config baseline_lgbm_group
& 'C:\Users\zhouz\AppData\Local\Programs\Python\Python310\python.exe' run_experiment.py --all
```

最终提交文件固定输出到：

```text
outputs/submissions/submission.csv
```

## 模块说明

- `run_experiment.py`：主实验入口，负责读取数据、特征、训练、评估和保存结果。
- `features.py`：特征工程，包括基础业务特征、频率编码、组统计和 OOF target encoding。
- `models.py`：模型训练，支持 LightGBM、XGBoost、CatBoost 和 sklearn sanity check。
- `validation.py`：交叉验证策略，默认优先使用 `Race + Year` 分组验证。
- `submit.py`：提交文件生成和格式检查。
- `utils.py`：日志、随机种子、JSON、提交检查等通用工具。

