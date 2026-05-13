# Predicting F1 Pit Stops

这是 Kaggle Playground Series S6E5 的本地实验项目。目标是预测下一圈是否进站，输出 `PitNextLap` 概率。

## 运行方式

```powershell
& 'C:\Users\zhouz\AppData\Local\Programs\Python\Python310\python.exe' run_experiment.py --config baseline_lgbm_group
& 'C:\Users\zhouz\AppData\Local\Programs\Python\Python310\python.exe' run_experiment.py --all
& 'C:\Users\zhouz\AppData\Local\Programs\Python\Python310\python.exe' run_experiment.py --multiseed
```

最终提交文件固定写到：

```text
outputs/submissions/submission.csv
```

## 验证原则

- 默认使用 `Race + Year` 的 GroupKFold，因为同一场比赛内样本具有明显相关性。
- 普通 StratifiedKFold 可作为参考，但若分数明显更高，优先怀疑泄漏或过乐观。
- OOF target encoding 只允许在折内拟合，不能直接用全量目标均值编码验证折。

## 文件说明

- `run_experiment.py`：主入口，负责读取数据、训练、评估和保存结果。
- `features.py`：特征工程，包含频率编码、组统计和 OOF target encoding。
- `models.py`：模型创建与 CV 训练。
- `validation.py`：交叉验证策略。
- `submit.py`：提交文件生成和格式检查。
- `utils.py`：日志、随机种子、JSON 和提交检查工具。

