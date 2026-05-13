import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def set_seed(seed: int) -> None:
    """固定随机种子；这样每轮实验的差异更可能来自特征或参数，而不是随机波动。"""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs(base_dir: str = ".") -> None:
    """创建项目目录；实验会持续产出文件，提前建目录可以让失败点更清晰。"""
    for sub in [
        "data",
        "outputs/submissions",
        "outputs/oof",
        "outputs/models",
        "outputs/logs",
    ]:
        Path(base_dir, sub).mkdir(parents=True, exist_ok=True)


def save_json(obj: dict, path: str) -> None:
    """保存 JSON；集中写入能避免 Windows 路径和中文编码的问题。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str, default=None):
    """读取 JSON；没有历史最佳配置时返回默认值，便于从零启动。"""
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_experiment_log(path: str, record: dict) -> None:
    """追加实验日志；每轮都写复盘，方便判断一个方向是否应该继续。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Experiment ID: {record.get('experiment_id', '')}",
        f"Hypothesis: {record.get('hypothesis', '')}",
        f"Changes: {record.get('changes', '')}",
        f"CV strategy: {record.get('cv_strategy', '')}",
        f"CV score: {record.get('cv_score', '')}",
        f"OOF diagnostics: {record.get('oof_diagnostics', '')}",
        f"LB score if available: {record.get('lb_score', 'N/A')}",
        f"Improved?: {record.get('improved', '')}",
        f"Reason: {record.get('reason', '')}",
        f"Next action: {record.get('next_action', '')}",
        "",
    ]
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))


def describe_data(train: pd.DataFrame, test: pd.DataFrame, sample_submission: pd.DataFrame, target_col: str) -> dict:
    """生成数据概览；先看形状、缺失和基数，能减少后续盲目造特征。"""
    info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "sample_submission_shape": list(sample_submission.shape),
        "columns": list(train.columns),
        "dtypes": {c: str(t) for c, t in train.dtypes.items()},
        "missing_rate_train": train.isna().mean().sort_values(ascending=False).to_dict(),
        "missing_rate_test": test.isna().mean().sort_values(ascending=False).to_dict(),
        "nunique_train": train.nunique(dropna=False).sort_values().to_dict(),
        "target_distribution": train[target_col].value_counts(dropna=False).to_dict(),
        "target_mean": float(train[target_col].mean()),
    }
    return info


def clip_predictions(pred: np.ndarray, task_type: str = "binary") -> np.ndarray:
    """裁剪预测值；二分类提交必须是合法概率，避免极端模型输出造成格式或指标风险。"""
    pred = np.asarray(pred, dtype=float)
    pred = np.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
    if task_type == "binary":
        pred = np.clip(pred, 0.0, 1.0)
    return pred


def check_submission_format(sample_submission: pd.DataFrame, submission: pd.DataFrame, id_col: str, target_col: str) -> None:
    """严格检查提交格式；提交文件必须完全匹配样例的列名、行数和 ID 顺序。"""
    if list(submission.columns) != list(sample_submission.columns):
        raise ValueError(f"提交列名不匹配: {submission.columns.tolist()} vs {sample_submission.columns.tolist()}")
    if len(submission) != len(sample_submission):
        raise ValueError(f"提交行数不匹配: {len(submission)} vs {len(sample_submission)}")
    if not submission[id_col].equals(sample_submission[id_col]):
        raise ValueError("提交 ID 顺序不匹配 sample_submission.csv")
    values = submission[target_col].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("提交预测包含 NaN 或 inf")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("二分类概率必须位于 [0, 1]")

