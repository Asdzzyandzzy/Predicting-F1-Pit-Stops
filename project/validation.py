import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, KFold


def make_groups(df: pd.DataFrame, group_cols=None) -> pd.Series:
    """构造分组键；F1 同一 Race/Year 内样本高度相关，分组能更保守地估计泛化。"""
    if group_cols is None:
        group_cols = ["Race", "Year"]
    existing = [c for c in group_cols if c in df.columns]
    if not existing:
        return pd.Series(np.arange(len(df)), index=df.index)
    return df[existing].astype(str).agg("_".join, axis=1)


def get_cv(df: pd.DataFrame, y: pd.Series, strategy: str, n_splits: int, seed: int):
    """返回交叉验证切分；集中管理便于比较泄漏风险不同的验证体系。"""
    if strategy == "stratified":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(df, y))
    if strategy == "kfold":
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(df, y))
    if strategy == "group_race_year":
        groups = make_groups(df, ["Race", "Year"])
        n_groups = groups.nunique()
        n_splits = min(n_splits, n_groups)
        splitter = GroupKFold(n_splits=n_splits)
        return list(splitter.split(df, y, groups))
    if strategy == "time_year_holdout":
        years = sorted(df["Year"].unique())
        folds = []
        for year in years[-min(2, len(years)):]:
            valid_idx = df.index[df["Year"] == year].to_numpy()
            train_idx = df.index[df["Year"] != year].to_numpy()
            if len(valid_idx) and len(train_idx):
                folds.append((train_idx, valid_idx))
        return folds
    raise ValueError(f"未知 CV 策略: {strategy}")


def summarize_folds(scores):
    """汇总折分数；标准差变大通常意味着方案对 race/session 分布不够稳。"""
    scores = np.asarray(scores, dtype=float)
    return {
        "fold_scores": [float(x) for x in scores],
        "mean": float(scores.mean()),
        "std": float(scores.std()),
    }

