import numpy as np
import pandas as pd


CATEGORICAL_COLS = ["Driver", "Compound", "Race"]
TARGET_COL = "PitNextLap"
ID_COL = "id"


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """基础特征强调轮胎、圈数和比赛进程；这些变量符合进站决策的业务逻辑。"""
    out = df.copy()
    eps = 1e-6
    out["lap_remaining_frac"] = 1.0 - out["RaceProgress"]
    out["tyre_life_ratio"] = out["TyreLife"] / (out["LapNumber"] + eps)
    out["stint_progress"] = out["TyreLife"] / (out["TyreLife"] + out["lap_remaining_frac"] * 100.0 + eps)
    out["abs_position_change"] = out["Position_Change"].abs()
    out["is_position_gained"] = (out["Position_Change"] < 0).astype(int)
    out["is_position_lost"] = (out["Position_Change"] > 0).astype(int)
    out["is_old_tyre"] = (out["TyreLife"] >= out["TyreLife"].median()).astype(int)
    out["lap_x_tyre_life"] = out["LapNumber"] * out["TyreLife"]
    out["degradation_per_tyre_lap"] = out["Cumulative_Degradation"] / (out["TyreLife"] + eps)
    out["lap_delta_per_tyre_lap"] = out["LapTime_Delta"] / (out["TyreLife"] + eps)
    out["position_x_progress"] = out["Position"] * out["RaceProgress"]
    return out


def add_frequency_features(train: pd.DataFrame, test: pd.DataFrame, cols=None):
    """频率编码使用 train+test 的边际分布；它不使用目标，所以通常是低泄漏风险特征。"""
    if cols is None:
        cols = CATEGORICAL_COLS + ["Year", "Stint", "Position"]
    train_out, test_out = train.copy(), test.copy()
    all_df = pd.concat([train_out[cols], test_out[cols]], axis=0, ignore_index=True)
    for col in cols:
        freq = all_df[col].value_counts(normalize=True, dropna=False)
        train_out[f"{col}_freq"] = train_out[col].map(freq).astype(float)
        test_out[f"{col}_freq"] = test_out[col].map(freq).astype(float)
    return train_out, test_out


def add_safe_group_stats(train: pd.DataFrame, test: pd.DataFrame, cols=None):
    """只用非目标统计描述组内环境；例如某条赛道平均轮胎寿命，能表达赛事风格但不直接偷看答案。"""
    if cols is None:
        cols = ["Driver", "Compound", "Race", ["Race", "Compound"], ["Driver", "Compound"]]
    numeric = ["LapNumber", "TyreLife", "Position", "LapTime (s)", "LapTime_Delta", "Cumulative_Degradation"]
    train_out, test_out = train.copy(), test.copy()
    all_df = pd.concat([train_out.drop(columns=[TARGET_COL], errors="ignore"), test_out], axis=0, ignore_index=True)
    for group in cols:
        group_cols = group if isinstance(group, list) else [group]
        name = "_x_".join(group_cols)
        stats = all_df.groupby(group_cols, dropna=False)[numeric].agg(["mean", "std"])
        stats.columns = [f"{name}_{c}_{s}" for c, s in stats.columns]
        stats = stats.reset_index()
        train_out = train_out.merge(stats, on=group_cols, how="left")
        test_out = test_out.merge(stats, on=group_cols, how="left")
    return train_out, test_out


def add_oof_target_encoding(train: pd.DataFrame, test: pd.DataFrame, y: pd.Series, folds, cols=None, smoothing=20.0):
    """OOF target encoding 只在每折训练部分拟合；这样能利用类别历史倾向，同时避免验证折泄漏。"""
    if cols is None:
        cols = ["Driver", "Compound", "Race", ["Race", "Compound"], ["Driver", "Compound"]]
    train_out, test_out = train.copy(), test.copy()
    global_mean = float(y.mean())
    for group in cols:
        group_cols = group if isinstance(group, list) else [group]
        name = "_x_".join(group_cols)
        te_col = f"{name}_target_oof"
        train_out[te_col] = np.nan
        test_values = np.zeros(len(test_out), dtype=float)
        for tr_idx, va_idx in folds:
            fit_df = train_out.iloc[tr_idx][group_cols].copy()
            fit_df[TARGET_COL] = y.iloc[tr_idx].values
            agg = fit_df.groupby(group_cols, dropna=False)[TARGET_COL].agg(["mean", "count"]).reset_index()
            agg[te_col] = (agg["mean"] * agg["count"] + global_mean * smoothing) / (agg["count"] + smoothing)
            mapped = train_out.iloc[va_idx][group_cols].merge(agg[group_cols + [te_col]], on=group_cols, how="left")[te_col]
            train_out.loc[train_out.index[va_idx], te_col] = mapped.fillna(global_mean).values
        full_df = train_out[group_cols].copy()
        full_df[TARGET_COL] = y.values
        agg = full_df.groupby(group_cols, dropna=False)[TARGET_COL].agg(["mean", "count"]).reset_index()
        agg[te_col] = (agg["mean"] * agg["count"] + global_mean * smoothing) / (agg["count"] + smoothing)
        test_values = test_out[group_cols].merge(agg[group_cols + [te_col]], on=group_cols, how="left")[te_col]
        test_out[te_col] = test_values.fillna(global_mean).values
    return train_out, test_out


def make_features(train: pd.DataFrame, test: pd.DataFrame, config: dict, folds=None):
    """按配置生成特征；每次只打开少量开关，便于知道提升来自哪里。"""
    train_fe = add_basic_features(train)
    test_fe = add_basic_features(test)
    train_fe, test_fe = add_frequency_features(train_fe, test_fe)
    if config.get("use_group_stats", False):
        train_fe, test_fe = add_safe_group_stats(train_fe, test_fe)
    if config.get("use_target_encoding", False):
        if folds is None:
            raise ValueError("使用 target encoding 时必须传入 OOF folds，避免泄漏")
        train_fe, test_fe = add_oof_target_encoding(train_fe, test_fe, train[TARGET_COL], folds)

    drop_cols = [ID_COL, TARGET_COL]
    feature_cols = [c for c in train_fe.columns if c not in drop_cols]
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]
    return train_fe, test_fe, feature_cols, cat_cols

