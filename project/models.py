import os
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss
from xgboost import XGBClassifier


def get_model(model_type: str, params: dict, seed: int, cat_features=None):
    """按名称创建模型；参数集中管理，方便逐轮小步调参。"""
    p = dict(params or {})
    if model_type == "lightgbm":
        defaults = {
            "objective": "binary",
            "n_estimators": 2500,
            "learning_rate": 0.03,
            "num_leaves": 64,
            "max_depth": -1,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_samples": 40,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0,
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        defaults.update(p)
        return LGBMClassifier(**defaults)
    if model_type == "xgboost":
        defaults = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "n_estimators": 1800,
            "learning_rate": 0.035,
            "max_depth": 5,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 10,
            "reg_alpha": 0.05,
            "reg_lambda": 2.0,
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": -1,
        }
        defaults.update(p)
        return XGBClassifier(**defaults)
    if model_type == "catboost":
        defaults = {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "iterations": 2500,
            "learning_rate": 0.035,
            "depth": 7,
            "l2_leaf_reg": 5.0,
            "random_seed": seed,
            "verbose": False,
            "allow_writing_files": False,
        }
        defaults.update(p)
        return CatBoostClassifier(**defaults)
    if model_type == "histgb":
        defaults = {
            "learning_rate": 0.06,
            "max_iter": 700,
            "max_leaf_nodes": 63,
            "l2_regularization": 0.02,
            "random_state": seed,
        }
        defaults.update(p)
        return HistGradientBoostingClassifier(**defaults)
    if model_type == "extratrees":
        defaults = {
            "n_estimators": 500,
            "max_depth": 18,
            "min_samples_leaf": 20,
            "random_state": seed,
            "n_jobs": -1,
        }
        defaults.update(p)
        return ExtraTreesClassifier(**defaults)
    if model_type == "randomforest":
        defaults = {
            "n_estimators": 400,
            "max_depth": 16,
            "min_samples_leaf": 20,
            "random_state": seed,
            "n_jobs": -1,
        }
        defaults.update(p)
        return RandomForestClassifier(**defaults)
    raise ValueError(f"未知模型: {model_type}")


def fit_predict_cv(model_type, params, X, y, X_test, folds, cat_cols, output_dir, experiment_id, seed):
    """训练 OOF 和测试预测；OOF 是后续诊断、融合和防过拟合判断的核心依据。"""
    oof = np.zeros(len(X), dtype=float)
    test_pred = np.zeros(len(X_test), dtype=float)
    fold_scores = []
    fold_losses = []
    models = []
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for fold, (tr_idx, va_idx) in enumerate(folds):
        X_tr, X_va = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        model = get_model(model_type, params, seed + fold, cat_cols)

        if model_type == "catboost":
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cat_cols, use_best_model=True)
        elif model_type in ["lightgbm", "xgboost"]:
            # 这里不强行依赖 early stopping 的版本差异；较小学习率和固定树数让实验更可复现。
            model.fit(X_tr, y_tr)
        else:
            model.fit(X_tr, y_tr)

        va_pred = model.predict_proba(X_va)[:, 1]
        te_pred = model.predict_proba(X_test)[:, 1]
        oof[va_idx] = va_pred
        test_pred += te_pred / len(folds)
        fold_scores.append(roc_auc_score(y_va, va_pred))
        fold_losses.append(log_loss(y_va, np.clip(va_pred, 1e-6, 1 - 1e-6)))
        models.append(model)
        joblib.dump(model, os.path.join(output_dir, f"{experiment_id}_fold{fold}.joblib"))

    diagnostics = {
        "auc": float(roc_auc_score(y, oof)),
        "logloss": float(log_loss(y, np.clip(oof, 1e-6, 1 - 1e-6))),
        "pred_mean": float(oof.mean()),
        "pred_std": float(oof.std()),
        "positive_pred_mean": float(oof[y.values == 1].mean()),
        "negative_pred_mean": float(oof[y.values == 0].mean()),
        "fold_logloss": [float(x) for x in fold_losses],
    }
    return oof, test_pred, fold_scores, diagnostics, models

