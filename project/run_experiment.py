import argparse
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import ID_COL, TARGET_COL, make_features
from models import fit_predict_cv
from submit import write_submission_from_array
from utils import append_experiment_log, describe_data, ensure_dirs, load_json, save_json, set_seed
from validation import get_cv, summarize_folds


BASE_CONFIGS = {
    "baseline_lgbm_group": {
        "hypothesis": "LightGBM 加基础进站业务特征，在 Race+Year 分组 CV 下建立可靠 baseline。",
        "model_type": "lightgbm",
        "seed": 42,
        "cv_strategy": "group_race_year",
        "n_splits": 5,
        "feature_version": "basic_freq_v1",
        "use_group_stats": False,
        "use_target_encoding": False,
        "high_risk_features": False,
        "params": {
            "n_estimators": 900,
            "learning_rate": 0.045,
            "num_leaves": 48,
            "min_child_samples": 60,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 3.0,
        },
    },
    "lgbm_group_stats": {
        "hypothesis": "加入非目标 group stats，让模型理解车手、赛道、轮胎组合的典型环境差异。",
        "model_type": "lightgbm",
        "seed": 42,
        "cv_strategy": "group_race_year",
        "n_splits": 5,
        "feature_version": "basic_freq_groupstats_v1",
        "use_group_stats": True,
        "use_target_encoding": False,
        "high_risk_features": False,
        "params": {
            "n_estimators": 1000,
            "learning_rate": 0.04,
            "num_leaves": 64,
            "min_child_samples": 50,
            "subsample": 0.9,
            "colsample_bytree": 0.85,
            "reg_lambda": 4.0,
        },
    },
    "xgb_group_stats": {
        "hypothesis": "用 XGBoost 验证树模型差异；如果 OOF 误差互补，后续可做融合。",
        "model_type": "xgboost",
        "seed": 42,
        "cv_strategy": "group_race_year",
        "n_splits": 5,
        "feature_version": "basic_freq_groupstats_v1",
        "use_group_stats": True,
        "use_target_encoding": False,
        "high_risk_features": False,
        "params": {
            "n_estimators": 800,
            "learning_rate": 0.04,
            "max_depth": 5,
            "min_child_weight": 12,
            "subsample": 0.9,
            "colsample_bytree": 0.85,
            "reg_lambda": 3.0,
        },
    },
    "catboost_te": {
        "hypothesis": "CatBoost 加 OOF target encoding 捕捉类别历史进站倾向，并用分组 CV 做泄漏保护。",
        "model_type": "catboost",
        "seed": 42,
        "cv_strategy": "group_race_year",
        "n_splits": 5,
        "feature_version": "basic_freq_groupstats_oofte_v1",
        "use_group_stats": True,
        "use_target_encoding": True,
        "high_risk_features": True,
        "params": {
            "iterations": 900,
            "learning_rate": 0.045,
            "depth": 6,
            "l2_leaf_reg": 6.0,
        },
    },
    "extratrees_sanity": {
        "hypothesis": "ExtraTrees 作为 sanity check；如果远低于 GBDT，说明非线性 boosting 是主要收益来源。",
        "model_type": "extratrees",
        "seed": 42,
        "cv_strategy": "group_race_year",
        "n_splits": 5,
        "feature_version": "basic_freq_groupstats_v1",
        "use_group_stats": True,
        "use_target_encoding": False,
        "high_risk_features": False,
        "params": {
            "n_estimators": 350,
            "max_depth": 18,
            "min_samples_leaf": 30,
        },
    },
}


def encode_for_model(train_fe, test_fe, feature_cols, cat_cols, model_type):
    """把类别列转成模型能稳定消费的形式；CatBoost 保留字符串，其他模型使用联合编码避免 test 新类别报错。"""
    X = train_fe[feature_cols].copy()
    X_test = test_fe[feature_cols].copy()
    if model_type == "catboost":
        for col in cat_cols:
            X[col] = X[col].astype(str)
            X_test[col] = X_test[col].astype(str)
        return X, X_test, cat_cols
    for col in cat_cols:
        both = pd.concat([X[col], X_test[col]], ignore_index=True).astype(str)
        codes, uniques = pd.factorize(both, sort=True)
        X[col] = codes[: len(X)]
        X_test[col] = codes[len(X) :]
    for col in X.columns:
        if X[col].dtype == "object":
            both = pd.concat([X[col], X_test[col]], ignore_index=True).astype(str)
            codes, _ = pd.factorize(both, sort=True)
            X[col] = codes[: len(X)]
            X_test[col] = codes[len(X) :]
    X = X.replace([np.inf, -np.inf], np.nan).fillna(-999)
    X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(-999)
    return X, X_test, []


def run_one(config_name, config, data_dir="data"):
    """执行单轮实验；每轮只围绕一个假设变化，便于复盘成败原因。"""
    set_seed(config["seed"])
    ensure_dirs(".")
    train = pd.read_csv(Path(data_dir, "train.csv"))
    test = pd.read_csv(Path(data_dir, "test.csv"))
    sample = pd.read_csv(Path(data_dir, "sample_submission.csv"))
    y = train[TARGET_COL].astype(int)

    data_info = describe_data(train, test, sample, TARGET_COL)
    save_json(data_info, "outputs/logs/data_overview.json")

    folds = get_cv(train, y, config["cv_strategy"], config["n_splits"], config["seed"])
    train_fe, test_fe, feature_cols, cat_cols = make_features(train, test, config, folds=folds)
    X, X_test, cat_cols_model = encode_for_model(train_fe, test_fe, feature_cols, cat_cols, config["model_type"])

    experiment_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{config_name}"
    print(f"开始实验: {experiment_id}")
    print(f"模型: {config['model_type']} | CV: {config['cv_strategy']} | 特征数: {len(feature_cols)}")

    oof, test_pred, fold_scores, diagnostics, _ = fit_predict_cv(
        config["model_type"],
        config.get("params", {}),
        X,
        y,
        X_test,
        folds,
        cat_cols_model,
        "outputs/models",
        experiment_id,
        config["seed"],
    )

    fold_summary = summarize_folds(fold_scores)
    cv_score = float(roc_auc_score(y, oof))
    oof_path = f"outputs/oof/{experiment_id}_oof.csv"
    pred_path = f"outputs/submissions/{experiment_id}_submission.csv"
    pd.DataFrame({ID_COL: train[ID_COL], TARGET_COL: y, "pred": oof}).to_csv(oof_path, index=False)
    sub = write_submission_from_array(Path(data_dir, "sample_submission.csv"), test_pred, pred_path, ID_COL, TARGET_COL)

    best_config = load_json("best_config.json", default={})
    best_score = best_config.get("cv_score", -1)
    # 普通随机 CV 在同一 race/session 内会混入相似样本，只作为诊断，不参与最终最佳模型选择。
    eligible_for_best = config["cv_strategy"] == "group_race_year"
    improved = eligible_for_best and cv_score > best_score
    if improved:
        shutil.copyfile(pred_path, "outputs/submissions/best_submission.csv")
        shutil.copyfile(pred_path, "outputs/submissions/submission.csv")
        if config.get("high_risk_features", False):
            shutil.copyfile(pred_path, "outputs/submissions/conservative_submission.csv")
        best_payload = {
            "experiment_id": experiment_id,
            "feature_version": config["feature_version"],
            "model_type": config["model_type"],
            "model_params": config.get("params", {}),
            "cv_strategy": config["cv_strategy"],
            "cv_score": cv_score,
            "fold_scores": fold_summary["fold_scores"],
            "fold_std": fold_summary["std"],
            "seed": config["seed"],
            "high_risk_features": config.get("high_risk_features", False),
            "submission_path": "outputs/submissions/submission.csv",
            "best_submission_path": "outputs/submissions/best_submission.csv",
            "oof_path": oof_path,
        }
        save_json(best_payload, "best_config.json")

    reason = (
        "分组 CV AUC 高于历史最佳，保存为当前最佳。"
        if improved
        else (
            "该实验不是最终选择用的分组 CV，只作为泄漏风险诊断。"
            if not eligible_for_best
            else f"未超过历史最佳 {best_score:.6f}，保留现有最佳提交。"
        )
    )
    next_action = "继续测试互补模型或多 seed 融合。" if improved else "关闭本改动，换一个更独立的方向。"
    record = {
        "experiment_id": experiment_id,
        "hypothesis": config["hypothesis"],
        "changes": f"feature_version={config['feature_version']}, model={config['model_type']}, params={config.get('params', {})}",
        "cv_strategy": f"{config['cv_strategy']} folds={len(folds)} scores={fold_summary['fold_scores']}",
        "cv_score": f"AUC={cv_score:.6f}, fold_mean={fold_summary['mean']:.6f}, fold_std={fold_summary['std']:.6f}",
        "oof_diagnostics": diagnostics,
        "lb_score": "N/A",
        "improved": "Yes" if improved else "No",
        "reason": reason,
        "next_action": next_action,
    }
    append_experiment_log("experiment_log.md", record)
    print(f"CV AUC: {cv_score:.6f} | improved={improved}")
    return {
        "experiment_id": experiment_id,
        "cv_score": cv_score,
        "fold_summary": fold_summary,
        "diagnostics": diagnostics,
        "submission": pred_path,
        "improved": improved,
    }


def run_multiseed(best_config_path="best_config.json", seeds=None):
    """对最佳单模型做多 seed 平均；多 seed 能降低单次随机切分和模型初始化带来的方差。"""
    if seeds is None:
        seeds = [42, 2024, 3407, 777, 10086]
    best = load_json(best_config_path, default=None)
    if not best:
        raise RuntimeError("没有 best_config.json，无法做多 seed")
    base_name = "multiseed_" + best["model_type"]
    config = None
    for c in BASE_CONFIGS.values():
        if c["feature_version"] == best["feature_version"] and c["model_type"] == best["model_type"]:
            config = dict(c)
            break
    if config is None:
        raise RuntimeError("无法从内置配置恢复最佳实验")
    preds = []
    scores = []
    for seed in seeds:
        config_seed = dict(config)
        config_seed["params"] = dict(config.get("params", {}))
        config_seed["seed"] = seed
        result = run_one(f"{base_name}_seed{seed}", config_seed)
        pred = pd.read_csv(result["submission"])[TARGET_COL].to_numpy()
        preds.append(pred)
        scores.append(result["cv_score"])
    avg_pred = np.mean(preds, axis=0)
    write_submission_from_array("data/sample_submission.csv", avg_pred, "outputs/submissions/best_multiseed.csv", ID_COL, TARGET_COL)
    shutil.copyfile("outputs/submissions/best_multiseed.csv", "outputs/submissions/submission.csv")
    shutil.copyfile("outputs/submissions/best_multiseed.csv", "outputs/submissions/best_submission.csv")
    best["multiseed_scores"] = scores
    best["submission_path"] = "outputs/submissions/submission.csv"
    best["best_submission_path"] = "outputs/submissions/best_submission.csv"
    best["multiseed_submission_path"] = "outputs/submissions/best_multiseed.csv"
    save_json(best, best_config_path)
    append_experiment_log("experiment_log.md", {
        "experiment_id": f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_multiseed",
        "hypothesis": "对最佳模型进行多 seed 平均，降低预测方差。",
        "changes": f"seeds={seeds}",
        "cv_strategy": best.get("cv_strategy", ""),
        "cv_score": f"single_seed_scores={scores}",
        "oof_diagnostics": "多 seed 阶段主要用于测试集预测平均；单轮 OOF 已分别保存。",
        "lb_score": "N/A",
        "improved": "Saved",
        "reason": "多 seed 平均通常比单 seed 更稳，作为最终提交。",
        "next_action": "如需继续，可基于 OOF 训练模型融合权重。",
    })
    print("最终提交文件已生成：outputs/submissions/submission.csv")
    print("该文件可以直接上传 Kaggle")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline_lgbm_group", choices=list(BASE_CONFIGS.keys()))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--multiseed", action="store_true")
    args = parser.parse_args()
    if args.all:
        for name, cfg in BASE_CONFIGS.items():
            run_one(name, cfg)
    elif args.multiseed:
        run_multiseed()
    else:
        run_one(args.config, BASE_CONFIGS[args.config])
        print("最终提交文件已生成：outputs/submissions/submission.csv")
        print("该文件可以直接上传 Kaggle")


if __name__ == "__main__":
    main()
