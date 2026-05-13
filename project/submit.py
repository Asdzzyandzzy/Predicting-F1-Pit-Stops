import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from utils import check_submission_format, clip_predictions


def make_submission(sample_path, pred_path, output_path, id_col="id", target_col="PitNextLap"):
    """生成提交文件；始终以 sample_submission 为模板，确保 ID 顺序绝对一致。"""
    sample = pd.read_csv(sample_path)
    pred = pd.read_csv(pred_path)
    if target_col not in pred.columns:
        raise ValueError(f"预测文件缺少列: {target_col}")
    sub = sample.copy()
    sub[target_col] = clip_predictions(pred[target_col].to_numpy(), "binary")
    check_submission_format(sample, sub, id_col, target_col)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_path, index=False)
    return sub


def write_submission_from_array(sample_path, pred, output_path, id_col="id", target_col="PitNextLap"):
    """从数组直接写提交；训练脚本使用这个入口，减少中间文件出错概率。"""
    sample = pd.read_csv(sample_path)
    sub = sample.copy()
    sub[target_col] = clip_predictions(np.asarray(pred), "binary")
    check_submission_format(sample, sub, id_col, target_col)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_path, index=False)
    return sub


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default="data/sample_submission.csv")
    parser.add_argument("--pred", required=True)
    parser.add_argument("--output", default="outputs/submissions/submission.csv")
    args = parser.parse_args()
    make_submission(args.sample, args.pred, args.output)
    best_path = Path(args.output).with_name("best_submission.csv")
    shutil.copyfile(args.output, best_path)
    print(f"最终提交文件已生成：{args.output}")
    print("该文件可以直接上传 Kaggle")


if __name__ == "__main__":
    main()

