"""
datasets/split.py — 数据集划分基础设施

支持公司级别的 train/test 划分和 K-fold 交叉验证。
核心原则：同一公司的所有年份必须进入同一折，防止数据泄露。

数据源：
  - research_sample_v2.csv（行业匹配的暴雷/对照样本，316 家公司）
  - 向后兼容旧版 distress.py / control.py（硬编码 120 家）
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Literal

# 默认划分配置
DEFAULT_SEED = 42
DEFAULT_TRAIN_RATIO = 0.7
SPLIT_FILE = Path(__file__).parent / "split_assignments.json"
RESEARCH_SAMPLE_CSV = Path(__file__).parent / "research_sample_v2.csv"


def _load_csv_samples() -> list[dict] | None:
    """从 research_sample_v2.csv 加载样本"""
    if not RESEARCH_SAMPLE_CSV.exists():
        return None

    samples = []
    with open(RESEARCH_SAMPLE_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            group = row["group"].strip()
            label = 1 if group == "distress" else 0

            # 解析 data_years（CSV 中为 "[2021, 2022, 2023]" 格式）
            data_years_str = row.get("data_years", "[]").strip()
            try:
                data_years = json.loads(data_years_str)
            except (json.JSONDecodeError, ValueError):
                data_years = []

            samples.append({
                "ticker": row["ticker"].strip(),
                "name": row["name"].strip(),
                "label": label,
                "group": group,
                "event_type": row.get("event_type", "Unknown").strip(),
                "industry": row.get("industry", "Unknown").strip(),
                "match_for": row.get("match_for", "").strip(),
                "data_years": data_years,
            })
    return samples


def _load_legacy_samples() -> list[dict]:
    """从旧版 distress.py / control.py 加载样本（向后兼容）"""
    from datasets.distress import DISTRESS_SAMPLES
    from datasets.control import CONTROL_SAMPLES

    samples = []
    for s in DISTRESS_SAMPLES:
        samples.append({**s, "label": 1, "group": "distress"})
    for s in CONTROL_SAMPLES:
        samples.append({**s, "label": 0, "group": "control"})
    return samples


def _all_samples() -> list[dict]:
    """加载所有样本，优先使用 CSV，fallback 到旧版硬编码"""
    csv_samples = _load_csv_samples()
    if csv_samples is not None:
        return csv_samples
    return _load_legacy_samples()


def split_train_test(
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
) -> tuple[list[dict], list[dict]]:
    """
    公司级分层 train/test 划分。

    保证：
    1. 同一公司所有年份进入同一集合
    2. 暴雷/对照比例在 train 和 test 中保持一致
    3. 固定种子，结果可复现

    Args:
        seed: 随机种子
        train_ratio: 训练集比例（默认 0.7）

    Returns:
        (train_samples, test_samples) — 每个元素是样本 dict（含 label 和 group）
    """
    rng = random.Random(seed)
    samples = _all_samples()

    # 按组分层
    distress = [s for s in samples if s["label"] == 1]
    control = [s for s in samples if s["label"] == 0]

    # 打乱
    rng.shuffle(distress)
    rng.shuffle(control)

    # 分层划分
    n_distress_train = int(len(distress) * train_ratio)
    n_control_train = int(len(control) * train_ratio)

    train = distress[:n_distress_train] + control[:n_control_train]
    test = distress[n_distress_train:] + control[n_control_train:]

    # 再次打乱（避免 train 中全部 distress 排在前面）
    rng.shuffle(train)
    rng.shuffle(test)

    return train, test


def kfold_splits(
    n_folds: int = 5,
    seed: int = DEFAULT_SEED,
    stratify: bool = True,
) -> list[tuple[list[dict], list[dict]]]:
    """
    公司级 K-fold 交叉验证划分。

    每折返回 (train_fold, val_fold)。
    同一公司的所有年份始终在同一折中。

    Args:
        n_folds: 折数（默认 5）
        seed: 随机种子
        stratify: 是否分层（保证每折暴雷/对照比例一致）

    Returns:
        [(train_fold_1, val_fold_1), ..., (train_fold_K, val_fold_K)]
    """
    rng = random.Random(seed)
    samples = _all_samples()

    if stratify:
        # 分层 round-robin：暴雷组和对照组分别划分
        distress = [s for s in samples if s["label"] == 1]
        control = [s for s in samples if s["label"] == 0]
        rng.shuffle(distress)
        rng.shuffle(control)

        d_folds = [[] for _ in range(n_folds)]
        c_folds = [[] for _ in range(n_folds)]
        for i, s in enumerate(distress):
            d_folds[i % n_folds].append(s)
        for i, s in enumerate(control):
            c_folds[i % n_folds].append(s)
        folds = [d_folds[k] + c_folds[k] for k in range(n_folds)]
    else:
        rng.shuffle(samples)
        folds = [[] for _ in range(n_folds)]
        for i, s in enumerate(samples):
            folds[i % n_folds].append(s)

    # 每折：当前折为验证集，其余为训练集
    result = []
    for k in range(n_folds):
        val = folds[k]
        train = [s for j in range(n_folds) if j != k for s in folds[j]]
        result.append((train, val))

    return result


def save_split_assignments(
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    filepath: Path | None = None,
) -> Path:
    """
    将划分结果保存为 JSON 文件，用于复现。

    Args:
        seed: 随机种子
        train_ratio: 训练集比例
        filepath: 保存路径，默认 datasets/split_assignments.json

    Returns:
        保存的文件路径
    """
    if filepath is None:
        filepath = SPLIT_FILE

    train, test = split_train_test(seed=seed, train_ratio=train_ratio)

    assignment = {
        "seed": seed,
        "train_ratio": train_ratio,
        "n_train": len(train),
        "n_test": len(test),
        "train_tickers": [s["ticker"] for s in train],
        "test_tickers": [s["ticker"] for s in test],
        "train_distress_count": sum(1 for s in train if s["label"] == 1),
        "train_control_count": sum(1 for s in train if s["label"] == 0),
        "test_distress_count": sum(1 for s in test if s["label"] == 1),
        "test_control_count": sum(1 for s in test if s["label"] == 0),
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(assignment, f, ensure_ascii=False, indent=2)

    return filepath


def load_split_assignments(filepath: Path | None = None) -> dict:
    """加载之前保存的划分结果"""
    if filepath is None:
        filepath = SPLIT_FILE
    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


def get_samples_by_split(
    split: Literal["train", "test"],
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
) -> list[dict]:
    """
    按划分获取样本列表。

    Args:
        split: "train" 或 "test"
        seed: 随机种子
        train_ratio: 训练集比例

    Returns:
        样本列表（每个元素含 label 和 group）
    """
    train, test = split_train_test(seed=seed, train_ratio=train_ratio)
    return train if split == "train" else test


def print_split_summary(seed: int = DEFAULT_SEED, train_ratio: float = DEFAULT_TRAIN_RATIO):
    """打印划分摘要"""
    train, test = split_train_test(seed=seed, train_ratio=train_ratio)

    print(f"\n{'='*50}")
    print(f"  数据集划分摘要 (seed={seed}, train_ratio={train_ratio})")
    print(f"{'='*50}")

    td = sum(1 for s in train if s["label"] == 1)
    tc = sum(1 for s in train if s["label"] == 0)
    print(f"  训练集: {len(train)} 家 (暴雷 {td} + 对照 {tc})")

    vd = sum(1 for s in test if s["label"] == 1)
    vc = sum(1 for s in test if s["label"] == 0)
    print(f"  测试集: {len(test)} 家 (暴雷 {vd} + 对照 {vc})")

    print(f"\n  训练集股票:")
    for s in train:
        label = "暴雷" if s["label"] == 1 else "对照"
        print(f"    {s.get('name', s['ticker']):10s} ({s['ticker']}) [{label}]")

    print(f"\n  测试集股票:")
    for s in test:
        label = "暴雷" if s["label"] == 1 else "对照"
        print(f"    {s.get('name', s['ticker']):10s} ({s['ticker']}) [{label}]")
    print()


if __name__ == "__main__":
    print_split_summary()
