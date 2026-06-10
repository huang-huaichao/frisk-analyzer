"""
research/temporal_validation.py — 时间维度验证

分析各模型在暴雷前 1/2/3 年的检出能力，回答核心问题：
"风险信号能提前多久出现？"

数据结构：
  暴雷样本的 data_years = [Year-3, Year-2, Year-1]
  对照样本的 data_years = [同期第1年, 第2年, 第3年]
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from core import Registry, Engine
from analyzers.ensemble import FRISKEnsembleAnalyzer
from data.loader import load_financial_data
from datasets.distress import DISTRESS_SAMPLES
from datasets.control import CONTROL_SAMPLES
from calibration.optimal_threshold import _compute_auc


# ── 主逻辑 ──────────────────────────────────────────────────────────


def run_temporal_validation(
    registry: Registry | None = None,
) -> dict:
    """
    时间维度验证。

    Returns:
        {
            "models": {model_name: {
                "Year-1": {"detection_rate", "auc", "n_high", "n_total"},
                "Year-2": {...},
                "Year-3": {...},
            }},
            "control": {model_name: {
                "Year-1": {"false_positive_rate", ...},
                ...
            }},
        }
    """
    if registry is None:
        registry = Registry()
        registry.register_all()
        registry.register(FRISKEnsembleAnalyzer())
    engine = Engine(registry)

    # 收集模型名
    model_names = registry.list()

    # 结果容器
    # distress_scores[year_offset][model_name] = [(score, label=1), ...]
    distress_scores: dict[int, dict[str, list[float]]] = {
        0: defaultdict(list),  # Year-1 (data_years[2])
        1: defaultdict(list),  # Year-2 (data_years[1])
        2: defaultdict(list),  # Year-3 (data_years[0])
    }
    control_scores: dict[int, dict[str, list[float]]] = {
        0: defaultdict(list),
        1: defaultdict(list),
        2: defaultdict(list),
    }

    year_labels = {0: "Year-1", 1: "Year-2", 2: "Year-3"}

    # ── 暴雷组 ──
    print(f"\n{'='*60}")
    print(f"  时间维度验证 — 暴雷组 ({len(DISTRESS_SAMPLES)} 家)")
    print(f"{'='*60}")

    for sample in DISTRESS_SAMPLES:
        ticker = sample["ticker"]
        name = sample.get("name", ticker)
        data_years = sample["data_years"]
        print(f"  {name}({ticker}) data_years={data_years}")

        for offset, year in enumerate(data_years):
            try:
                data = load_financial_data(ticker, year, cache_only=True)
            except Exception:
                print(f"    Year-{3-offset} ({year}): 数据加载失败，跳过")
                continue

            try:
                results = engine.run(data, ticker=ticker, year=year)
            except Exception:
                print(f"    Year-{3-offset} ({year}): 模型运行失败，跳过")
                continue

            for model_name in model_names:
                if model_name in results:
                    score = results[model_name].score
                    distress_scores[offset][model_name].append(score)

    # ── 对照组 ──
    print(f"\n{'='*60}")
    print(f"  时间维度验证 — 对照组 ({len(CONTROL_SAMPLES)} 家)")
    print(f"{'='*60}")

    for sample in CONTROL_SAMPLES:
        ticker = sample["ticker"]
        name = sample.get("name", ticker)
        data_years = sample["data_years"]

        for offset, year in enumerate(data_years):
            try:
                data = load_financial_data(ticker, year, cache_only=True)
                results = engine.run(data, ticker=ticker, year=year)
            except Exception:
                continue

            for model_name in model_names:
                if model_name in results:
                    score = results[model_name].score
                    control_scores[offset][model_name].append(score)

    # ── 汇总 ──
    output = {"models": {}, "control": {}}

    for model_name in model_names:
        output["models"][model_name] = {}
        output["control"][model_name] = {}

        for offset in range(3):
            label = year_labels[offset]

            # 暴雷组
            d_scores = np.array(distress_scores[offset][model_name])
            c_scores = np.array(control_scores[offset][model_name])

            if len(d_scores) == 0:
                output["models"][model_name][label] = {
                    "detection_rate": 0.0,
                    "auc": 0.0,
                    "n_high": 0,
                    "n_total": 0,
                    "mean_score": 0.0,
                }
            else:
                # 使用模型的风险方向判断高风险
                analyzer = registry.get(model_name)
                thresholds = analyzer._thresholds

                if model_name in ("M-Score", "M-Score (Calibrated)", "O-Score", "O-Score (Calibrated)"):
                    # 反向模型：分数越高越危险
                    low_thresh = thresholds.get("low", 0)
                    n_high = int(np.sum(d_scores > low_thresh))
                else:
                    # 正向模型：分数越低越危险
                    high_thresh = thresholds.get("high", 0)
                    low_thresh = thresholds.get("low", 0)
                    # 对于 FRISK Ensemble 用 > high 判断
                    if model_name == "FRISK Ensemble":
                        n_high = int(np.sum(d_scores >= thresholds.get("high", 0.70)))
                    else:
                        n_high = int(np.sum(d_scores < low_thresh))

                # AUC（合并暴雷+对照）
                all_scores = np.concatenate([d_scores, c_scores]) if len(c_scores) > 0 else d_scores
                y_true = np.array([1]*len(d_scores) + [0]*len(c_scores)) if len(c_scores) > 0 else np.array([1]*len(d_scores))

                # 方向处理：对于正向模型（分数越高越安全），取反
                if model_name not in ("M-Score", "M-Score (Calibrated)", "O-Score", "O-Score (Calibrated)", "AS-Score", "AS-Score (Calibrated)", "FRISK Ensemble"):
                    risk_scores = -all_scores
                else:
                    risk_scores = all_scores

                auc = float(_compute_auc(risk_scores, y_true)) if len(c_scores) > 0 else 0.0

                output["models"][model_name][label] = {
                    "detection_rate": round(n_high / len(d_scores), 4),
                    "auc": round(auc, 4),
                    "n_high": n_high,
                    "n_total": len(d_scores),
                    "mean_score": round(float(np.mean(d_scores)), 4),
                }

            # 对照组误报率
            c_scores = np.array(control_scores[offset][model_name])
            if len(c_scores) > 0:
                analyzer = registry.get(model_name)
                thresholds = analyzer._thresholds

                if model_name in ("M-Score", "M-Score (Calibrated)", "O-Score", "O-Score (Calibrated)"):
                    low_thresh = thresholds.get("low", 0)
                    n_fp = int(np.sum(c_scores > low_thresh))
                elif model_name == "FRISK Ensemble":
                    n_fp = int(np.sum(c_scores >= thresholds.get("high", 0.70)))
                else:
                    low_thresh = thresholds.get("low", 0)
                    n_fp = int(np.sum(c_scores < low_thresh))

                output["control"][model_name][label] = {
                    "false_positive_rate": round(n_fp / len(c_scores), 4),
                    "n_fp": n_fp,
                    "n_total": len(c_scores),
                    "mean_score": round(float(np.mean(c_scores)), 4),
                }
            else:
                output["control"][model_name][label] = {
                    "false_positive_rate": 0.0,
                    "n_fp": 0,
                    "n_total": 0,
                    "mean_score": 0.0,
                }

    return output


def generate_temporal_report(results: dict) -> str:
    """生成 Markdown 格式的时间验证报告"""
    lines = []
    lines.append("# 时间维度验证报告 — 暴雷前 1/2/3 年检出能力")
    lines.append("")
    lines.append("> 分析各模型在不同时间点的风险预警能力，回答核心问题：")
    lines.append("> **风险信号能提前多久出现？**")
    lines.append("")

    # 选择关键模型展示
    key_models = [
        ("FRISK Ensemble", "FRISK 集成"),
        ("AS-Score (Calibrated)", "AS-Score (A股原创)"),
        ("O-Score (Calibrated)", "O-Score (校准)"),
        ("Z-Score (Calibrated)", "Z-Score (校准)"),
        ("M-Score (Calibrated)", "M-Score (校准)"),
        ("G-Score (Calibrated)", "G-Score (校准)"),
        ("F-Score (Calibrated)", "F-Score (校准)"),
        ("C-Score (Calibrated)", "C-Score (校准)"),
    ]

    # 检出率表
    lines.append("## 1. 暴雷组检出率（按暴雷前年数）")
    lines.append("")
    lines.append("| 模型 | Year-3 | Year-2 | Year-1 | 衰减幅度 |")
    lines.append("|---|:---:|:---:|:---:|:---:|")

    for model_key, display_name in key_models:
        if model_key not in results["models"]:
            continue
        m = results["models"][model_key]
        y1 = m.get("Year-1", {}).get("detection_rate", 0)
        y2 = m.get("Year-2", {}).get("detection_rate", 0)
        y3 = m.get("Year-3", {}).get("detection_rate", 0)
        decay = y1 - y3
        lines.append(
            f"| {display_name} | {y3:.1%} | {y2:.1%} | {y1:.1%} | {decay:+.1%} |"
        )

    # AUC 表
    lines.append("")
    lines.append("## 2. AUC 区分能力（按暴雷前年数）")
    lines.append("")
    lines.append("| 模型 | Year-3 AUC | Year-2 AUC | Year-1 AUC | 衰减幅度 |")
    lines.append("|---|:---:|:---:|:---:|:---:|")

    for model_key, display_name in key_models:
        if model_key not in results["models"]:
            continue
        m = results["models"][model_key]
        y1 = m.get("Year-1", {}).get("auc", 0)
        y2 = m.get("Year-2", {}).get("auc", 0)
        y3 = m.get("Year-3", {}).get("auc", 0)
        decay = y1 - y3
        lines.append(
            f"| {display_name} | {y3:.3f} | {y2:.3f} | {y1:.3f} | {decay:+.3f} |"
        )

    # 对照组误报率
    lines.append("")
    lines.append("## 3. 对照组误报率（时间稳定性）")
    lines.append("")
    lines.append("| 模型 | Year-1 | Year-2 | Year-3 | 波动 |")
    lines.append("|---|:---:|:---:|:---:|:---:|")

    for model_key, display_name in key_models:
        if model_key not in results["control"]:
            continue
        c = results["control"][model_key]
        y1 = c.get("Year-1", {}).get("false_positive_rate", 0)
        y2 = c.get("Year-2", {}).get("false_positive_rate", 0)
        y3 = c.get("Year-3", {}).get("false_positive_rate", 0)
        fluctuation = max(y1, y2, y3) - min(y1, y2, y3)
        lines.append(
            f"| {display_name} | {y1:.1%} | {y2:.1%} | {y3:.1%} | {fluctuation:.1%} |"
        )

    # 暴雷组均分
    lines.append("")
    lines.append("## 4. 暴雷组平均分数（绝对值变化）")
    lines.append("")
    lines.append("| 模型 | Year-3 均分 | Year-2 均分 | Year-1 均分 | 趋势 |")
    lines.append("|---|:---:|:---:|:---:|:---:|")

    for model_key, display_name in key_models:
        if model_key not in results["models"]:
            continue
        m = results["models"][model_key]
        y1 = m.get("Year-1", {}).get("mean_score", 0)
        y2 = m.get("Year-2", {}).get("mean_score", 0)
        y3 = m.get("Year-3", {}).get("mean_score", 0)
        lines.append(
            f"| {display_name} | {y3:.2f} | {y2:.2f} | {y1:.2f} | — |"
        )

    lines.append("")
    lines.append("*报告由 temporal_validation.py 自动生成*")
    return "\n".join(lines)
