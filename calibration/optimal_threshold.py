"""
calibration/optimal_threshold.py — 阈值校准引擎

在训练集上遍历分数范围，计算 ROC 曲线，找到最优阈值点。
支持优化准则：Youden's J / F1-optimal。

核心设计：所有计算在统一的 risk_score 空间进行（越高越危险），
         最后映射回各模型的原始分数空间。
"""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from typing import Literal

from analyzers.base import Analyzer
from core.registry import Registry
from core.engine import Engine

# 存储路径
THRESHOLDS_FILE = Path(__file__).parent / "thresholds.json"

# ── 模型方向定义 ──────────────────────────────────────────────
# +1: 原始分数越高越危险（M-Score, O-Score）
# -1: 原始分数越高越安全（F-Score, Z-Score, G-Score, C-Score）
MODEL_DIRECTION: dict[str, int] = {
    "F-Score": -1,
    "Z-Score": -1,
    "G-Score": -1,
    "C-Score": -1,
    "M-Score": +1,
    "O-Score": +1,
}


def collect_scores(
    registry: Registry,
    samples: list[dict],
    cache_only: bool = True,
) -> list[dict]:
    """
    对一组样本运行所有分析器，收集评分和标签。

    Args:
        registry: 分析器注册中心
        samples: 样本列表（需含 ticker, data_years, label）
        cache_only: 仅从缓存加载

    Returns:
        [{"ticker", "year", "label", "F-Score": score, "Z-Score": score, ...}, ...]
    """
    from data.loader import load_financial_data

    engine = Engine(registry)
    records = []

    for sample in samples:
        ticker = sample["ticker"]
        label = sample.get("label", 0)
        for year in sample.get("data_years", []):
            try:
                data = load_financial_data(
                    ticker, year,
                    fetch_market_cap=False,
                    cache_only=cache_only,
                )
                results = engine.run(data, ticker=ticker, year=year)
                row = {"ticker": ticker, "year": year, "label": label}
                for name, r in results.items():
                    row[name] = r.score
                records.append(row)
            except Exception as e:
                print(f"  [Calibration] 跳过 {ticker} {year}: {e}")

    return records


def _compute_auc(risk_scores: np.ndarray, y_true: np.ndarray) -> float:
    """
    计算 ROC-AUC。

    前提：risk_scores 已统一方向（越高越危险）。
    使用梯形法手动计算，不依赖 sklearn。
    """
    # 按 risk_scores 降序排列
    sorted_indices = np.argsort(-risk_scores)
    sorted_labels = y_true[sorted_indices]

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    if n_pos == 0 or n_neg == 0:
        return 0.5

    tp = 0
    fp = 0
    tpr_prev = 0.0
    fpr_prev = 0.0
    auc = 0.0

    for i in range(len(sorted_labels)):
        if sorted_labels[i] == 1:
            tp += 1
        else:
            fp += 1

        tpr = tp / n_pos
        fpr = fp / n_neg
        auc += (fpr - fpr_prev) * (tpr + tpr_prev) / 2
        tpr_prev = tpr
        fpr_prev = fpr

    return float(auc)


def find_optimal_threshold(
    scores_distress: list[float],
    scores_control: list[float],
    model_name: str,
    method: Literal["youden", "f1"] = "youden",
    apply_economic_constraints: bool = True,
) -> dict:
    """
    在训练集上寻找最优阈值。

    算法（v2 — 减少过拟合）：
      1. 将原始分数转换为统一 risk_score（direction * score，越高越危险）
      2. 在 risk_score 空间计算 AUC
      3. 候选阈值 = 分位数网格（20个分位点），而非所有唯一值
         → 避免连续模型在 50-80 个候选中过拟合
      4. 遍历候选阈值，找最大化 Youden's J / F1 的最优 t*
      5. 围绕 t* 构建 Medium 区间：
         - 使用 score range 的 10% 作为 margin
         - 保证区间宽度有实际意义
      6. 映射回原始分数空间

    Args:
        scores_distress: 暴雷组原始分数列表
        scores_control: 对照组原始分数列表
        model_name: 模型名称
        method: 优化准则（"youden" 或 "f1"）

    Returns:
        {
            "model": str,
            "threshold_high": float,
            "threshold_low": float,
            "method": str,
            "youden_index": float,
            "sensitivity": float,
            "specificity": float,
            "auc_roc": float,
            "n_distress": int,
            "n_control": int,
        }
    """
    if not scores_distress or not scores_control:
        return {"model": model_name, "error": "insufficient data"}

    # ── Step 0: 经济学约束（IQR 过滤 + 阈值范围限制） ──────────────
    n_distress_orig = len(scores_distress)
    n_control_orig = len(scores_control)
    iqr_removed = 0

    if apply_economic_constraints:
        from calibration.economic_constraints import (
            get_model_constraints, apply_iqr_filter,
        )
        constraint = get_model_constraints(model_name)

        # IQR 过滤：移除极端异常值
        if constraint.outlier_factors:
            d_filtered = apply_iqr_filter(
                scores_distress,
                multiplier=constraint.outlier_factors[0].iqr_multiplier,
            )
            c_filtered = apply_iqr_filter(
                scores_control,
                multiplier=constraint.outlier_factors[0].iqr_multiplier,
            )
            iqr_removed = (len(scores_distress) - len(d_filtered)) + \
                          (len(scores_control) - len(c_filtered))
            scores_distress = d_filtered
            scores_control = c_filtered

        if not scores_distress or not scores_control:
            return {"model": model_name, "error": "insufficient data after IQR filter"}
    else:
        constraint = None

    direction = MODEL_DIRECTION.get(model_name, -1)

    # ── Step 1: 转换为 risk_score ─────────────────────────────
    risk_d = np.array([direction * s for s in scores_distress])
    risk_c = np.array([direction * s for s in scores_control])
    risk_all = np.concatenate([risk_d, risk_c])
    y_true = np.array([1] * len(risk_d) + [0] * len(risk_c))

    # ── Step 2: 计算 AUC ──────────────────────────────────────
    auc = _compute_auc(risk_all, y_true)

    # ── Step 3: 候选阈值 = 分位数网格 ─────────────────────────
    # 用 20 个分位点代替所有唯一值，减少连续模型的过拟合
    quantile_points = np.linspace(0.05, 0.95, 20)
    candidates = np.unique(np.quantile(risk_all, quantile_points))
    # 也可以加入数据两端值确保覆盖
    candidates = np.sort(np.unique(np.concatenate([
        [float(np.min(risk_all))],
        candidates,
        [float(np.max(risk_all))],
    ])))

    # ── Step 4: 遍历找最优阈值 t* ─────────────────────────────
    best_metric = -1.0
    best_idx = 0
    best_sens = 0.0
    best_spec = 0.0

    for idx, t in enumerate(candidates):
        predicted_pos = risk_all >= t  # risk >= t → 预测为 distress

        tp = int(np.sum(predicted_pos & (y_true == 1)))
        fn = int(np.sum(~predicted_pos & (y_true == 1)))
        tn = int(np.sum(~predicted_pos & (y_true == 0)))
        fp = int(np.sum(predicted_pos & (y_true == 0)))

        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)

        if method == "youden":
            metric = sens + spec - 1
        elif method == "f1":
            precision = tp / max(tp + fp, 1)
            metric = 2 * precision * sens / max(precision + sens, 1e-6)
        else:
            metric = sens + spec - 1

        if metric > best_metric:
            best_metric = metric
            best_idx = idx
            best_sens = sens
            best_spec = spec

    # ── Step 5: 构建 Medium 区间（更宽、更鲁棒） ───────────────
    # 用 IQR（四分位距）代替全距，避免极端异常值膨胀 margin
    q75, q25 = np.percentile(risk_all, [75, 25])
    iqr = float(q75 - q25)
    # Fallback: 如果 IQR 接近 0，使用标准差
    if iqr < 1e-6:
        iqr = float(np.std(risk_all)) * 1.35  # ≈ 1.35σ ≈ IQR for normal
    if iqr < 1e-6:
        iqr = 1.0
    margin = iqr * 0.15  # 每侧 15% 的 IQR

    risk_high = float(candidates[best_idx]) + margin   # ≥此值 → High Risk
    risk_low = float(candidates[best_idx]) - margin    # < 此值 → Low Risk

    # ── Step 6: 映射回原始分数空间 ─────────────────────────────
    if direction == -1:
        # 正向模型：原始分越高越安全
        threshold_high = round(float(-risk_low), 4)   # 原始分 >= 此值 → Low Risk
        threshold_low = round(float(-risk_high), 4)    # 原始分 < 此值  → High Risk
    else:
        # 反向模型（M/O）：原始分越高越危险
        threshold_high = round(float(risk_low), 4)    # 原始分 < 此值 → Low Risk
        threshold_low = round(float(risk_high), 4)     # 原始分 > 此值 → High Risk

    # ── Step 7: 经济学约束验证 ─────────────────────────────────
    constraint_reason = ""
    if constraint and constraint.threshold_range:
        # 检查校准阈值是否在经济学合理范围内
        range_h = constraint.threshold_range.get("high")
        range_l = constraint.threshold_range.get("low")
        clamped = False
        if range_h and (threshold_high < range_h[0] or threshold_high > range_h[1]):
            threshold_high = round(max(range_h[0], min(range_h[1], threshold_high)), 4)
            clamped = True
        if range_l and (threshold_low < range_l[0] or threshold_low > range_l[1]):
            threshold_low = round(max(range_l[0], min(range_l[1], threshold_low)), 4)
            clamped = True
        if clamped:
            constraint_reason = f"阈值已约束到经济学合理范围: {constraint.threshold_range_reason[:100]}..."

    result = {
        "model": model_name,
        "method": method,
        "threshold_high": threshold_high,
        "threshold_low": threshold_low,
        "youden_index": round(float(best_metric), 4),
        "sensitivity": round(float(best_sens), 4),
        "specificity": round(float(best_spec), 4),
        "auc_roc": round(float(auc), 4),
        "n_distress": len(scores_distress),
        "n_control": len(scores_control),
        "n_distress_orig": n_distress_orig,
        "n_control_orig": n_control_orig,
        "iqr_removed": iqr_removed,
    }

    # 附加经济学解释
    if constraint:
        result["economic_narrative"] = constraint.calibration_narrative
        if constraint.data_quality_warnings:
            result["data_quality_warnings"] = constraint.data_quality_warnings

    return result


def calibrate_all_models(
    registry: Registry,
    train_records: list[dict],
    method: Literal["youden", "f1"] = "youden",
    apply_economic_constraints: bool = True,
) -> dict[str, dict]:
    """
    对所有模型进行阈值校准。

    在统一的 risk_score 空间中寻找最优阈值，
    并应用经济学约束（IQR 过滤 + 阈值范围限制）。

    防止前视偏差：仅使用训练集数据，不涉及测试集。

    Args:
        registry: 分析器注册中心
        train_records: collect_scores() 返回的训练集记录（仅训练集！）
        method: 优化准则
        apply_economic_constraints: 是否应用经济学约束（默认True）

    Returns:
        {model_name: calibration_result}
    """
    results = {}
    for model_name in registry.list():
        distress_scores = [
            r[model_name] for r in train_records
            if r["label"] == 1 and model_name in r
        ]
        control_scores = [
            r[model_name] for r in train_records
            if r["label"] == 0 and model_name in r
        ]

        if len(distress_scores) < 2 or len(control_scores) < 2:
            results[model_name] = {"model": model_name, "error": "insufficient data"}
            continue

        result = find_optimal_threshold(
            distress_scores, control_scores,
            model_name, method,
            apply_economic_constraints=apply_economic_constraints,
        )

        result = find_optimal_threshold(
            distress_scores, control_scores,
            model_name, method,
        )
        results[model_name] = result

    return results


def save_thresholds(
    results: dict[str, dict],
    filepath: Path | None = None,
    n_train_distress: int = 0,
    n_train_control: int = 0,
) -> Path:
    """保存校准结果到 JSON"""
    if filepath is None:
        filepath = THRESHOLDS_FILE

    output = {
        "version": "1.5A-calibrated",
        "description": (
            f"Calibrated on train set "
            f"({n_train_distress} distress + {n_train_control} control companies), "
            f"seed=42, method=youden"
        ),
        "models": results,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    return filepath


def load_thresholds(filepath: Path | None = None) -> dict:
    """加载校准结果"""
    if filepath is None:
        filepath = THRESHOLDS_FILE
    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


# ── 原版阈值（用于报告对比） ──────────────────────────────────
ORIGINAL_THRESHOLDS = {
    "F-Score": {"high": 7, "low": 4, "display": "≥7 / ≥4"},
    "Z-Score": {"high": 2.99, "low": 1.81, "display": "≥2.99 / ≥1.81"},
    "M-Score": {"high": -2.22, "low": -1.78, "display": "< -2.22 / > -1.78"},
    "O-Score": {"high": -0.5, "low": 0.5, "display": "< -0.5 / > 0.5"},
    "G-Score": {"high": 6, "low": 3, "display": "≥6 / ≥3"},
    "C-Score": {"high": 5, "low": 3, "display": "≥5 / ≥3"},
}


def _format_calibrated_threshold(name: str, result: dict) -> str:
    """格式化校准后阈值显示"""
    if "error" in result:
        return "ERROR"
    direction = MODEL_DIRECTION.get(name, -1)
    high = result["threshold_high"]
    low = result["threshold_low"]
    if direction == -1:
        return f"≥{high} / ≥{low}"
    else:
        return f"< {high} / > {low}"


def print_calibration_report(results: dict[str, dict]):
    """打印校准报告"""
    print(f"\n{'='*78}")
    print("  阈值校准报告")
    print(f"{'='*78}")
    header = f"{'模型':12s} | {'原版阈值':>18s} | {'校准阈值':>18s} | {'AUC':>6s} | {'Youden':>6s}"
    print(header)
    print("-" * 78)

    for name, r in results.items():
        if "error" in r:
            print(f"{name:12s} | {'—':>18s} | {'ERROR: ' + r['error']:>18s} | {'—':>6s} | {'—':>6s}")
            continue

        orig = ORIGINAL_THRESHOLDS.get(name, {}).get("display", "—")
        calib = _format_calibrated_threshold(name, r)
        auc = f"{r.get('auc_roc', 0):.3f}"
        youden = f"{r.get('youden_index', 0):.3f}"
        print(f"{name:12s} | {orig:>18s} | {calib:>18s} | {auc:>6s} | {youden:>6s}")

    print()
