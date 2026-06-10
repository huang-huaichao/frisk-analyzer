"""
research/ensemble_analysis.py — 集成风险分析
多数投票 (V1) 和加权投票 (V2) 两种策略
"""
from __future__ import annotations

import pandas as pd
from analyzers.base import AnalysisResult

LEVEL_SCORE = {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2}
SCORE_LEVEL = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}


def majority_vote(results: dict[str, AnalysisResult]) -> dict:
    """
    V1：多数投票 Ensemble。
    High Risk 票数过半 → High；Low Risk 票数过半 → Low；否则 Medium。
    """
    levels = [r.risk_level for r in results.values()]
    n = len(levels)
    high = levels.count("High Risk")
    low  = levels.count("Low Risk")

    if high > n / 2:
        overall = "High Risk"
    elif low > n / 2:
        overall = "Low Risk"
    else:
        overall = "Medium Risk"

    return {
        "method":  "Majority Vote (V1)",
        "overall": overall,
        "votes":   {name: r.risk_level for name, r in results.items()},
        "counts":  {"High": high, "Medium": levels.count("Medium Risk"), "Low": low},
    }


def weighted_vote(
    results: dict[str, AnalysisResult],
    weights: dict[str, float] | None = None,
) -> dict:
    """
    V2：加权投票 Ensemble。

    默认权重为均等分配（每个模型 1/N），不再硬编码 F/Z/M 比例。
    可通过 weights 参数传入自定义权重。
    """
    # 默认：均等权重
    if weights is None:
        n = len(results)
        default_weights = {name: 1.0 / n for name in results} if n > 0 else {}
    else:
        default_weights = weights
    w = default_weights

    total_w = 0.0
    weighted_sum = 0.0
    for name, r in results.items():
        wt = w.get(name, 1.0 / len(results))
        weighted_sum += LEVEL_SCORE[r.risk_level] * wt
        total_w += wt

    composite = weighted_sum / total_w if total_w > 0 else 0

    if composite >= 1.5:
        overall = "High Risk"
    elif composite >= 0.5:
        overall = "Medium Risk"
    else:
        overall = "Low Risk"

    return {
        "method":         "Weighted Vote (V2)",
        "overall":        overall,
        "composite_score": round(composite, 3),
        "weights_used":   {name: w.get(name, 1.0/len(results)) for name in results},
    }


def print_ensemble_report(results: dict[str, AnalysisResult]):
    v1 = majority_vote(results)
    v2 = weighted_vote(results)

    icon = {"High Risk": "🔴", "Medium Risk": "🟡", "Low Risk": "🟢"}

    print("\n── Ensemble 集成分析 ──────────────────────")
    print(f"  V1 多数投票：{icon[v1['overall']]} {v1['overall']}")
    print(f"       票数：High={v1['counts']['High']} / Medium={v1['counts']['Medium']} / Low={v1['counts']['Low']}")
    print(f"  V2 加权投票：{icon[v2['overall']]} {v2['overall']}  (综合分={v2['composite_score']:.3f})")

    # 动态显示权重
    weight_parts = [f"{name}: {wt:.0%}" for name, wt in v2["weights_used"].items()]
    print(f"       权重：{' / '.join(weight_parts)}")
    print()
