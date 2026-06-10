"""
analyzers/g_score_calibrated.py — G-Score (Calibrated)

校准版G-Score：继承原版 calculate() 逻辑，仅覆盖阈值。
校准依据：Phase 2B 正式校准（84家训练集，经济学约束）。
训练集 AUC: 0.642
"""
from __future__ import annotations

from analyzers.g_score import GScoreAnalyzer


class GScoreCalibratedAnalyzer(GScoreAnalyzer):
    name = "G-Score (Calibrated)"
    description = (
        "G-Score 校准版 — "
        "阈值基于 Phase 2B 正式校准（84家训练集 + 经济学约束）"
    )

    # 校准后阈值（来源: calibration/thresholds.json）
    # 原版: ≥6 / ≥3 → 校准: ≥3.15 / ≥2.85
    # 经济学依据：仅 G1(ROA>0) 有可靠区分力，G5(研发)数据缺失
    default_thresholds = {"high": 3.15, "low": 2.85}
