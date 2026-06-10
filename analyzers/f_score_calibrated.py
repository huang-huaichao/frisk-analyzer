"""
analyzers/f_score_calibrated.py — F-Score (Calibrated)

校准版F-Score：继承原版 calculate() 逻辑，仅覆盖阈值。
校准依据：Phase 2B 正式校准（84家训练集，经济学约束）。
训练集 AUC: 0.608
"""
from __future__ import annotations

from analyzers.f_score import FScoreAnalyzer


class FScoreCalibratedAnalyzer(FScoreAnalyzer):
    name = "F-Score (Calibrated)"
    description = (
        "F-Score 校准版 — "
        "阈值基于 Phase 2B 正式校准（84家训练集 + 经济学约束）"
    )

    # 校准后阈值（来源: calibration/thresholds.json）
    # 原版: ≥7 / ≥4 → 校准: ≥4.3 / ≥3.7
    # 经济学依据：大部分因子区分度弱，仅 F1(ROE) 和 F9(资产增长) 驱动
    default_thresholds = {"high": 4.3, "low": 3.7}
