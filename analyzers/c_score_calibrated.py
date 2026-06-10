"""
analyzers/c_score_calibrated.py — C-Score (Calibrated)

校准版C-Score：继承原版 calculate() 逻辑，仅覆盖阈值。
校准依据：Phase 2B 正式校准（84家训练集，经济学约束）。
训练集 AUC: 0.471
"""
from __future__ import annotations

from analyzers.c_score import CScoreAnalyzer


class CScoreCalibratedAnalyzer(CScoreAnalyzer):
    name = "C-Score (Calibrated)"
    description = (
        "C-Score 校准版 — "
        "阈值基于 Phase 2B 正式校准（84家训练集 + 经济学约束）"
    )

    # 校准后阈值（来源: calibration/thresholds.json）
    # 原版: ≥5 / ≥3 → 校准: ≥1.3 / ≥0.7
    # 经济学依据：无干扰因子但整体区分力弱，阈值大幅下移
    default_thresholds = {"high": 1.3, "low": 0.7}
