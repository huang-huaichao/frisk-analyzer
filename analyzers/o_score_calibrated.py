"""
analyzers/o_score_calibrated.py — O-Score (Calibrated)

校准版O-Score：继承原版 calculate() 逻辑，仅覆盖阈值。
校准依据：Phase 2B 正式校准（84家训练集，经济学约束，IQR过滤11个异常值）。
训练集 AUC: 0.780
"""
from __future__ import annotations

from analyzers.o_score import OScoreAnalyzer


class OScoreCalibratedAnalyzer(OScoreAnalyzer):
    name = "O-Score (Calibrated)"
    description = (
        "O-Score 校准版 — "
        "阈值基于 Phase 2B 正式校准（84家训练集 + IQR过滤 + 经济学约束）"
    )

    # 校准后阈值（来源: calibration/thresholds.json）
    # 原版: < -0.5 / > 0.5 → 校准: < -8.3603 / > -7.5578
    # 经济学依据：SIZE和CFO两个负系数因子对大盘股过度惩罚，阈值大幅下移
    # NITA(净利润/总资产)是最强单因子(AUC=0.817)
    default_thresholds = {"high": -8.3603, "low": -7.5578}
