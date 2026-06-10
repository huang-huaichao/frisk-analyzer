"""
analyzers/m_score_calibrated.py — M-Score (Calibrated)

校准版M-Score：继承原版 calculate() 逻辑，仅覆盖阈值。
校准依据：Phase 2B 正式校准（84家训练集，经济学约束，IQR过滤24个异常值）。
训练集 AUC: 0.512
"""
from __future__ import annotations

from analyzers.m_score import MScoreAnalyzer


class MScoreCalibratedAnalyzer(MScoreAnalyzer):
    name = "M-Score (Calibrated)"
    description = (
        "M-Score 校准版 — "
        "阈值基于 Phase 2B 正式校准（84家训练集 + IQR过滤 + 经济学约束）"
    )

    # 校准后阈值（来源: calibration/thresholds.json）
    # 原版: < -2.22 / > -1.78 → 校准: < -1.0149 / > -0.8058
    # 经济学依据：7/8 因子区分度弱，IQR过滤后阈值上移（更严格）
    # 需谨慎使用——A股有效性有限
    default_thresholds = {"high": -1.0149, "low": -0.8058}
