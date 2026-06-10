"""
analyzers/as_score_calibrated.py — AS-Score 校准版
使用训练集 Youden 最优阈值，阈值参数与原版一致（已在训练时确定）
"""
from analyzers.as_score import ASScoreAnalyzer


class ASScoreCalibratedAnalyzer(ASScoreAnalyzer):
    name = "AS-Score (Calibrated)"
    description = "AS-Score 校准版，使用训练集 Youden 最优阈值"

    # 校准阈值：训练集 Youden 最优 = 0.32，保守低风险阈值 = -5.0
    default_thresholds = {"high": -5.0, "low": 0.32}
