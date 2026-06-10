"""
analyzers/z_score_calibrated.py — Z-Score (Calibrated)

校准版Z-Score：继承原版 calculate() 逻辑，仅覆盖阈值。
校准依据：Phase 2B 正式校准（84家训练集，经济学约束）。
训练集 AUC: 0.720
"""
from __future__ import annotations

from analyzers.z_score import ZScoreAnalyzer


class ZScoreCalibratedAnalyzer(ZScoreAnalyzer):
    name = "Z-Score (Calibrated)"
    description = (
        "Z-Score 校准版 — "
        "阈值基于 Phase 2B 正式校准（84家训练集 + 经济学约束）"
    )

    # 校准后阈值（来源: calibration/thresholds.json）
    # 原版: ≥2.99 / ≥1.81 → 校准: ≥0.6146 / ≥0.3996
    # 经济学依据：Z-Score 3/5 因子受 A 股结构性偏差影响
    # （资产周转率偏低、市值数据缺失、EBIT率偏低），阈值大幅下移
    default_thresholds = {"high": 0.6146, "low": 0.3996}
