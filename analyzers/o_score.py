"""
analyzers/o_score.py — Ohlson O-Score 分析器
基于 Ohlson (1980)，9 因子逻辑回归模型预测破产概率

O > 0.5 → 高破产风险；O < -0.5 → 低风险

注：原版使用 log(TA/GNP price-level index)，A股适用场景下
    以 log(TA) 替代，这是单国别学术复现中的标准简化做法。
"""
from __future__ import annotations

import math

from analyzers.base import Analyzer, AnalysisResult


class OScoreAnalyzer(Analyzer):
    name = "O-Score"
    description = "Ohlson (1980) 破产预测模型，9因子逻辑回归"

    # 原版阈值：<-0.5 Low, -0.5~0.5 Medium, >0.5 High
    default_thresholds = {"high": -0.5, "low": 0.5}

    # Ohlson (1980) 原始系数
    INTERCEPT = -1.32
    WEIGHTS = {
        "SIZE":  -0.407,   # log(TA)
        "TLTA":   6.03,    # 总负债/总资产
        "WCTA":  -1.43,    # 营运资本/总资产
        "CLCA":   0.0757,  # 流动负债/流动资产
        "OENEG": -1.72,    # TL > TA 虚拟变量
        "NITA":  -2.37,    # 净利润/总资产
        "CFO":   -1.83,    # 经营现金流/总负债
        "INTWO":  0.285,   # 连续两年亏损虚拟变量
        "CHIN":  -0.521,   # 净利润变化率
    }

    # 风险阈值
    HIGH_THRESHOLD = 0.5
    LOW_THRESHOLD  = -0.5

    def calculate(self, data: dict) -> AnalysisResult:
        d = data
        ta = max(d.get("total_assets", 1), 1)
        tl = d.get("total_liabilities", 0)
        ca = d.get("current_assets", 0)
        cl = d.get("current_liabilities", 1)
        ni = d.get("net_income", 0)
        ni_prev = d.get("net_income_prev", 0)
        cfo = d.get("cfo", 0)

        def safe_div(a, b, fallback=0.0):
            return a / b if b and b != 0 else fallback

        # SIZE: log(总资产)
        SIZE = math.log(max(ta, 1))

        # TLTA: 总负债/总资产
        TLTA = safe_div(tl, ta)

        # WCTA: 营运资本/总资产
        working_capital = ca - cl
        WCTA = safe_div(working_capital, ta)

        # CLCA: 流动负债/流动资产
        CLCA = safe_div(cl, max(ca, 1))

        # OENEG: 总负债是否超过总资产
        OENEG = 1.0 if tl > ta else 0.0

        # NITA: 净利润/总资产
        NITA = safe_div(ni, ta)

        # CFO: 经营现金流/总负债
        CFO = safe_div(cfo, max(tl, 1))

        # INTWO: 连续两年净亏损
        INTWO = 1.0 if (ni < 0 and ni_prev < 0) else 0.0

        # CHIN: 净利润变化率 (NI_t - NI_{t-1}) / |NI_{t-1}|
        CHIN = safe_div(ni - ni_prev, max(abs(ni_prev), 1e-6))

        details = {
            "SIZE":  round(SIZE, 4),
            "TLTA":  round(TLTA, 4),
            "WCTA":  round(WCTA, 4),
            "CLCA":  round(CLCA, 4),
            "OENEG": round(OENEG, 4),
            "NITA":  round(NITA, 4),
            "CFO":   round(CFO, 4),
            "INTWO": round(INTWO, 4),
            "CHIN":  round(CHIN, 4),
        }

        o = (
            self.INTERCEPT
            + self.WEIGHTS["SIZE"]  * SIZE
            + self.WEIGHTS["TLTA"]  * TLTA
            + self.WEIGHTS["WCTA"]  * WCTA
            + self.WEIGHTS["CLCA"]  * CLCA
            + self.WEIGHTS["OENEG"] * OENEG
            + self.WEIGHTS["NITA"]  * NITA
            + self.WEIGHTS["CFO"]   * CFO
            + self.WEIGHTS["INTWO"] * INTWO
            + self.WEIGHTS["CHIN"]  * CHIN
        )
        details["o_score"] = round(o, 4)

        # O-Score 阈值方向与 M-Score 相同：分数越高越危险
        high_thresh = self._thresholds.get("low", 0.5)   # > low → High Risk
        low_thresh = self._thresholds.get("high", -0.5)   # < high → Low Risk
        if o > high_thresh:
            risk_level = "High Risk"
        elif o < low_thresh:
            risk_level = "Low Risk"
        else:
            risk_level = "Medium Risk"

        return AnalysisResult(
            analyzer_name=self.name,
            score=round(o, 4),
            risk_level=risk_level,
            details=details,
            explanation="",
        )

    def explain(self, result: AnalysisResult) -> str:
        o = result.score
        d = result.details
        lines = [f"O-Score: {o:.2f}  →  {result.risk_level}"]
        lines.append(f"  临界值：< -0.5 低风险 | -0.5~0.5 中等风险 | > 0.5 高风险")

        label_map = {
            "OENEG": "总负债超过总资产（资不抵债）",
            "INTWO": "连续两年亏损（持续经营风险）",
            "TLTA":  "负债率偏高",
            "NITA":  "净利润/总资产为负（盈利能力弱）",
            "CFO":   "经营现金流/总负债低（偿债压力）",
        }

        if d.get("OENEG", 0) > 0:
            lines.append(f"  ⚠ {label_map['OENEG']}: TL/TA = {d.get('TLTA', 0):.4f}")
        if d.get("INTWO", 0) > 0:
            lines.append(f"  ⚠ {label_map['INTWO']}")
        if d.get("NITA", 0) < 0:
            lines.append(f"  ⚠ {label_map['NITA']}: {d.get('NITA', 0):.4f}")
        if d.get("CFO", 0) < 0:
            lines.append(f"  ⚠ {label_map['CFO']}: {d.get('CFO', 0):.4f}")
        if d.get("TLTA", 0) > 0.7:
            lines.append(f"  ⚠ {label_map['TLTA']}: {d.get('TLTA', 0):.4f}")

        return "\n".join(lines)

    def get_signals(self, result: AnalysisResult) -> list[str]:
        d = result.details
        signals = []
        if d.get("OENEG", 0) > 0:
            signals.append(f"资不抵债：总负债超过总资产（TL/TA = {d.get('TLTA', 0):.2%}）")
        if d.get("INTWO", 0) > 0:
            signals.append("连续两年亏损：持续经营能力面临重大不确定性")
        if d.get("NITA", 0) < -0.05:
            signals.append(f"净利润/总资产极低（{d.get('NITA', 0):.2%}）：主业严重亏损")
        if d.get("CFO", 0) < 0:
            signals.append("经营现金流不足以覆盖总负债：短期偿债压力巨大")
        return signals

    def score_to_probability(self, score: float) -> float:
        """O-Score: 分数越高越危险，<-5=0.0, >2=1.0"""
        return max(0.0, min(1.0, (score + 5.0) / 7.0))

    def data_requirements(self) -> list[str]:
        return [
            "total_assets", "total_assets_prev",
            "total_liabilities", "current_assets", "current_liabilities",
            "net_income", "net_income_prev", "cfo",
        ]
