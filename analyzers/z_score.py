"""
analyzers/z_score.py — Altman Z-Score 分析器
基于 Altman (1968)，Z = 1.2X1 + 1.4X2 + 3.3X3 + 0.6X4 + 0.999X5
"""
from __future__ import annotations

from analyzers.base import Analyzer, AnalysisResult


class ZScoreAnalyzer(Analyzer):
    name = "Z-Score"
    description = "Altman (1968) 破产风险评分，五因子线性模型"

    # 原版阈值：>2.99 Low, 1.81~2.99 Medium, <1.81 High
    default_thresholds = {"high": 2.99, "low": 1.81}

    # Altman 原版系数
    WEIGHTS = {
        "X1": 1.200,  # 营运资本 / 总资产
        "X2": 1.400,  # 留存收益 / 总资产
        "X3": 3.300,  # EBIT / 总资产
        "X4": 0.600,  # 市值 / 总负债
        "X5": 0.999,  # 营收 / 总资产
    }

    def calculate(self, data: dict) -> AnalysisResult:
        d = data
        ta = max(d.get("total_assets", 1), 1)  # 防止除零

        working_capital = d.get("current_assets", 0) - d.get("current_liabilities", 0)

        details = {
            "X1_working_capital_ratio": working_capital / ta,
            "X2_retained_earnings_ratio": d.get("retained_earnings", 0) / ta,
            "X3_ebit_ratio": d.get("ebit", 0) / ta,
            "X4_market_to_debt": (
                d.get("market_cap", 0) / max(d.get("total_liabilities", 1), 1)
            ),
            "X5_asset_turnover": d.get("revenue", 0) / ta,
        }

        z = (
            self.WEIGHTS["X1"] * details["X1_working_capital_ratio"]
            + self.WEIGHTS["X2"] * details["X2_retained_earnings_ratio"]
            + self.WEIGHTS["X3"] * details["X3_ebit_ratio"]
            + self.WEIGHTS["X4"] * details["X4_market_to_debt"]
            + self.WEIGHTS["X5"] * details["X5_asset_turnover"]
        )
        details["z_score"] = round(z, 4)

        risk_level = self._classify(z)

        return AnalysisResult(
            analyzer_name=self.name,
            score=round(z, 4),
            risk_level=risk_level,
            details=details,
            explanation="",
        )

    def explain(self, result: AnalysisResult) -> str:
        z = result.score
        d = result.details
        lines = [f"Z-Score: {z:.2f}  →  {result.risk_level}"]
        lines.append(f"  临界值：< 1.81 高风险 | 1.81~2.99 灰区 | > 2.99 低风险")

        # 找拉低分数的因子
        for key, val in d.items():
            if key == "z_score":
                continue
            if val < 0:
                label_map = {
                    "X1_working_capital_ratio":  "营运资本为负（短期流动性紧张）",
                    "X2_retained_earnings_ratio":"留存收益为负（累计亏损）",
                    "X3_ebit_ratio":             "EBIT 为负（主业亏损）",
                    "X4_market_to_debt":         "市值/负债比低（高杠杆）",
                    "X5_asset_turnover":         "资产周转率低（运营效率差）",
                }
                lines.append(f"  ⚠ {label_map.get(key, key)}: {val:.4f}")

        return "\n".join(lines)

    def data_requirements(self) -> list[str]:
        return [
            "current_assets", "current_liabilities",
            "retained_earnings", "ebit",
            "market_cap", "total_liabilities",
            "revenue", "total_assets",
        ]

    def get_signals(self, result: AnalysisResult) -> list[str]:
        d = result.details
        signals = []
        if d.get("X1_working_capital_ratio", 0) < 0:
            signals.append("营运资本为负：短期流动性危机")
        if d.get("X3_ebit_ratio", 0) < 0.02:
            signals.append(f"EBIT/总资产极低（{d.get('X3_ebit_ratio', 0):.2%}）：主业盈利能力薄弱")
        if d.get("X4_market_to_debt", 0) < 0.5:
            signals.append("市值/负债比低：杠杆水平偏高")
        return signals

    def score_to_probability(self, score: float) -> float:
        """Z-Score: 线性映射，<0=1.0风险, >4=0.0风险"""
        return max(0.0, min(1.0, 1.0 - score / 4.0))
