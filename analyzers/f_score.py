"""
analyzers/f_score.py — Piotroski F-Score 分析器
基于 Piotroski (2000)，9 项二值指标，总分 0~9
"""
from __future__ import annotations

from analyzers.base import Analyzer, AnalysisResult


class FScoreAnalyzer(Analyzer):
    name = "F-Score"
    description = "Piotroski (2000) 财务质量评分，9项二值指标，识别财务恶化风险"

    # 原版阈值：≥7 Low, 4-6 Medium, ≤3 High
    default_thresholds = {"high": 7, "low": 4}

    def calculate(self, data: dict) -> AnalysisResult:
        d = data  # 简写
        details = {}

        # ── 盈利能力 (Profitability) ──────────────────────
        # F1: ROE > 0（净利润/净资产，修复：原版用 ROA）
        roe = d.get("net_income", 0) / max(d.get("total_equity", 1), 1)
        details["F1_ROE_positive"] = 1 if roe > 0 else 0

        # F2: 经营现金流 > 0
        details["F2_CFO_positive"] = 1 if d.get("cfo", 0) > 0 else 0

        # F3: 应计项：CFO > 净利润（现金质量高）
        details["F3_accrual_quality"] = (
            1 if d.get("cfo", 0) > d.get("net_income", 0) else 0
        )

        # ── 杠杆 / 流动性 (Leverage / Liquidity) ─────────
        # F4: 长期负债率下降（同比）
        lt_ratio_cur  = d.get("long_term_debt", 0) / max(d.get("total_assets", 1), 1)
        lt_ratio_prev = d.get("long_term_debt_prev", 0) / max(d.get("total_assets_prev", 1), 1)
        details["F4_leverage_down"] = 1 if lt_ratio_cur < lt_ratio_prev else 0

        # F5: 流动比率上升（同比）
        cr_cur  = d.get("current_assets", 0) / max(d.get("current_liabilities", 1), 1)
        cr_prev = d.get("current_assets_prev", 0) / max(d.get("current_liabilities_prev", 1), 1)
        details["F5_liquidity_up"] = 1 if cr_cur > cr_prev else 0

        # F6: 未增发新股（股本未扩大）
        details["F6_no_dilution"] = (
            1 if d.get("shares_outstanding", 0) <= d.get("shares_outstanding_prev", 0) else 0
        )

        # ── 运营效率 (Operating Efficiency) ──────────────
        # F7: 毛利率上升（同比）
        gm_cur  = (d.get("revenue", 0) - d.get("cogs", 0)) / max(d.get("revenue", 1), 1)
        gm_prev = (d.get("revenue_prev", 0) - d.get("cogs_prev", 0)) / max(d.get("revenue_prev", 1), 1)
        details["F7_gross_margin_up"] = 1 if gm_cur > gm_prev else 0

        # F8: 资产周转率上升（同比）
        at_cur  = d.get("revenue", 0) / max(d.get("total_assets", 1), 1)
        at_prev = d.get("revenue_prev", 0) / max(d.get("total_assets_prev", 1), 1)
        details["F8_asset_turnover_up"] = 1 if at_cur > at_prev else 0

        # F9: 总资产上升（同比）
        details["F9_asset_growth"] = (
            1 if d.get("total_assets", 0) > d.get("total_assets_prev", 0) else 0
        )

        score = sum(details.values())
        risk_level = self._classify(score)

        result = AnalysisResult(
            analyzer_name=self.name,
            score=score,
            risk_level=risk_level,
            details=details,
            explanation="",  # 由 explain() 填充
        )
        return result

    def explain(self, result: AnalysisResult) -> str:
        d = result.details
        score = result.score
        lines = []

        lines.append(f"F-Score: {int(score)}/9  →  {result.risk_level}")

        # 列出失分项
        failed = [k for k, v in d.items() if v == 0]
        if failed:
            label_map = {
                "F1_ROE_positive":      "ROE 为负（盈利能力弱）",
                "F2_CFO_positive":      "经营现金流为负",
                "F3_accrual_quality":   "应计项高（现金质量低）",
                "F4_leverage_down":     "长期负债率上升（杠杆增加）",
                "F5_liquidity_up":      "流动比率下降（流动性恶化）",
                "F6_no_dilution":       "存在增发（摊薄股东价值）",
                "F7_gross_margin_up":   "毛利率下滑",
                "F8_asset_turnover_up": "资产周转率下降",
                "F9_asset_growth":      "总资产收缩",
            }
            lines.append("失分项：")
            for f in failed:
                lines.append(f"  ✗ {label_map.get(f, f)}")

        return "\n".join(lines)

    def get_signals(self, result: AnalysisResult) -> list[str]:
        d = result.details
        signals = []
        if d.get("F3_accrual_quality", 1) == 0:
            signals.append("应计项高：净利润质量低，CFO 远低于净利润")
        if d.get("F2_CFO_positive", 1) == 0:
            signals.append("经营现金流为负：持续经营能力存疑")
        if d.get("F4_leverage_down", 1) == 0:
            signals.append("长期负债率上升：财务杠杆持续扩张")
        return signals

    def data_requirements(self) -> list[str]:
        return [
            "net_income", "total_equity", "total_assets", "cfo",
            "long_term_debt", "long_term_debt_prev",
            "total_assets_prev",
            "current_assets", "current_liabilities",
            "current_assets_prev", "current_liabilities_prev",
            "shares_outstanding", "shares_outstanding_prev",
            "revenue", "cogs", "revenue_prev", "cogs_prev",
        ]

    def score_to_probability(self, score: float) -> float:
        """F-Score: 0分=1.0风险, 9分=0.0风险"""
        return max(0.0, min(1.0, 1.0 - score / 9.0))
