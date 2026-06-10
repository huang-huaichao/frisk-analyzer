"""
analyzers/g_score.py — Mohanram G-Score 分析器
基于 Mohanram (2005)，8 项二值指标，区分高质量成长型股票
总分 0~8，高分代表优质增长，低分代表增长质量堪忧

注：G5(R&D) 和 G6(CapEx) 字段依赖 loader 中的研发费用和资本支出映射。
    对于 2018 年前（中国未强制披露研发费用）的缓存数据，
    缺失字段按 0 处理，不加分（保守估计）。
"""
from __future__ import annotations

from analyzers.base import Analyzer, AnalysisResult


class GScoreAnalyzer(Analyzer):
    name = "G-Score"
    description = "Mohanram (2005) 成长型股票评分，8项二值指标，区分高质量增长"

    # 原版阈值：≥6 Low, 3-5 Medium, ≤2 High
    default_thresholds = {"high": 6, "low": 3}

    def calculate(self, data: dict) -> AnalysisResult:
        d = data
        details = {}

        def safe_div(a, b, fallback=0.0):
            return a / b if b and b != 0 else fallback

        ta = max(d.get("total_assets", 1), 1)
        ta_prev = max(d.get("total_assets_prev", 1), 1)
        revenue = max(d.get("revenue", 1), 1)
        revenue_prev = max(d.get("revenue_prev", 1), 1)

        # ── 盈利能力 ──────────────────────────────────────────

        # G1: ROA > 0（净利润/总资产）
        roa = safe_div(d.get("net_income", 0), ta)
        details["G1_ROA_positive"] = 1 if roa > 0 else 0

        # G2: 经营现金流 > 0
        details["G2_CFO_positive"] = 1 if d.get("cfo", 0) > 0 else 0

        # ── 盈利稳定性 ────────────────────────────────────────

        # G3: ROA 改善（当年 > 上年）
        roa_prev = safe_div(d.get("net_income_prev", 0), ta_prev)
        details["G3_ROA_improving"] = 1 if roa > roa_prev else 0

        # G4: CFO/TA 效率改善
        cfo_ta = safe_div(d.get("cfo", 0), ta)
        cfo_ta_prev = safe_div(d.get("cfo", 0), ta_prev)  # 当年CFO用上年TA近似
        details["G4_CFO_efficiency_improving"] = 1 if cfo_ta > cfo_ta_prev else 0

        # ── 投资活动 ──────────────────────────────────────────

        # G5: R&D 持续投入（研发费用 > 0 且研发/营收不下降）
        rd = d.get("rd_expense", 0)
        rd_prev = d.get("rd_expense_prev", 0)
        if rd > 0 and rd_prev > 0:
            rd_ratio = safe_div(rd, revenue)
            rd_ratio_prev = safe_div(rd_prev, revenue_prev)
            details["G5_RD_sustained"] = 1 if rd_ratio >= rd_ratio_prev else 0
        else:
            details["G5_RD_sustained"] = 0

        # G6: CapEx 持续投入（资本支出 > 0 且 CapEx/营收不下降）
        capex = d.get("capex", 0)
        capex_prev = d.get("capex_prev", 0)
        if capex > 0 and capex_prev > 0:
            capex_ratio = safe_div(capex, revenue)
            capex_ratio_prev = safe_div(capex_prev, revenue_prev)
            details["G6_CapEx_sustained"] = 1 if capex_ratio >= capex_ratio_prev else 0
        else:
            details["G6_CapEx_sustained"] = 0

        # G7: 销售/管理费用持续（SGA/营收不下降）
        sga = d.get("sga_expense", 0)
        sga_prev = d.get("sga_expense_prev", 0)
        sga_ratio = safe_div(sga, revenue)
        sga_ratio_prev = safe_div(sga_prev, revenue_prev)
        details["G7_SGA_sustained"] = 1 if sga_ratio >= sga_ratio_prev else 0

        # G8: 劳动力投入增长（以管理费用增长作为代理指标）
        admin = d.get("admin_expense", 0)
        admin_prev = d.get("admin_expense_prev", 0)
        details["G8_Labor_investment"] = 1 if admin > admin_prev else 0

        score = sum(details.values())
        risk_level = self._classify(score)

        return AnalysisResult(
            analyzer_name=self.name,
            score=score,
            risk_level=risk_level,
            details=details,
            explanation="",
        )

    def explain(self, result: AnalysisResult) -> str:
        d = result.details
        score = result.score
        lines = [f"G-Score: {int(score)}/8  →  {result.risk_level}"]

        label_map = {
            "G1_ROA_positive":              "ROA 为负（资产回报率低）",
            "G2_CFO_positive":              "经营现金流为负",
            "G3_ROA_improving":             "ROA 下滑（盈利能力恶化）",
            "G4_CFO_efficiency_improving":  "现金流效率下降",
            "G5_RD_sustained":              "研发投入不足或下降",
            "G6_CapEx_sustained":           "资本支出不足或下降",
            "G7_SGA_sustained":             "销售管理投入收缩",
            "G8_Labor_investment":          "管理费用下降（人力投入减少）",
        }

        failed = [k for k, v in d.items() if v == 0]
        if failed:
            lines.append("失分项：")
            for f in failed:
                lines.append(f"  ✗ {label_map.get(f, f)}")

        return "\n".join(lines)

    def get_signals(self, result: AnalysisResult) -> list[str]:
        d = result.details
        signals = []
        if d.get("G1_ROA_positive", 1) == 0:
            signals.append("ROA 为负：资产回报率低，增长缺乏盈利支撑")
        if d.get("G2_CFO_positive", 1) == 0:
            signals.append("经营现金流为负：增长质量堪忧，可能靠外部融资维持")
        if d.get("G5_RD_sustained", 1) == 0 and d.get("G6_CapEx_sustained", 1) == 0:
            signals.append("研发和资本支出双双不足：缺乏长期增长动力")
        return signals

    def score_to_probability(self, score: float) -> float:
        """G-Score: 0=1.0风险, 8=0.0风险"""
        return max(0.0, min(1.0, 1.0 - score / 8.0))

    def data_requirements(self) -> list[str]:
        return [
            "net_income", "net_income_prev",
            "total_assets", "total_assets_prev",
            "cfo",
            "revenue", "revenue_prev",
            "rd_expense", "rd_expense_prev",
            "capex", "capex_prev",
            "sga_expense", "sga_expense_prev",
            "admin_expense", "admin_expense_prev",
        ]
