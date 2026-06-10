"""
analyzers/c_score.py — Piotroski & So C-Score 分析器
基于 Piotroski & So (2012)，6 项指标衡量会计稳健性（及时损失确认）
总分 0~6，高分代表会计稳健，低分代表盈余激进

注：A股数据粒度有限，部分指标采用代理变量实现。
"""
from __future__ import annotations

from analyzers.base import Analyzer, AnalysisResult


class CScoreAnalyzer(Analyzer):
    name = "C-Score"
    description = "Piotroski & So (2012) 会计稳健性评分，6项指标，衡量盈余质量与及时损失确认"

    # 原版阈值：≥5 Low, 3-4 Medium, ≤2 High
    default_thresholds = {"high": 5, "low": 3}

    def calculate(self, data: dict) -> AnalysisResult:
        d = data
        details = {}

        def safe_div(a, b, fallback=0.0):
            return a / b if b and b != 0 else fallback

        ta = max(d.get("total_assets", 1), 1)
        ta_prev = max(d.get("total_assets_prev", 1), 1)
        revenue = max(d.get("revenue", 1), 1)
        revenue_prev = max(d.get("revenue_prev", 1), 1)

        # ── C1: 应计项质量（CFO > NI → 保守） ───────────────
        cfo = d.get("cfo", 0)
        ni = d.get("net_income", 0)
        details["C1_conservative_accruals"] = 1 if cfo > ni else 0

        # ── C2: 折旧加速（折旧率上升 → 保守） ────────────────
        depr_rate = safe_div(d.get("depreciation", 0), ta)
        depr_rate_prev = safe_div(d.get("depreciation_prev", 0), ta_prev)
        details["C2_depreciation_accelerated"] = 1 if depr_rate > depr_rate_prev else 0

        # ── C3: 应计项缩小（NI-CFO 的绝对值下降） ────────────
        accruals = safe_div(ni - cfo, ta)
        ni_prev = d.get("net_income_prev", 0)
        cfo_prev_est = d.get("cfo", 0)  # 简化：用当年CFO近似
        accruals_prev = safe_div(ni_prev - cfo_prev_est, ta_prev)
        details["C3_accruals_shrinking"] = 1 if abs(accruals) < abs(accruals_prev) else 0

        # ── C4: 核心盈利质量改善 ─────────────────────────────
        # (revenue - cogs - sga) / revenue 上升 → 主业盈利占比改善
        core_margin = safe_div(
            d.get("revenue", 0) - d.get("cogs", 0) - d.get("sga_expense", 0),
            revenue,
        )
        core_margin_prev = safe_div(
            d.get("revenue_prev", 0) - d.get("cogs_prev", 0) - d.get("sga_expense_prev", 0),
            revenue_prev,
        )
        details["C4_core_earnings_improving"] = 1 if core_margin > core_margin_prev else 0

        # ── C5: 非营业利润占比不增加 ─────────────────────────
        # (revenue - operating_profit) / revenue 不增加 → 稳定
        non_op_ratio = safe_div(
            d.get("revenue", 0) - d.get("operating_profit", 0),
            revenue,
        )
        non_op_ratio_prev = safe_div(
            d.get("revenue_prev", 0) - max(d.get("operating_profit", 0), 0),
            revenue_prev,
        )
        details["C5_non_op_stable"] = 1 if non_op_ratio <= non_op_ratio_prev else 0

        # ── C6: 应收账款未膨胀 ──────────────────────────────
        # AR/revenue 增速 ≤ revenue 增速
        ar_ratio = safe_div(d.get("accounts_receivable", 0), revenue)
        ar_ratio_prev = safe_div(d.get("accounts_receivable_prev", 0), revenue_prev)
        details["C6_AR_not_inflated"] = 1 if ar_ratio <= ar_ratio_prev else 0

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
        lines = [f"C-Score: {int(score)}/6  →  {result.risk_level}"]

        label_map = {
            "C1_conservative_accruals":     "应计项激进（CFO < NI，利润含金量低）",
            "C2_depreciation_accelerated":  "折旧放缓（延迟费用确认）",
            "C3_accruals_shrinking":        "应计项扩大（盈余管理嫌疑）",
            "C4_core_earnings_improving":   "核心盈利质量下降",
            "C5_non_op_stable":             "非营业利润占比上升（盈利结构恶化）",
            "C6_AR_not_inflated":           "应收账款膨胀（收入确认激进展）",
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
        if d.get("C1_conservative_accruals", 1) == 0:
            signals.append("应计项激进：经营现金流低于净利润，利润质量存疑")
        if d.get("C6_AR_not_inflated", 1) == 0:
            signals.append("应收账款膨胀：收入确认可能过于激进")
        if d.get("C4_core_earnings_improving", 1) == 0 and d.get("C5_non_op_stable", 1) == 0:
            signals.append("核心盈利下滑且非营业利润上升：盈利结构恶化")
        return signals

    def score_to_probability(self, score: float) -> float:
        """C-Score: 0=1.0风险, 6=0.0风险"""
        return max(0.0, min(1.0, 1.0 - score / 6.0))

    def data_requirements(self) -> list[str]:
        return [
            "cfo", "net_income", "net_income_prev",
            "depreciation", "depreciation_prev",
            "total_assets", "total_assets_prev",
            "revenue", "revenue_prev",
            "cogs", "cogs_prev",
            "sga_expense", "sga_expense_prev",
            "operating_profit",
            "accounts_receivable", "accounts_receivable_prev",
        ]
