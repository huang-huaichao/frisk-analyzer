"""
analyzers/m_score.py — Beneish M-Score 分析器
基于 Beneish (1999)，8 个指标加权合成，检测财务操纵风险
M < -2.22 → 低操纵风险；M > -2.22 → 存在操纵可能
"""
from __future__ import annotations

from analyzers.base import Analyzer, AnalysisResult
import math


class MScoreAnalyzer(Analyzer):
    name = "M-Score"
    description = "Beneish (1999) 财务造假检测，8因子加权模型"

    # 原版阈值：<-2.22 Low, -2.22~-1.78 Medium, >-1.78 High
    default_thresholds = {"high": -2.22, "low": -1.78}

    # Beneish (1999) 原始回归系数
    WEIGHTS = {
        "DSRI":  0.920,
        "GMI":   0.528,
        "AQI":   0.404,
        "SGI":   0.892,
        "DEPI": -0.172,
        "SGAI":  0.115,
        "LVGI":  0.472,
        "TATA":  4.679,
    }
    INTERCEPT = -4.840
    HIGH_THRESHOLD = -1.78   # M > -1.78 → High Risk（更大概率存在操纵）
    LOW_THRESHOLD  = -2.22   # M < -2.22 → Low Risk（Beneish 原阈值）
    # 中间 -2.22 ~ -1.78 → Medium Risk（参考 Beneish 1999 敏感性分析）

    def calculate(self, data: dict) -> AnalysisResult:
        d = data

        def safe_div(a, b, fallback=1.0):
            return a / b if b and b != 0 else fallback

        # ── 计算 8 个指标 ──────────────────────────────────

        # DSRI: 应收账款指数（Days Sales Receivables Index）
        dsri_cur  = safe_div(d.get("accounts_receivable", 0), d.get("revenue", 1))
        dsri_prev = safe_div(d.get("accounts_receivable_prev", 0), d.get("revenue_prev", 1))
        DSRI = safe_div(dsri_cur, dsri_prev)

        # GMI: 毛利率指数（Gross Margin Index）
        gm_cur  = safe_div(d.get("revenue", 0) - d.get("cogs", 0), d.get("revenue", 1))
        gm_prev = safe_div(d.get("revenue_prev", 0) - d.get("cogs_prev", 0), d.get("revenue_prev", 1))
        GMI = safe_div(gm_prev, gm_cur)

        # AQI: 资产质量指数（Asset Quality Index）
        aq_cur  = 1 - safe_div(
            d.get("current_assets", 0) + d.get("ppe", 0),
            d.get("total_assets", 1)
        )
        aq_prev = 1 - safe_div(
            d.get("current_assets_prev", 0) + d.get("ppe_prev", 0),
            d.get("total_assets_prev", 1)
        )
        AQI = safe_div(aq_cur, aq_prev)

        # SGI: 营收增长指数（Sales Growth Index）
        SGI = safe_div(d.get("revenue", 0), d.get("revenue_prev", 1))

        # DEPI: 折旧指数（Depreciation Index）
        depr_rate_cur  = safe_div(d.get("depreciation", 0),
                                  d.get("depreciation", 0) + d.get("ppe", 1))
        depr_rate_prev = safe_div(d.get("depreciation_prev", 0),
                                  d.get("depreciation_prev", 0) + d.get("ppe_prev", 1))
        DEPI = safe_div(depr_rate_prev, depr_rate_cur)

        # SGAI: 销售管理费用指数（SGA Index）
        sga_cur  = safe_div(d.get("sga_expense", 0), d.get("revenue", 1))
        sga_prev = safe_div(d.get("sga_expense_prev", 0), d.get("revenue_prev", 1))
        SGAI = safe_div(sga_cur, sga_prev)

        # LVGI: 杠杆指数（Leverage Index）
        lev_cur  = safe_div(
            d.get("long_term_debt", 0) + d.get("current_liabilities", 0),
            d.get("total_assets", 1)
        )
        lev_prev = safe_div(
            d.get("long_term_debt_prev", 0) + d.get("current_liabilities_prev", 0),
            d.get("total_assets_prev", 1)
        )
        LVGI = safe_div(lev_cur, lev_prev)

        # TATA: 应计项占总资产比（Total Accruals to Total Assets）
        TATA = safe_div(
            d.get("net_income", 0) - d.get("cfo", 0),
            d.get("total_assets", 1)
        )

        details = {
            "DSRI": round(DSRI, 4),
            "GMI":  round(GMI,  4),
            "AQI":  round(AQI,  4),
            "SGI":  round(SGI,  4),
            "DEPI": round(DEPI, 4),
            "SGAI": round(SGAI, 4),
            "LVGI": round(LVGI, 4),
            "TATA": round(TATA, 4),
        }

        m = (
            self.INTERCEPT
            + self.WEIGHTS["DSRI"] * DSRI
            + self.WEIGHTS["GMI"]  * GMI
            + self.WEIGHTS["AQI"]  * AQI
            + self.WEIGHTS["SGI"]  * SGI
            + self.WEIGHTS["DEPI"] * DEPI
            + self.WEIGHTS["SGAI"] * SGAI
            + self.WEIGHTS["LVGI"] * LVGI
            + self.WEIGHTS["TATA"] * TATA
        )
        details["m_score"] = round(m, 4)

        # M-Score 阈值方向与其他模型相反：分数越高越危险
        # _classify 默认是 score >= high → Low, score < low → High
        # M-Score: m > -1.78 → High, m < -2.22 → Low
        # 需要反转：用 -m 来分类
        if m > self._thresholds.get("low", -1.78):
            risk_level = "High Risk"
        elif m < self._thresholds.get("high", -2.22):
            risk_level = "Low Risk"
        else:
            risk_level = "Medium Risk"

        return AnalysisResult(
            analyzer_name=self.name,
            score=round(m, 4),
            risk_level=risk_level,
            details=details,
            explanation="",
        )

    def explain(self, result: AnalysisResult) -> str:
        m = result.score
        d = result.details
        lines = [f"M-Score: {m:.2f}  →  {result.risk_level}"]
        lines.append(f"  临界值：< -2.22 低风险 | -2.22~-1.78 中等风险 | > -1.78 高风险")

        label_map = {
            "DSRI": "应收账款增速异常（收入确认质量低）",
            "GMI":  "毛利率下滑（掩盖成本问题）",
            "AQI":  "资产质量恶化",
            "SGI":  "营收异常高增",
            "DEPI": "折旧放缓（延迟费用确认）",
            "SGAI": "销管费用激增",
            "LVGI": "杠杆快速上升",
            "TATA": "高应计项（利润水分大）",
        }
        warn_thresholds = {
            "DSRI": 1.3,  "GMI": 1.1,  "AQI": 1.1,
            "SGI":  1.3,  "DEPI": 1.1, "SGAI": 1.1,
            "LVGI": 1.1,  "TATA": 0.05,
        }

        for key, threshold in warn_thresholds.items():
            val = d.get(key, 0)
            if val > threshold:
                lines.append(f"  ⚠ {label_map.get(key, key)}: {val:.4f}")

        return "\n".join(lines)

    def data_requirements(self) -> list[str]:
        return [
            "accounts_receivable", "accounts_receivable_prev",
            "revenue", "revenue_prev",
            "cogs", "cogs_prev",
            "current_assets", "current_assets_prev",
            "ppe", "ppe_prev",
            "total_assets", "total_assets_prev",
            "depreciation", "depreciation_prev",
            "sga_expense", "sga_expense_prev",
            "long_term_debt", "long_term_debt_prev",
            "current_liabilities", "current_liabilities_prev",
            "net_income", "cfo",
        ]

    def get_signals(self, result: AnalysisResult) -> list[str]:
        d = result.details
        signals = []
        if d.get("DSRI", 1) > 1.3:
            signals.append(
                f"DSRI={d['DSRI']:.2f}：应收账款增速显著快于营收，收入确认存疑"
            )
        if d.get("TATA", 0) > 0.05:
            signals.append(
                f"TATA={d['TATA']:.4f}：应计利润占比高，盈利含金量低"
            )
        if d.get("SGI", 1) > 1.4 and d.get("GMI", 1) > 1.1:
            signals.append("营收高增但毛利率下滑：增收不增利，可能存在虚增收入")
        return signals

    def score_to_probability(self, score: float) -> float:
        """M-Score: 分数越高越危险，<-4=0.0风险, >0=1.0风险"""
        return max(0.0, min(1.0, (score + 4.0) / 4.0))
