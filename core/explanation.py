"""
core/explanation.py — 风险解释引擎
跨模型整合解释，生成 Consensus 文本和重点风险信号
支持动态信号提取：通过 registry 调用各分析器的 get_signals()
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.registry import Registry

from analyzers.base import AnalysisResult


LEVEL_RANK = {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2}


class ExplanationEngine:
    """
    整合多个分析器的输出，生成跨模型风险解释和 Consensus 判断。
    """

    def consensus(self, results: dict[str, AnalysisResult], registry: Registry | None = None) -> dict:
        """
        计算多模型 Consensus。

        Args:
            results: {analyzer_name: AnalysisResult} 字典
            registry: 可选，用于动态提取信号。None 时使用内嵌基础逻辑。

        Returns:
            {
              "label":   "Strong Consensus / Conflict Detected",
              "overall": "High Risk / Medium Risk / Low Risk",
              "summary": "一句话中文摘要",
              "signals": ["关键风险信号列表"],
            }
        """
        if not results:
            return {}

        levels = [r.risk_level for r in results.values()]
        high  = levels.count("High Risk")
        med   = levels.count("Medium Risk")
        low   = levels.count("Low Risk")
        total = len(levels)

        # 整体风险等级：多数投票
        if high >= total / 2:
            overall = "High Risk"
        elif low >= total / 2:
            overall = "Low Risk"
        else:
            overall = "Medium Risk"

        # Consensus 标签
        if high == total:
            label   = "Strong Consensus ⚠️"
            summary = f"所有{total}个模型全部发出高风险预警，财务风险极高"
        elif low == total:
            label   = "Strong Consensus ✅"
            summary = f"所有{total}个模型均显示低风险，财务质量良好"
        elif high >= 2:
            label   = "Majority Warning ⚠️"
            summary = "多数模型发出高风险预警，建议重点核查"
        elif low >= 2:
            label   = "Majority Safe ✅"
            summary = "多数模型显示低风险，存在局部异常需关注"
        else:
            label   = "Conflict Detected ⚡"
            summary = "各模型信号分歧，需综合研判"

        # 收集关键风险信号
        signals = self._extract_signals(results, registry)

        return {
            "label":   label,
            "overall": overall,
            "summary": summary,
            "signals": signals,
        }

    def _extract_signals(self, results: dict[str, AnalysisResult], registry: Registry | None = None) -> list[str]:
        """
        从各分析器 details 中提取高优先级风险信号。

        优先使用 registry 动态调用各分析器的 get_signals()。
        若无 registry，回退到内嵌的 F/Z/M 基础逻辑以保持向后兼容。
        """
        # 动态路径：通过 registry 调用各分析器
        if registry is not None:
            signals = []
            for name, result in results.items():
                try:
                    analyzer = registry.get(name)
                    analyzer_signals = analyzer.get_signals(result)
                    signals.extend(analyzer_signals)
                except (KeyError, Exception):
                    pass
            return signals if signals else ["暂未检测到显著风险信号"]

        # 回退路径：内嵌 F/Z/M 基础逻辑（向后兼容）
        return self._extract_signals_fallback(results)

    def _extract_signals_fallback(self, results: dict[str, AnalysisResult]) -> list[str]:
        """内嵌的 F/Z/M 信号提取（向后兼容，无 registry 时使用）"""
        signals = []

        # F-Score 失分项
        if "F-Score" in results:
            r = results["F-Score"]
            d = r.details
            if d.get("F3_accrual_quality", 1) == 0:
                signals.append("应计项高：净利润质量低，CFO 远低于净利润")
            if d.get("F2_CFO_positive", 1) == 0:
                signals.append("经营现金流为负：持续经营能力存疑")
            if d.get("F4_leverage_down", 1) == 0:
                signals.append("长期负债率上升：财务杠杆持续扩张")

        # Z-Score 因子
        if "Z-Score" in results:
            r = results["Z-Score"]
            d = r.details
            if d.get("X1_working_capital_ratio", 0) < 0:
                signals.append("营运资本为负：短期流动性危机")
            if d.get("X3_ebit_ratio", 0) < 0.02:
                signals.append("EBIT/总资产极低：主业盈利能力薄弱")

        # M-Score 异常指标
        if "M-Score" in results:
            r = results["M-Score"]
            d = r.details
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

        return signals if signals else ["暂未检测到显著风险信号"]
