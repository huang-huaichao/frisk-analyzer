from __future__ import annotations
"""
core/engine.py — 统一执行器
接收股票数据，调度所有已注册的分析器，汇总结果
"""

from core.registry import Registry
from analyzers.base import AnalysisResult


class Engine:
    """
    FRIS 统一执行器

    使用方式：
        engine = Engine(registry)
        results = engine.run(data, ticker="600004", year=2023)
        engine.print_risk_matrix(results)
    """

    def __init__(self, registry: Registry):
        self.registry = registry

    def run(
        self,
        data: dict,
        ticker: str | None = None,
        year: int | None = None,
        analyzer_names: list[str] | None = None,
    ) -> dict[str, AnalysisResult]:
        """
        对给定数据运行所有（或指定）分析器。

        Args:
            data: 标准化财务数据字典
            ticker: 股票代码（用于结果标注）
            year: 报告年份（用于结果标注）
            analyzer_names: 指定运行哪些分析器，None 表示全部

        Returns:
            {analyzer_name: AnalysisResult} 字典
        """
        targets = analyzer_names or self.registry.list()
        results: dict[str, AnalysisResult] = {}

        for name in targets:
            try:
                analyzer = self.registry.get(name)
                result = analyzer.calculate(data)
                result.ticker = ticker
                result.year = year
                result.explanation = analyzer.explain(result)
                results[name] = result
            except Exception as e:
                print(f"[Engine] ⚠️  {name} 计算失败：{e}")

        return results

    def print_risk_matrix(self, results: dict[str, AnalysisResult]) -> None:
        """在终端打印风险矩阵"""
        if not results:
            print("无结果可展示")
            return

        # 取第一个结果的 ticker / year 做标题
        sample = next(iter(results.values()))
        ticker = sample.ticker or "—"
        year = sample.year or "—"

        level_icon = {
            "Low Risk":    "🟢",
            "Medium Risk": "🟡",
            "High Risk":   "🔴",
        }

        width = 50
        print("┌" + "─" * width + "┐")
        print(f"│ {'FRIS-AShare 财务风险分析报告':<{width - 1}}│")
        print(f"│ 股票：{ticker:<10} 报告期：{year:<{width - 20}}│")
        print("├" + "─" * width + "┤")

        for name, result in results.items():
            icon = level_icon.get(result.risk_level, "⚪")
            line = f"  {name:<20} {result.risk_level:<14} {icon}"
            print(f"│{line:<{width}}│")

        print("├" + "─" * width + "┤")

        # 简单的 Consensus 逻辑
        levels = [r.risk_level for r in results.values()]
        high_count = levels.count("High Risk")
        low_count  = levels.count("Low Risk")

        if high_count == len(levels):
            consensus = "⚠️  Strong Consensus — 全面风险预警"
        elif low_count == len(levels):
            consensus = "✅ Strong Consensus — 财务状况健康"
        else:
            consensus = "⚠️  Conflict Detected — 信号存在分歧"

        print(f"│  Consensus: {consensus:<{width - 13}}│")
        print("├" + "─" * width + "┤")

        # 风险解释链
        print(f"│  {'风险解释链：':<{width - 1}}│")
        for name, result in results.items():
            if result.risk_level == "High Risk" and result.explanation:
                for line in result.explanation.split("\n")[:3]:
                    print(f"│    {line:<{width - 4}}│")

        print("└" + "─" * width + "┘")
