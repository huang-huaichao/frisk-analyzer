from __future__ import annotations
"""
analyzers/base.py — Analyzer 抽象基类
所有分析器必须继承此类并实现核心方法。
支持可配置阈值（Phase 0A）和评分转概率（Phase 0B）。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class AnalysisResult:
    """统一的分析结果结构"""
    analyzer_name: str          # 分析器名称，如 "F-Score"
    score: float                # 原始评分
    risk_level: str             # "Low Risk" / "Medium Risk" / "High Risk"
    details: dict               # 各子指标明细
    explanation: str            # 风险解释文本
    year: int | None = None     # 报告期（年份）
    ticker: str | None = None   # 股票代码


class Analyzer(ABC):
    """
    FRIS Analyzer 抽象基类

    所有分析器（F-Score / Z-Score / M-Score 及未来扩展）
    必须继承此类，实现 calculate / explain / data_requirements。

    阈值机制：
      - 子类定义 default_thresholds 类属性（dict）
      - 实例化时可传入 thresholds 参数覆盖默认阈值
      - 调用 _classify(score) 使用当前阈值进行风险分级
      - 不传 thresholds 时行为与原版完全一致（向后兼容）
    """

    # 子类必须定义的类属性
    name: str = ""
    description: str = ""

    # 子类可选覆盖的默认阈值
    # 格式: {"high": float, "low": float}
    # high: 高于此值 → Low Risk; low: 低于此值 → High Risk
    # 对于二值分模型（F/G/C）: {"high": 7, "low": 4} 表示 ≥7 Low, ≤3 High
    # 对于连续分模型（Z/M/O）: {"high": 2.99, "low": 1.81}
    default_thresholds: dict = {}

    def __init__(self, thresholds: dict | None = None):
        """
        初始化分析器。

        Args:
            thresholds: 可选阈值覆盖，如 {"high": 2.5, "low": 1.0}
                       None 时使用 default_thresholds
        """
        self._thresholds = thresholds if thresholds is not None else self.default_thresholds.copy()

    def _classify(self, score: float) -> str:
        """
        根据当前阈值对评分进行风险分级。

        支持两种模式：
        1. 二值分模型（分数越高越好，如 F-Score 0-9）:
           score >= high → Low Risk
           score >= low  → Medium Risk
           else          → High Risk

        2. 连续分模型（分数有正有负，如 Z-Score, M-Score, O-Score）:
           score >= high → Low Risk
           score >= low  → Medium Risk
           else          → High Risk

        Args:
            score: 原始评分

        Returns:
            "Low Risk" / "Medium Risk" / "High Risk"
        """
        if not self._thresholds:
            # 无阈值定义时返回 Medium Risk（不应发生，但作为兜底）
            return "Medium Risk"

        high = self._thresholds.get("high")
        low = self._thresholds.get("low")

        if high is None or low is None:
            return "Medium Risk"

        if score >= high:
            return "Low Risk"
        elif score >= low:
            return "Medium Risk"
        else:
            return "High Risk"

    @abstractmethod
    def calculate(self, data: dict) -> AnalysisResult:
        """
        核心计算逻辑。

        Args:
            data: 标准化财务数据字典，字段由 data_requirements() 声明

        Returns:
            AnalysisResult 实例
        """
        pass

    @abstractmethod
    def explain(self, result: AnalysisResult) -> str:
        """
        生成可读的风险解释文本。

        Args:
            result: calculate() 返回的 AnalysisResult

        Returns:
            中文风险解释字符串
        """
        pass

    @abstractmethod
    def data_requirements(self) -> list[str]:
        """
        声明此分析器所需的数据字段名列表。
        用于数据层校验和文档生成。

        Returns:
            字段名列表，如 ["total_assets", "net_income", ...]
        """
        pass

    def get_signals(self, result: AnalysisResult) -> list[str]:
        """
        从分析结果中提取关键风险信号。

        子类可覆盖此方法以提供自定义信号提取逻辑。
        默认返回空列表。

        Args:
            result: calculate() 返回的 AnalysisResult

        Returns:
            风险信号字符串列表
        """
        return []

    def score_to_probability(self, score: float) -> float:
        """
        将原始评分转换为 0~1 的风险概率（越高越危险）。

        子类可覆盖此方法提供更精确的概率映射。
        默认实现基于阈值进行线性插值。

        Args:
            score: 原始评分

        Returns:
            风险概率（0.0 = 完全安全, 1.0 = 极度危险）
        """
        if not self._thresholds:
            return 0.5

        high = self._thresholds.get("high", 0)
        low = self._thresholds.get("low", 0)

        if high == low:
            return 0.5

        # 归一化到 0~1（分数越高越安全 → 概率越低）
        if score >= high:
            return 0.0
        elif score <= low:
            return 1.0
        else:
            return 1.0 - (score - low) / (high - low)

    @property
    def thresholds(self) -> dict:
        """当前使用的阈值"""
        return self._thresholds.copy()

    @thresholds.setter
    def thresholds(self, value: dict):
        """动态设置阈值"""
        self._thresholds = value

    def __repr__(self):
        return f"<Analyzer: {self.name}>"
