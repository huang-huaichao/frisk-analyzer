from __future__ import annotations
"""
core/registry.py — Analyzer 注册中心
统一管理所有已注册的分析器，支持动态增删
"""

from analyzers.base import Analyzer


class Registry:
    """
    Analyzer 注册中心

    使用方式：
        registry = Registry()
        registry.register(FScoreAnalyzer())
        registry.register(ZScoreAnalyzer())

        analyzer = registry.get("F-Score")
        all_analyzers = registry.list()
    """

    def __init__(self):
        self._analyzers: dict[str, Analyzer] = {}

    def register(self, analyzer: Analyzer, *, overwrite: bool = False) -> None:
        """注册一个分析器。若同名已存在，默认跳过。

        Args:
            analyzer: 待注册的分析器实例
            overwrite: 若为 True，则覆盖同名分析器；否则跳过
        """
        if not isinstance(analyzer, Analyzer):
            raise TypeError(f"只能注册 Analyzer 子类，收到：{type(analyzer)}")
        if analyzer.name in self._analyzers:
            if overwrite:
                self._analyzers[analyzer.name] = analyzer
            return
        self._analyzers[analyzer.name] = analyzer

    def unregister(self, name: str) -> None:
        """移除一个分析器"""
        if name not in self._analyzers:
            raise KeyError(f"[Registry] 未找到分析器：{name}")
        del self._analyzers[name]
        print(f"[Registry] 已移除：{name}")

    def get(self, name: str) -> Analyzer:
        """按名称获取分析器"""
        if name not in self._analyzers:
            raise KeyError(f"[Registry] 未找到分析器：{name}，已注册：{self.list()}")
        return self._analyzers[name]

    def list(self) -> list[str]:
        """返回所有已注册分析器名称"""
        return list(self._analyzers.keys())

    def all(self) -> list[Analyzer]:
        """返回所有已注册分析器实例"""
        return list(self._analyzers.values())

    def register_all(self, analyzers: list[Analyzer] | None = None) -> None:
        """
        批量注册分析器。若不传参数，自动发现 analyzers 包中所有子类。

        Args:
            analyzers: 待注册的 Analyzer 实例列表，None 时自动发现
        """
        if analyzers is None:
            from analyzers import discover_analyzers
            analyzers = [cls() for cls in discover_analyzers()]
        for analyzer in analyzers:
            self.register(analyzer)

    def __len__(self):
        return len(self._analyzers)

    def __repr__(self):
        return f"<Registry: {self.list()}>"
