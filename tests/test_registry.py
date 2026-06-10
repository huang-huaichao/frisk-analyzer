"""Registry 注册中心测试"""
import pytest
from core.registry import Registry
from analyzers.base import Analyzer, AnalysisResult
from analyzers import (
    FScoreAnalyzer, ZScoreAnalyzer, MScoreAnalyzer,
    OScoreAnalyzer, GScoreAnalyzer, CScoreAnalyzer,
)


class TestRegistry:
    def test_register_and_get(self):
        r = Registry()
        r.register(FScoreAnalyzer())
        analyzer = r.get("F-Score")
        assert analyzer.name == "F-Score"

    def test_register_duplicate_skips(self):
        """重复注册同名分析器时应跳过，不报错"""
        r = Registry()
        r.register(FScoreAnalyzer())
        assert len(r) == 1
        r.register(FScoreAnalyzer())  # skip silently
        assert len(r) == 1

    def test_register_duplicate_overwrite(self):
        """使用 overwrite=True 时应覆盖"""
        r = Registry()
        r.register(FScoreAnalyzer())
        assert len(r) == 1
        r.register(FScoreAnalyzer(), overwrite=True)
        assert len(r) == 1

    def test_unregister(self):
        r = Registry()
        r.register(FScoreAnalyzer())
        r.unregister("F-Score")
        assert "F-Score" not in r.list()

    def test_unregister_nonexistent_raises(self):
        r = Registry()
        with pytest.raises(KeyError):
            r.unregister("NonExistent")

    def test_get_nonexistent_raises(self):
        r = Registry()
        with pytest.raises(KeyError):
            r.get("NonExistent")

    def test_list_returns_all_names(self, full_registry):
        names = full_registry.list()
        assert "F-Score" in names
        assert "Z-Score" in names
        assert "M-Score" in names
        assert "O-Score" in names
        assert "G-Score" in names
        assert "C-Score" in names
        assert len(names) == 6

    def test_all_returns_instances(self, full_registry):
        analyzers = full_registry.all()
        assert len(analyzers) == 6
        assert all(isinstance(a, Analyzer) for a in analyzers)

    def test_len(self, full_registry):
        assert len(full_registry) == 6

    def test_register_non_analyzer_raises(self):
        r = Registry()
        with pytest.raises(TypeError):
            r.register("not an analyzer")

    def test_register_all_explicit(self):
        r = Registry()
        r.register_all([
            FScoreAnalyzer(),
            ZScoreAnalyzer(),
        ])
        assert len(r) == 2

    def test_register_all_auto_discovery(self):
        r = Registry()
        r.register_all()
        assert len(r) >= 6
        assert "F-Score" in r.list()
        assert "O-Score" in r.list()

    def test_repr(self):
        r = Registry()
        r.register(FScoreAnalyzer())
        assert "F-Score" in repr(r)
