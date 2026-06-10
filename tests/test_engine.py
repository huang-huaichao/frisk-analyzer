"""Engine 执行器测试"""
import pytest
from core.engine import Engine
from core.registry import Registry
from analyzers.base import Analyzer, AnalysisResult
from analyzers import FScoreAnalyzer, ZScoreAnalyzer


class TestEngine:
    def test_run_all_analyzers(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data, ticker="TEST", year=2023)
        assert len(results) == len(full_registry)
        for name, r in results.items():
            assert r.ticker == "TEST"
            assert r.year == 2023
            assert r.explanation != ""

    def test_run_specific_analyzers(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data, analyzer_names=["F-Score", "Z-Score"])
        assert set(results.keys()) == {"F-Score", "Z-Score"}

    def test_partial_failure_continues(self, full_registry, healthy_data):
        """某个分析器失败时，其他分析器应继续执行"""
        class BrokenAnalyzer(Analyzer):
            name = "Broken"
            description = "broken for test"
            def calculate(self, data):
                raise ValueError("boom")
            def explain(self, result):
                return ""
            def data_requirements(self):
                return []

        full_registry.register(BrokenAnalyzer())
        engine = Engine(full_registry)
        results = engine.run(healthy_data)
        assert "Broken" not in results
        assert "F-Score" in results
        assert "Z-Score" in results

    def test_empty_registry(self, healthy_data):
        r = Registry()
        engine = Engine(r)
        results = engine.run(healthy_data)
        assert results == {}

    def test_ticker_and_year_set(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data, ticker="600518", year=2017)
        for r in results.values():
            assert r.ticker == "600518"
            assert r.year == 2017

    def test_explanation_populated(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data)
        for name, r in results.items():
            assert r.explanation != "", f"{name} explanation should not be empty"

    def test_print_risk_matrix(self, full_registry, healthy_data, capsys):
        engine = Engine(full_registry)
        results = engine.run(healthy_data, ticker="TEST", year=2023)
        engine.print_risk_matrix(results)
        output = capsys.readouterr().out
        assert "FRIS-AShare" in output
        assert "TEST" in output
