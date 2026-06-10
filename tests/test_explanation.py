"""ExplanationEngine 解释引擎测试"""
import pytest
from core.explanation import ExplanationEngine
from core.registry import Registry
from core.engine import Engine
from analyzers.base import AnalysisResult


class TestExplanationEngine:
    def test_consensus_all_high_risk(self, full_registry, distressed_data):
        engine = Engine(full_registry)
        results = engine.run(distressed_data)
        ee = ExplanationEngine()
        consensus = ee.consensus(results, registry=full_registry)
        assert consensus["overall"] == "High Risk"
        assert "label" in consensus
        assert "signals" in consensus

    def test_consensus_all_low_risk(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data)
        ee = ExplanationEngine()
        consensus = ee.consensus(results, registry=full_registry)
        assert consensus["overall"] == "Low Risk"

    def test_consensus_empty_results(self):
        ee = ExplanationEngine()
        assert ee.consensus({}) == {}

    def test_signals_extracted_with_registry(self, full_registry, distressed_data):
        """使用 registry 时，信号应从各分析器动态提取"""
        engine = Engine(full_registry)
        results = engine.run(distressed_data)
        ee = ExplanationEngine()
        consensus = ee.consensus(results, registry=full_registry)
        assert len(consensus["signals"]) > 0

    def test_signals_fallback_without_registry(self, full_registry, distressed_data):
        """不传 registry 时，使用内嵌的 F/Z/M 回退逻辑"""
        engine = Engine(full_registry)
        results = engine.run(distressed_data)
        ee = ExplanationEngine()
        consensus = ee.consensus(results)
        assert len(consensus["signals"]) > 0

    def test_consensus_label_strong_warning(self, full_registry, distressed_data):
        engine = Engine(full_registry)
        results = engine.run(distressed_data)
        ee = ExplanationEngine()
        consensus = ee.consensus(results, registry=full_registry)
        # 应包含 Consensus 或 Warning 关键字
        assert "Consensus" in consensus["label"] or "Warning" in consensus["label"]

    def test_consensus_has_summary(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data)
        ee = ExplanationEngine()
        consensus = ee.consensus(results, registry=full_registry)
        assert "summary" in consensus
        assert isinstance(consensus["summary"], str)
        assert len(consensus["summary"]) > 0

    def test_dynamic_model_count(self, full_registry, healthy_data):
        """summary 应反映实际模型数量而非硬编码"""
        engine = Engine(full_registry)
        results = engine.run(healthy_data)
        ee = ExplanationEngine()
        consensus = ee.consensus(results, registry=full_registry)
        # 应包含动态数字而非"三项"
        n = len(results)
        if "Strong Consensus" in consensus["label"]:
            assert str(n) in consensus["summary"]
