"""Ensemble 集成分析测试"""
import pytest
from research.ensemble_analysis import majority_vote, weighted_vote
from analyzers.base import AnalysisResult
from core.engine import Engine


class TestMajorityVote:
    def test_all_high_risk(self, full_registry, distressed_data):
        engine = Engine(full_registry)
        results = engine.run(distressed_data)
        v1 = majority_vote(results)
        assert v1["overall"] == "High Risk"
        assert "votes" in v1
        assert "counts" in v1

    def test_all_low_risk(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data)
        v1 = majority_vote(results)
        assert v1["overall"] == "Low Risk"

    def test_single_analyzer(self):
        """单个分析器仍可投票"""
        r = AnalysisResult(analyzer_name="Test", score=0, risk_level="High Risk",
                           details={}, explanation="")
        v1 = majority_vote({"Test": r})
        assert v1["overall"] == "High Risk"

    def test_method_label(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data)
        v1 = majority_vote(results)
        assert v1["method"] == "Majority Vote (V1)"


class TestWeightedVote:
    def test_default_equal_weights(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data)
        v2 = weighted_vote(results)
        assert "composite_score" in v2
        assert "weights_used" in v2
        # 均等权重
        n = len(results)
        for name, wt in v2["weights_used"].items():
            assert abs(wt - 1.0 / n) < 1e-6

    def test_custom_weights(self, full_registry, healthy_data):
        engine = Engine(full_registry)
        results = engine.run(healthy_data)
        custom = {"F-Score": 0.5, "Z-Score": 0.3, "M-Score": 0.2}
        v2 = weighted_vote(results, weights=custom)
        assert v2["method"] == "Weighted Vote (V2)"

    def test_high_risk_distressed(self, full_registry, distressed_data):
        engine = Engine(full_registry)
        results = engine.run(distressed_data)
        v2 = weighted_vote(results)
        assert v2["overall"] == "High Risk"

    def test_single_analyzer(self):
        r = AnalysisResult(analyzer_name="Test", score=0, risk_level="Low Risk",
                           details={}, explanation="")
        v2 = weighted_vote({"Test": r})
        assert v2["overall"] == "Low Risk"
        assert abs(v2["weights_used"]["Test"] - 1.0) < 1e-6
