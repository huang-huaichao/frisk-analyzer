"""C-Score (Piotroski & So) 分析器测试"""
import pytest
from analyzers.c_score import CScoreAnalyzer
from analyzers.base import AnalysisResult
from tests.fixtures.sample_data import HEALTHY_DATA, DISTRESSED_DATA, ZERO_DATA


class TestCScoreAnalyzer:
    def setup_method(self):
        self.analyzer = CScoreAnalyzer()

    def test_name_and_description(self):
        assert self.analyzer.name == "C-Score"
        assert "稳健性" in self.analyzer.description

    def test_healthy_company(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert result.risk_level in ("Low Risk", "Medium Risk")

    def test_distressed_company(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        assert result.risk_level in ("Medium Risk", "High Risk")

    def test_score_range(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert 0 <= result.score <= 6

    def test_details_has_six_indicators(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        expected_keys = {
            "C1_conservative_accruals", "C2_depreciation_accelerated",
            "C3_accruals_shrinking", "C4_core_earnings_improving",
            "C5_non_op_stable", "C6_AR_not_inflated",
        }
        assert set(result.details.keys()) == expected_keys

    def test_all_binary_details(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        for key, val in result.details.items():
            assert val in (0, 1), f"{key} should be binary, got {val}"

    def test_zero_division_safety(self):
        result = self.analyzer.calculate(ZERO_DATA)
        assert isinstance(result.score, (int, float))

    def test_missing_fields_graceful(self):
        result = self.analyzer.calculate({})
        assert isinstance(result.score, (int, float))

    def test_explain_returns_string(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        explanation = self.analyzer.explain(result)
        assert isinstance(explanation, str)
        assert "C-Score" in explanation

    def test_data_requirements(self):
        reqs = self.analyzer.data_requirements()
        assert isinstance(reqs, list)
        assert "depreciation" in reqs
        assert "operating_profit" in reqs

    def test_get_signals_returns_list(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        signals = self.analyzer.get_signals(result)
        assert isinstance(signals, list)

    def test_get_signals_distressed(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        signals = self.analyzer.get_signals(result)
        assert isinstance(signals, list)
