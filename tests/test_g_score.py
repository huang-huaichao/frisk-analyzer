"""G-Score (Mohanram) 分析器测试"""
import pytest
from analyzers.g_score import GScoreAnalyzer
from analyzers.base import AnalysisResult
from tests.fixtures.sample_data import HEALTHY_DATA, DISTRESSED_DATA, ZERO_DATA


class TestGScoreAnalyzer:
    def setup_method(self):
        self.analyzer = GScoreAnalyzer()

    def test_name_and_description(self):
        assert self.analyzer.name == "G-Score"
        assert "Mohanram" in self.analyzer.description

    def test_healthy_company(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert result.risk_level in ("Low Risk", "Medium Risk")

    def test_distressed_company(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        # 亏损公司应至少为 Medium Risk
        assert result.risk_level in ("Medium Risk", "High Risk")
        assert result.score < 5

    def test_score_range(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert 0 <= result.score <= 8

    def test_details_has_eight_indicators(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        expected_keys = {
            "G1_ROA_positive", "G2_CFO_positive", "G3_ROA_improving",
            "G4_CFO_efficiency_improving", "G5_RD_sustained",
            "G6_CapEx_sustained", "G7_SGA_sustained", "G8_Labor_investment",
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
        assert "G-Score" in explanation

    def test_data_requirements(self):
        reqs = self.analyzer.data_requirements()
        assert isinstance(reqs, list)
        assert "rd_expense" in reqs
        assert "capex" in reqs

    def test_get_signals_returns_list(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        signals = self.analyzer.get_signals(result)
        assert isinstance(signals, list)

    def test_get_signals_distressed(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        signals = self.analyzer.get_signals(result)
        assert len(signals) > 0

    def test_no_rd_data_graceful(self):
        """无研发费用数据时应保守给 0 分而不报错"""
        data = HEALTHY_DATA.copy()
        data["rd_expense"] = 0
        data["rd_expense_prev"] = 0
        result = self.analyzer.calculate(data)
        assert result.details["G5_RD_sustained"] == 0
