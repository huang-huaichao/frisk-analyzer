"""F-Score 分析器测试"""
import pytest
from analyzers.f_score import FScoreAnalyzer
from analyzers.base import AnalysisResult
from tests.fixtures.sample_data import HEALTHY_DATA, DISTRESSED_DATA, ZERO_DATA


class TestFScoreAnalyzer:
    def setup_method(self):
        self.analyzer = FScoreAnalyzer()

    def test_name_and_description(self):
        assert self.analyzer.name == "F-Score"
        assert len(self.analyzer.description) > 0

    def test_healthy_company_low_risk(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert result.risk_level == "Low Risk"
        assert result.score >= 7
        assert result.analyzer_name == "F-Score"

    def test_distressed_company_high_risk(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        assert result.risk_level == "High Risk"
        assert result.score <= 3

    def test_score_range(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert 0 <= result.score <= 9

    def test_details_keys(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        expected_keys = {
            "F1_ROE_positive", "F2_CFO_positive", "F3_accrual_quality",
            "F4_leverage_down", "F5_liquidity_up", "F6_no_dilution",
            "F7_gross_margin_up", "F8_asset_turnover_up", "F9_asset_growth",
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
        assert "F-Score" in explanation

    def test_data_requirements(self):
        reqs = self.analyzer.data_requirements()
        assert isinstance(reqs, list)
        assert "net_income" in reqs

    def test_get_signals_returns_list(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        signals = self.analyzer.get_signals(result)
        assert isinstance(signals, list)

    def test_get_signals_distressed(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        signals = self.analyzer.get_signals(result)
        assert isinstance(signals, list)
        # 亏损公司应有风险信号
        assert len(signals) > 0
