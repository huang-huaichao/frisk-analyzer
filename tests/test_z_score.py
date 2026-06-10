"""Z-Score 分析器测试"""
import pytest
from analyzers.z_score import ZScoreAnalyzer
from analyzers.base import AnalysisResult
from tests.fixtures.sample_data import HEALTHY_DATA, DISTRESSED_DATA, ZERO_DATA


class TestZScoreAnalyzer:
    def setup_method(self):
        self.analyzer = ZScoreAnalyzer()

    def test_name_and_description(self):
        assert self.analyzer.name == "Z-Score"
        assert len(self.analyzer.description) > 0

    def test_healthy_company_low_risk(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert result.risk_level == "Low Risk"
        assert result.score > 2.99
        assert result.analyzer_name == "Z-Score"

    def test_distressed_company_high_risk(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        assert result.risk_level == "High Risk"
        assert result.score < 1.81

    def test_score_is_numeric(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert isinstance(result.score, (int, float))

    def test_details_has_z_score(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert "z_score" in result.details
        assert result.details["z_score"] == result.score

    def test_details_has_five_factors(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        factor_keys = [k for k in result.details if k != "z_score"]
        assert len(factor_keys) == 5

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
        assert "Z-Score" in explanation

    def test_data_requirements(self):
        reqs = self.analyzer.data_requirements()
        assert isinstance(reqs, list)
        assert "total_assets" in reqs

    def test_get_signals_returns_list(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        signals = self.analyzer.get_signals(result)
        assert isinstance(signals, list)

    def test_get_signals_distressed(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        signals = self.analyzer.get_signals(result)
        assert len(signals) > 0

    def test_hand_computed_value(self):
        """手工验证 Z-Score 计算"""
        d = HEALTHY_DATA
        ta = d["total_assets"]  # 10000
        wc = d["current_assets"] - d["current_liabilities"]  # 5000-2000=3000
        x1 = wc / ta  # 0.3
        x2 = d["retained_earnings"] / ta  # 3000/10000=0.3
        x3 = d["ebit"] / ta  # 1250/10000=0.125
        x4 = d["market_cap"] / d["total_liabilities"]  # 12000/4000=3.0
        x5 = d["revenue"] / ta  # 8000/10000=0.8
        expected_z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 0.999 * x5
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert abs(result.score - round(expected_z, 4)) < 0.01
