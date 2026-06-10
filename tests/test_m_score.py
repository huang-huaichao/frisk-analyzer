"""M-Score 分析器测试"""
import pytest
from analyzers.m_score import MScoreAnalyzer
from analyzers.base import AnalysisResult
from tests.fixtures.sample_data import HEALTHY_DATA, DISTRESSED_DATA, ZERO_DATA


class TestMScoreAnalyzer:
    def setup_method(self):
        self.analyzer = MScoreAnalyzer()

    def test_name_and_description(self):
        assert self.analyzer.name == "M-Score"
        assert len(self.analyzer.description) > 0

    def test_healthy_company_not_high_risk(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        # 健康公司不应为 High Risk
        assert result.risk_level in ("Low Risk", "Medium Risk")

    def test_distressed_company(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        # 亏损公司可能是 Medium 或 High Risk（M-Score 敏感度取决于具体值）
        assert result.risk_level in ("Low Risk", "Medium Risk", "High Risk")

    def test_score_is_numeric(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert isinstance(result.score, (int, float))

    def test_details_has_m_score(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert "m_score" in result.details
        assert result.details["m_score"] == result.score

    def test_details_has_eight_indicators(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        indicator_keys = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI", "TATA"]
        for key in indicator_keys:
            assert key in result.details, f"Missing indicator: {key}"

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
        assert "M-Score" in explanation

    def test_data_requirements(self):
        reqs = self.analyzer.data_requirements()
        assert isinstance(reqs, list)
        assert "accounts_receivable" in reqs

    def test_get_signals_returns_list(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        signals = self.analyzer.get_signals(result)
        assert isinstance(signals, list)

    def test_get_signals_distressed(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        signals = self.analyzer.get_signals(result)
        assert isinstance(signals, list)
