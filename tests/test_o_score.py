"""O-Score (Ohlson) 分析器测试"""
import pytest
import math
from analyzers.o_score import OScoreAnalyzer
from analyzers.base import AnalysisResult
from tests.fixtures.sample_data import HEALTHY_DATA, DISTRESSED_DATA, ZERO_DATA


class TestOScoreAnalyzer:
    def setup_method(self):
        self.analyzer = OScoreAnalyzer()

    def test_name_and_description(self):
        assert self.analyzer.name == "O-Score"
        assert "Ohlson" in self.analyzer.description

    def test_healthy_company_low_risk(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert result.risk_level == "Low Risk"
        assert result.score < -0.5

    def test_distressed_company_high_risk(self):
        result = self.analyzer.calculate(DISTRESSED_DATA)
        assert result.risk_level == "High Risk"
        assert result.score > 0.5

    def test_score_is_numeric(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert isinstance(result.score, (int, float))

    def test_details_has_o_score(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert "o_score" in result.details
        assert result.details["o_score"] == result.score

    def test_details_has_nine_factors(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        factor_keys = [k for k in result.details if k != "o_score"]
        assert len(factor_keys) == 9

    def test_zero_division_safety(self):
        result = self.analyzer.calculate(ZERO_DATA)
        assert isinstance(result.score, (int, float))
        # log(0) should not raise — uses max(ta, 1)
        assert math.isfinite(result.score)

    def test_missing_fields_graceful(self):
        result = self.analyzer.calculate({})
        assert isinstance(result.score, (int, float))

    def test_explain_returns_string(self):
        result = self.analyzer.calculate(HEALTHY_DATA)
        explanation = self.analyzer.explain(result)
        assert isinstance(explanation, str)
        assert "O-Score" in explanation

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

    def test_oeneg_indicator(self):
        """当总负债超过总资产时 OENEG=1"""
        # 构造资不抵债的数据
        data = DISTRESSED_DATA.copy()
        data["total_liabilities"] = 15000  # 超过 total_assets=10000
        result = self.analyzer.calculate(data)
        assert result.details["OENEG"] == 1.0

    def test_no_oeneg_when_solvent(self):
        """负债不超过资产时 OENEG=0"""
        result = self.analyzer.calculate(DISTRESSED_DATA)
        # DISTRESSED_DATA 中 TL=9000 < TA=10000
        assert result.details["OENEG"] == 0.0

    def test_intwo_indicator(self):
        """连续两年亏损时 INTWO=1"""
        result = self.analyzer.calculate(DISTRESSED_DATA)
        assert result.details["INTWO"] == 1.0

    def test_healthy_oeneg_zero(self):
        """健康公司 OENEG 应为 0"""
        result = self.analyzer.calculate(HEALTHY_DATA)
        assert result.details["OENEG"] == 0.0
