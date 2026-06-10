"""Data Loader 数据加载器测试"""
import pytest
from pathlib import Path


class TestDataLoader:
    def test_cache_load_existing(self):
        """加载一个已知存在的缓存文件"""
        from data.loader import load_financial_data
        # 000538 (云南白药) 2017 应存在于缓存中
        try:
            data = load_financial_data("000538", 2017, cache_only=True)
        except FileNotFoundError:
            pytest.skip("缓存文件不存在，跳过")
        assert "revenue" in data
        assert data["revenue"] != 0

    def test_cache_only_missing_raises(self):
        """缓存不存在时应抛出 FileNotFoundError"""
        from data.loader import load_financial_data
        with pytest.raises(FileNotFoundError):
            load_financial_data("999999", 2099, cache_only=True)

    def test_prev_fields_present(self):
        """缓存数据应包含 _prev 字段"""
        from data.loader import load_financial_data
        try:
            data = load_financial_data("000538", 2017, cache_only=True)
        except FileNotFoundError:
            pytest.skip("缓存文件不存在，跳过")
        assert "revenue_prev" in data
        assert "total_assets_prev" in data

    def test_derived_fields_present(self):
        """派生字段应存在"""
        from data.loader import load_financial_data
        try:
            data = load_financial_data("000538", 2017, cache_only=True)
        except FileNotFoundError:
            pytest.skip("缓存文件不存在，跳过")
        assert "ebit" in data
        assert "sga_expense" in data

    def test_ticker_prefix_sh(self):
        """6 开头应为 sh 前缀"""
        from data.loader import _ticker_prefix
        assert _ticker_prefix("600518") == "sh"
        assert _ticker_prefix("688001") == "sh"

    def test_ticker_prefix_sz(self):
        """0/3 开头应为 sz 前缀"""
        from data.loader import _ticker_prefix
        assert _ticker_prefix("000538") == "sz"
        assert _ticker_prefix("002450") == "sz"
        assert _ticker_prefix("300104") == "sz"

    def test_to_float(self):
        """_to_float 应处理各种格式"""
        from data.loader import _to_float
        assert _to_float("1,000") == 1000.0
        assert _to_float("--") == 0.0
        assert _to_float("abc") == 0.0
        assert _to_float(3.14) == 3.14

    def test_multi_year(self):
        """load_multi_year 应返回多年数据"""
        from data.loader import load_multi_year
        result = load_multi_year("000538", [2016, 2017, 2018])
        # 至少应有部分年份的数据
        assert isinstance(result, dict)
