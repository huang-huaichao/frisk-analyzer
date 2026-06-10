"""
tests/conftest.py — 共享 fixtures
"""
import pytest

from core.registry import Registry
from analyzers import (
    FScoreAnalyzer, ZScoreAnalyzer, MScoreAnalyzer,
    OScoreAnalyzer, GScoreAnalyzer, CScoreAnalyzer,
)


@pytest.fixture
def full_registry():
    """注册全部 6 个分析器的 Registry"""
    r = Registry()
    r.register(FScoreAnalyzer())
    r.register(ZScoreAnalyzer())
    r.register(MScoreAnalyzer())
    r.register(OScoreAnalyzer())
    r.register(GScoreAnalyzer())
    r.register(CScoreAnalyzer())
    return r


@pytest.fixture
def healthy_data():
    from tests.fixtures.sample_data import HEALTHY_DATA
    return HEALTHY_DATA.copy()


@pytest.fixture
def distressed_data():
    from tests.fixtures.sample_data import DISTRESSED_DATA
    return DISTRESSED_DATA.copy()


@pytest.fixture
def zero_data():
    from tests.fixtures.sample_data import ZERO_DATA
    return ZERO_DATA.copy()
