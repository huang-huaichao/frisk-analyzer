"""
analyzers — 风险分析器插件包

支持自动发现：discover_analyzers() 扫描包内所有 Analyzer 子类。
同时保留显式 import 以确保向后兼容。
"""
from __future__ import annotations

import importlib
import pkgutil
import sys

from analyzers.base import Analyzer, AnalysisResult


def discover_analyzers() -> list[type[Analyzer]]:
    """
    自动发现 analyzers 包中所有 Analyzer 子类。

    Returns:
        Analyzer 子类列表（不含基类本身）
    """
    analyzers = []
    package = sys.modules[__name__]
    package_path = getattr(package, "__path__", [])
    for _importer, modname, _ispkg in pkgutil.iter_modules(package_path):
        if modname == "base":
            continue
        try:
            module = importlib.import_module(f"analyzers.{modname}")
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (isinstance(attr, type)
                        and issubclass(attr, Analyzer)
                        and attr is not Analyzer):
                    analyzers.append(attr)
        except Exception as e:
            print(f"[analyzers] 跳过 {modname}：{e}")
    return analyzers


# 显式 import — 向后兼容
from analyzers.f_score import FScoreAnalyzer
from analyzers.z_score import ZScoreAnalyzer
from analyzers.m_score import MScoreAnalyzer
from analyzers.o_score import OScoreAnalyzer
from analyzers.g_score import GScoreAnalyzer
from analyzers.c_score import CScoreAnalyzer

# 校准版分析器（Phase 2B）
from analyzers.f_score_calibrated import FScoreCalibratedAnalyzer
from analyzers.z_score_calibrated import ZScoreCalibratedAnalyzer
from analyzers.m_score_calibrated import MScoreCalibratedAnalyzer
from analyzers.o_score_calibrated import OScoreCalibratedAnalyzer
from analyzers.g_score_calibrated import GScoreCalibratedAnalyzer
from analyzers.c_score_calibrated import CScoreCalibratedAnalyzer

# A 股专属模型（Phase 3）
from analyzers.as_score import ASScoreAnalyzer
from analyzers.as_score_calibrated import ASScoreCalibratedAnalyzer

# 7 模型集成系统（Phase 4）
from analyzers.ensemble import FRISKEnsembleAnalyzer

__all__ = [
    "Analyzer", "AnalysisResult", "discover_analyzers",
    "FScoreAnalyzer", "ZScoreAnalyzer", "MScoreAnalyzer",
    "OScoreAnalyzer", "GScoreAnalyzer", "CScoreAnalyzer",
    "FScoreCalibratedAnalyzer", "ZScoreCalibratedAnalyzer",
    "MScoreCalibratedAnalyzer", "OScoreCalibratedAnalyzer",
    "GScoreCalibratedAnalyzer", "CScoreCalibratedAnalyzer",
    "ASScoreAnalyzer", "ASScoreCalibratedAnalyzer",
    "FRISKEnsembleAnalyzer",
]
