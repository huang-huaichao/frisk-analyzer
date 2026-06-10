"""
research/significance_test.py — 统计显著性检验
t 检验 + Mann-Whitney U 检验，验证暴雷组 vs 对照组评分差异是否显著
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from core.registry import Registry
from core.engine import Engine
from data.loader import load_financial_data
from datasets.distress import DISTRESS_SAMPLES
from datasets.control import CONTROL_SAMPLES


def run_significance_test(registry: Registry) -> pd.DataFrame:
    """
    收集所有样本的评分，对每个模型进行双样本检验。

    Returns:
        检验结果 DataFrame
    """
    engine = Engine(registry)
    distress_scores: dict[str, list] = {n: [] for n in registry.list()}
    control_scores:  dict[str, list] = {n: [] for n in registry.list()}

    for sample in DISTRESS_SAMPLES:
        ticker = sample["ticker"]
        for year in sample["data_years"]:
            try:
                data = load_financial_data(ticker, year, fetch_market_cap=False, cache_only=True)
                results = engine.run(data, ticker=ticker, year=year)
                for name, r in results.items():
                    distress_scores[name].append(r.score)
            except Exception:
                pass

    for sample in CONTROL_SAMPLES:
        ticker = sample["ticker"]
        for year in sample["data_years"]:
            try:
                data = load_financial_data(ticker, year, fetch_market_cap=False, cache_only=True)
                results = engine.run(data, ticker=ticker, year=year)
                for name, r in results.items():
                    control_scores[name].append(r.score)
            except Exception:
                pass

    rows = []
    for name in registry.list():
        d = distress_scores[name]
        c = control_scores[name]
        if len(d) < 2 or len(c) < 2:
            continue

        # t 检验
        t_stat, t_pval = stats.ttest_ind(d, c, equal_var=False)
        # Mann-Whitney U
        u_stat, u_pval = stats.mannwhitneyu(d, c, alternative="two-sided")

        rows.append({
            "Model":            name,
            "Distress Mean":    round(np.mean(d), 3),
            "Control Mean":     round(np.mean(c), 3),
            "Distress N":       len(d),
            "Control N":        len(c),
            "t-stat":           round(t_stat, 3),
            "t p-value":        round(t_pval, 4),
            "MW U-stat":        round(u_stat, 3),
            "MW p-value":       round(u_pval, 4),
            "Significant(p<0.05)": "✅" if min(t_pval, u_pval) < 0.05 else "❌",
        })

    df = pd.DataFrame(rows).set_index("Model")
    _print_significance(df)
    return df


def _print_significance(df: pd.DataFrame):
    print(f"\n{'='*60}")
    print("  统计显著性检验")
    print("  H₀：暴雷组与对照组评分均值无差异")
    print(f"{'='*60}")
    if df.empty:
        print("  样本量不足，无法进行检验（需各组至少 2 个样本）")
        print("  扩充样本后（30+30）可获得可靠检验结果")
    else:
        print(df.to_string())
    print()
