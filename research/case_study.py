"""
research/case_study.py — 案例分析
对单只股票进行多年时间序列分析，追踪风险信号的演变轨迹
"""
from __future__ import annotations

import pandas as pd
from core.registry import Registry
from core.engine import Engine
from data.loader import load_financial_data


def run_case_study(
    ticker: str,
    years: list[int],
    registry: Registry,
    company_name: str = "",
    distress_year: int | None = None,
    analyzer_names: list[str] | None = None,
) -> pd.DataFrame:
    """
    对指定股票逐年运行分析器，返回时间序列评分 DataFrame。

    Args:
        analyzer_names: 指定运行的分析器名称列表，None 时运行全部

    Returns:
        DataFrame，index=年份，columns=[F-Score, Z-Score, M-Score, ...]
    """
    engine = Engine(registry)
    rows = []

    for year in sorted(years):
        try:
            data = load_financial_data(ticker, year, fetch_market_cap=False, cache_only=True)
            results = engine.run(data, ticker=ticker, year=year,
                                analyzer_names=analyzer_names)
            row = {"year": year}
            for name, r in results.items():
                row[f"{name}_score"]      = r.score
                row[f"{name}_risk"]       = r.risk_level
            rows.append(row)
        except Exception as e:
            print(f"[CaseStudy] ⚠️  {ticker} {year} 年跳过：{e}")

    if not rows:
        print(f"[CaseStudy] ⚠️  {ticker} 无有效数据，跳过")
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("year")

    _print_case_study(df, ticker, company_name, distress_year)
    return df


def _print_case_study(
    df: pd.DataFrame,
    ticker: str,
    name: str,
    distress_year: int | None,
):
    if df.empty:
        return

    label = f"{name}（{ticker}）" if name else ticker
    print(f"\n{'='*60}")
    print(f"  案例分析：{label}")
    if distress_year:
        print(f"  暴雷年份：{distress_year}")
    print(f"{'='*60}")

    level_icon = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}

    # 找所有分析器名
    analyzers = sorted({c.split("_")[0] for c in df.columns if "_score" in c})

    # 表头
    header = f"{'年份':>6}"
    for a in analyzers:
        header += f"  {a:>10}  {'等级':>10}"
    print(header)
    print("-" * (6 + len(analyzers) * 24))

    for year, row in df.iterrows():
        line = f"{year:>6}"
        for a in analyzers:
            score = row.get(f"{a}_score", float("nan"))
            risk  = row.get(f"{a}_risk", "—")
            icon  = level_icon.get(risk, "⚪")
            if not pd.isna(score):
                line += f"  {score:>10.2f}  {icon} {risk:<8}"
            else:
                line += f"  {'N/A':>10}  {icon} {risk:<8}"
        print(line)

    print()
