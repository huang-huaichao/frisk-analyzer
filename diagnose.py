"""
diagnose.py — CLI 入口
用法：
  python diagnose.py --ticker 600518 --year 2017
  python diagnose.py --ticker 600518 --years 2015 2016 2017  (时间序列)
  python diagnose.py --benchmark
  python diagnose.py --full-report
"""
from __future__ import annotations

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from analyzers import FScoreAnalyzer, ZScoreAnalyzer, MScoreAnalyzer
from core import Registry, Engine
from core.explanation import ExplanationEngine
from data.loader import load_financial_data
from research.case_study import run_case_study
from research.benchmark import run_benchmark
from research.significance_test import run_significance_test
from research.report_generator import generate_single_report, generate_series_report
from datasets.distress import DISTRESS_SAMPLES
from datasets.control import CONTROL_SAMPLES


def build_registry() -> Registry:
    registry = Registry()
    registry.register_all()  # 自动发现所有分析器
    return registry


def cmd_single(ticker: str, year: int, registry: Registry):
    """单股票单年度分析"""
    print(f"\n正在分析 {ticker} {year} 年财务数据...")
    data = load_financial_data(ticker, year)
    engine = Engine(registry)
    results = engine.run(data, ticker=ticker, year=year)

    # 完整报告（含风险矩阵、Ensemble 分析）
    report = generate_single_report(ticker, year, results)
    print(report)


def cmd_series(ticker: str, years: list[int], registry: Registry):
    """时间序列案例分析"""
    # 查找公司名
    all_samples = DISTRESS_SAMPLES + CONTROL_SAMPLES
    meta = next((s for s in all_samples if s["ticker"] == ticker), {})
    name = meta.get("name", "")
    distress_year = meta.get("distress_year")

    df = run_case_study(ticker, years, registry, company_name=name, distress_year=distress_year)
    report = generate_series_report(ticker, df, company_name=name, distress_year=distress_year)
    print(report)


def cmd_benchmark(registry: Registry):
    """模型对比基准"""
    run_benchmark(registry)


def cmd_significance(registry: Registry):
    """统计显著性检验"""
    run_significance_test(registry)


def cmd_full_report(registry: Registry):
    """完整研究报告：全部暴雷案例时间序列 + Benchmark + 检验"""
    print("\n" + "=" * 60)
    print("  FRIS-AShare 完整研究报告")
    print("=" * 60)

    # 1. 各暴雷案例时间序列
    for sample in DISTRESS_SAMPLES:
        cmd_series(sample["ticker"], sample["data_years"], registry)

    # 2. 对照组
    print("\n── 对照组分析 ──")
    for sample in CONTROL_SAMPLES:
        cmd_series(sample["ticker"], sample["data_years"], registry)

    # 3. Benchmark
    cmd_benchmark(registry)

    # 4. 显著性检验
    cmd_significance(registry)


def main():
    parser = argparse.ArgumentParser(
        description="FRIS-AShare — A股财务风险诊断系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python diagnose.py --ticker 600518 --year 2017
  python diagnose.py --ticker 600518 --years 2015 2016 2017
  python diagnose.py --benchmark
  python diagnose.py --full-report
        """,
    )
    parser.add_argument("--ticker",      help="股票代码，如 600518")
    parser.add_argument("--year",  type=int, help="报告年份，如 2017")
    parser.add_argument("--years", type=int, nargs="+", help="多年份时间序列")
    parser.add_argument("--benchmark",   action="store_true", help="运行模型对比基准")
    parser.add_argument("--significance",action="store_true", help="统计显著性检验")
    parser.add_argument("--full-report", action="store_true", help="输出完整研究报告")

    args = parser.parse_args()
    registry = build_registry()

    if args.full_report:
        cmd_full_report(registry)
    elif args.benchmark:
        cmd_benchmark(registry)
    elif args.significance:
        cmd_significance(registry)
    elif args.ticker and args.years:
        cmd_series(args.ticker, args.years, registry)
    elif args.ticker and args.year:
        cmd_single(args.ticker, args.year, registry)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
