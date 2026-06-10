"""
scripts/run_validation.py — 验证脚本入口

用法：
    python scripts/run_validation.py --temporal     # 时间维度验证
    python scripts/run_validation.py --cv           # 5 折交叉验证
    python scripts/run_validation.py --bootstrap    # Bootstrap 置信区间
    python scripts/run_validation.py --all          # 全部运行
"""
from __future__ import annotations

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "intermediate_results"


def run_temporal():
    """运行时间维度验证"""
    from research.temporal_validation import run_temporal_validation, generate_temporal_report

    print("\n" + "=" * 60)
    print("  时间维度验证 — 暴雷前 1/2/3 年检出能力")
    print("=" * 60)

    t0 = time.time()
    results = run_temporal_validation()
    report = generate_temporal_report(results)

    out_path = OUTPUT_DIR / "12_temporal_validation.md"
    out_path.write_text(report, encoding="utf-8")

    elapsed = time.time() - t0
    print(f"\n  ✅ 时间验证完成 ({elapsed:.0f}s)")
    print(f"  报告: {out_path}")
    print("\n" + report)


def run_cv():
    """运行 5 折交叉验证"""
    from research.cross_validation import run_5fold_cv, generate_cv_report

    print("\n" + "=" * 60)
    print("  5 折公司级交叉验证")
    print("=" * 60)

    t0 = time.time()
    results = run_5fold_cv(n_folds=5, seed=42)
    report = generate_cv_report(results)

    out_path = OUTPUT_DIR / "11_cross_validation.md"
    out_path.write_text(report, encoding="utf-8")

    elapsed = time.time() - t0
    print(f"\n  ✅ 5 折交叉验证完成 ({elapsed:.0f}s)")
    print(f"  报告: {out_path}")
    print("\n" + report)


def run_bootstrap():
    """运行 Bootstrap 置信区间"""
    from research.bootstrap import bootstrap_ci, generate_bootstrap_report

    print("\n" + "=" * 60)
    print("  Bootstrap 置信区间")
    print("=" * 60)

    t0 = time.time()
    results = bootstrap_ci(n_boot=1000, seed=42)
    report = generate_bootstrap_report(results)

    out_path = OUTPUT_DIR / "13_bootstrap_ci.md"
    out_path.write_text(report, encoding="utf-8")

    elapsed = time.time() - t0
    print(f"\n  ✅ Bootstrap CI 完成 ({elapsed:.0f}s)")
    print(f"  报告: {out_path}")
    print("\n" + report)


def main():
    parser = argparse.ArgumentParser(description="FRISK Analyzer 验证脚本")
    parser.add_argument("--temporal", action="store_true", help="时间维度验证")
    parser.add_argument("--cv", action="store_true", help="5 折交叉验证")
    parser.add_argument("--bootstrap", action="store_true", help="Bootstrap 置信区间")
    parser.add_argument("--all", action="store_true", help="全部运行")
    args = parser.parse_args()

    if not any([args.temporal, args.cv, args.bootstrap, args.all]):
        parser.print_help()
        return

    if args.all or args.temporal:
        run_temporal()

    if args.all or args.cv:
        run_cv()

    if args.all or args.bootstrap:
        run_bootstrap()

    print("\n" + "=" * 60)
    print("  所有验证完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
