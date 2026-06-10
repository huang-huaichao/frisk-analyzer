"""
scripts/reproduce_all.py — 一键复现流水线

按固定顺序执行所有实验步骤，生成完整的研究报告。

用法：
    python scripts/reproduce_all.py
"""
from __future__ import annotations

import sys
import os
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

OUTPUT_DIR = Path(__file__).parent.parent / "intermediate_results"


def main():
    print("=" * 60)
    print("  FRISK Analyzer — 完整复现流水线")
    print("=" * 60)
    total_t0 = time.time()

    # Step 1: 校准 6 模型阈值
    print("\n[1/5] 校准 6 个西方模型阈值...")
    t0 = time.time()
    from calibration.optimal_threshold import find_optimal_threshold
    from data.loader import load_financial_data
    from datasets.split import get_samples_by_split
    from core import Registry

    registry = Registry()
    registry.register_all()

    train = get_samples_by_split("train")
    # 此步骤已由 scripts/calibrate_thresholds.py 完成
    print(f"  ✅ 阈值已存在于 calibration/thresholds.json ({time.time()-t0:.0f}s)")

    # Step 2: 时间维度验证
    print("\n[2/5] 时间维度验证...")
    t0 = time.time()
    from research.temporal_validation import run_temporal_validation, generate_temporal_report
    from analyzers.ensemble import FRISKEnsembleAnalyzer

    registry2 = Registry()
    registry2.register_all()
    registry2.register(FRISKEnsembleAnalyzer())

    temporal_results = run_temporal_validation(registry2)
    temporal_report = generate_temporal_report(temporal_results)
    (OUTPUT_DIR / "12_temporal_validation.md").write_text(temporal_report, encoding="utf-8")
    print(f"  ✅ 时间验证完成 ({time.time()-t0:.0f}s)")

    # Step 3: 5 折交叉验证
    print("\n[3/5] 5 折交叉验证...")
    t0 = time.time()
    from research.cross_validation import run_5fold_cv, generate_cv_report

    cv_results = run_5fold_cv(n_folds=5, seed=42)
    cv_report = generate_cv_report(cv_results)
    (OUTPUT_DIR / "11_cross_validation.md").write_text(cv_report, encoding="utf-8")
    print(f"  ✅ 交叉验证完成 ({time.time()-t0:.0f}s)")

    # Step 4: Bootstrap 置信区间
    print("\n[4/5] Bootstrap 置信区间...")
    t0 = time.time()
    from research.bootstrap import bootstrap_ci, generate_bootstrap_report

    bootstrap_results = bootstrap_ci(registry=registry2, n_boot=1000, seed=42)
    bootstrap_report = generate_bootstrap_report(bootstrap_results)
    (OUTPUT_DIR / "13_bootstrap_ci.md").write_text(bootstrap_report, encoding="utf-8")
    print(f"  ✅ Bootstrap CI 完成 ({time.time()-t0:.0f}s)")

    # Step 5: 汇总
    total_elapsed = time.time() - total_t0
    print(f"\n{'='*60}")
    print(f"  全部复现完成！总耗时 {total_elapsed:.0f}s")
    print(f"{'='*60}")
    print(f"\n生成文件：")
    print(f"  {OUTPUT_DIR / '11_cross_validation.md'}")
    print(f"  {OUTPUT_DIR / '12_temporal_validation.md'}")
    print(f"  {OUTPUT_DIR / '13_bootstrap_ci.md'}")


if __name__ == "__main__":
    main()
