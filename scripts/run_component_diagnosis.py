"""
scripts/run_component_diagnosis.py — Phase 2A 成分分解诊断运行器

在训练集(84家: 42暴雷+42对照)上运行成分分解诊断，
输出因子级分析报告至 intermediate_results/03_component_diagnosis.md。

用法：
    python scripts/run_component_diagnosis.py
"""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core import Registry
from research.component_diagnosis import diagnose_all_models, get_calibration_guidance


def main():
    print("=" * 70)
    print("  Phase 2A: 成分分解诊断")
    print("  训练集: 84 家 (42 暴雷 + 42 对照), 252 条年观测")
    print("=" * 70)

    # 1. 初始化
    registry = Registry()
    registry.register_all()

    # 2. 执行诊断
    results = diagnose_all_models(registry)

    # 3. 输出校准建议摘要
    print("\n" + "=" * 70)
    print("  Phase 2B 校准建议摘要")
    print("=" * 70)

    guidance = get_calibration_guidance(results)

    for model_name, g in guidance.items():
        print(f"\n  {model_name}:")
        if g["driving_factors"]:
            print(f"    驱动因子: {', '.join(g['driving_factors'][:5])}")
        if g["interfering_factors"]:
            print(f"    干扰因子: {', '.join(g['interfering_factors'])}")
        if g["outlier_factors"]:
            for of in g["outlier_factors"]:
                print(f"    异常值: {of['factor']} — {of['reason']}")
        if not g["has_interfering"]:
            print("    ✅ 无干扰因子")

    print("\n" + "=" * 70)
    print("  Phase 2A 完成！请查看 intermediate_results/03_component_diagnosis.md")
    print("=" * 70)


if __name__ == "__main__":
    main()
