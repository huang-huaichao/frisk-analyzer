"""
scripts/calibrate_thresholds.py — Phase 2B 正式校准流水线

在 84 家训练集上执行正式校准（含经济学约束），在 36 家测试集上验证。
防前视偏差：训练集校准 → 测试集验证，绝不反馈调参。

用法：
    /opt/miniconda3/bin/python scripts/calibrate_thresholds.py
"""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from datetime import date
from pathlib import Path

from core import Registry, Engine
from calibration.optimal_threshold import (
    MODEL_DIRECTION,
    ORIGINAL_THRESHOLDS,
    collect_scores,
    calibrate_all_models,
    save_thresholds,
    print_calibration_report,
    _format_calibrated_threshold,
)
from datasets.split import split_train_test
from calibration.economic_constraints import get_model_constraints

# 中间结果输出路径
INTERMEDIATE_DIR = Path(__file__).parent.parent / "intermediate_results"
INTERMEDIATE_FILE = INTERMEDIATE_DIR / "05_calibration_84.md"


def main():
    print("=" * 70)
    print("  Phase 2B: 正式校准（84家训练集 + 36家测试集）")
    print("  经济学约束: 已启用（Phase 2A 诊断 + 文献依据）")
    print("=" * 70)

    # 1. 初始化
    registry = Registry()
    registry.register_all()

    # 2. 划分数据（严格隔离）
    print("\n[1/5] 划分训练集/测试集（公司级，防前视偏差）...")
    train_samples, test_samples = split_train_test(seed=42, train_ratio=0.7)

    td = sum(1 for s in train_samples if s["label"] == 1)
    tc = sum(1 for s in train_samples if s["label"] == 0)
    print(f"  训练集: {len(train_samples)} 家 (暴雷 {td} + 对照 {tc})")

    vd = sum(1 for s in test_samples if s["label"] == 1)
    vc = sum(1 for s in test_samples if s["label"] == 0)
    print(f"  测试集: {len(test_samples)} 家 (暴雷 {vd} + 对照 {vc}) — 仅验证，不参与校准")

    # 3. 收集训练集评分
    print("\n[2/5] 收集训练集评分（仅训练集！）...")
    train_records = collect_scores(registry, train_samples, cache_only=True)
    print(f"  收集到 {len(train_records)} 条评分记录")

    # 4. 校准（含经济学约束）
    print("\n[3/5] 执行阈值校准（Youden's J + 经济学约束）...")
    print("  经济学约束来源: Phase 2A 成分分解诊断 + 文献综述 #04")

    calibration_results = calibrate_all_models(
        registry, train_records, method="youden",
        apply_economic_constraints=True,
    )

    # 打印校准报告
    print_calibration_report(calibration_results)

    # 保存
    filepath = save_thresholds(
        calibration_results,
        n_train_distress=td,
        n_train_control=tc,
    )
    print(f"  校准结果已保存: {filepath}")

    # 5. 在测试集上验证（仅看效果，不反馈调参！）
    print("\n[4/5] 在测试集上验证（仅验证，不调参）...")
    test_records = collect_scores(registry, test_samples, cache_only=True)
    print(f"  测试集记录: {len(test_records)} 条")

    test_comparison = _evaluate_on_test(registry, test_records, calibration_results)

    # 6. 保存中间结果
    print("\n[5/5] 保存中间结果...")
    _save_intermediate_results(
        train_samples, test_samples, td, tc, vd, vc,
        train_records, test_records,
        calibration_results, test_comparison,
    )
    print(f"  中间结果已保存: {INTERMEDIATE_FILE}")

    print("\n" + "=" * 70)
    print("  Phase 2B 完成！")
    print("  下一步: Phase 2C (校准版分析器) 或 Phase 3 (AS-Score)")
    print("=" * 70)


def _evaluate_on_test(
    registry: Registry,
    test_records: list[dict],
    calibration_results: dict[str, dict],
) -> list[dict]:
    """在测试集上对比原版阈值 vs 校准阈值的分类效果（仅验证，不调参！）"""

    print(f"\n  {'模型':12s} | {'原版区分度':>10s} | {'校准区分度':>10s} | {'改进':>8s} | {'IQR过滤':>8s}")
    print("  " + "-" * 60)

    comparison = []

    for model_name in registry.list():
        scores_d = [r[model_name] for r in test_records if r["label"] == 1 and model_name in r]
        scores_c = [r[model_name] for r in test_records if r["label"] == 0 and model_name in r]

        if not scores_d or not scores_c:
            continue

        # 原版阈值
        orig = ORIGINAL_THRESHOLDS.get(model_name, {})
        orig_high = orig.get("high", 0)
        orig_low = orig.get("low", 0)
        orig_d_high = _count_high_risk(scores_d, model_name, orig_high, orig_low)
        orig_c_high = _count_high_risk(scores_c, model_name, orig_high, orig_low)
        orig_gap = orig_d_high / len(scores_d) * 100 - orig_c_high / len(scores_c) * 100

        # 校准阈值
        calib = calibration_results.get(model_name, {})
        if "error" in calib:
            print(f"  {model_name:12s} | {orig_gap:>+9.1f}% | {'ERROR':>10s} | {'—':>8s} | {'—':>8s}")
            comparison.append({
                "model": model_name, "orig_gap": orig_gap,
                "calib_gap": None, "improvement": None, "status": "error",
            })
            continue

        calib_high = calib.get("threshold_high", orig_high)
        calib_low = calib.get("threshold_low", orig_low)
        iqr_info = f"移除{calib.get('iqr_removed', 0)}条" if calib.get("iqr_removed", 0) > 0 else "无"

        calib_d_high = _count_high_risk(scores_d, model_name, calib_high, calib_low)
        calib_c_high = _count_high_risk(scores_c, model_name, calib_high, calib_low)
        calib_gap = calib_d_high / len(scores_d) * 100 - calib_c_high / len(scores_c) * 100

        improvement = calib_gap - orig_gap
        flag = "✅" if improvement > 10 else ("⚠️" if improvement > 0 else "❌")

        print(
            f"  {model_name:12s} | {orig_gap:>+9.1f}% | {calib_gap:>+9.1f}% "
            f"| {improvement:>+7.1f}% {flag} | {iqr_info}"
        )

        comparison.append({
            "model": model_name,
            "orig_gap": round(orig_gap, 1),
            "calib_gap": round(calib_gap, 1),
            "improvement": round(improvement, 1),
            "status": "ok" if improvement > 0 else "no_improvement",
            "n_distress": len(scores_d),
            "n_control": len(scores_c),
            "orig_distress_high": orig_d_high,
            "orig_control_high": orig_c_high,
            "calib_distress_high": calib_d_high,
            "calib_control_high": calib_c_high,
            "auc_roc": calib.get("auc_roc", 0),
            "iqr_removed": calib.get("iqr_removed", 0),
        })

    print()
    return comparison


def _count_high_risk(
    scores: list[float],
    model_name: str,
    threshold_high: float,
    threshold_low: float,
) -> int:
    """统计 High Risk 数量"""
    direction = MODEL_DIRECTION.get(model_name, -1)
    if direction == +1:
        return sum(1 for s in scores if s > threshold_low)
    else:
        return sum(1 for s in scores if s < threshold_low)


def _save_intermediate_results(
    train_samples, test_samples, td, tc, vd, vc,
    train_records, test_records,
    calibration_results, test_comparison,
):
    """保存中间结果 #05：正式校准（84家训练集）"""

    lines = [
        f"# 中间结果 #05：Phase 2B 正式校准",
        "",
        f"**生成时间**：{date.today()}（Phase 2B 完成后）",
        f"**数据规模**：训练集 {len(train_samples)} 家（暴雷 {td} + 对照 {tc}）× 测试集 {len(test_samples)} 家（暴雷 {vd} + 对照 {vc}）",
        f"**划分方式**：seed=42, train_ratio=0.7, 公司级分层（防前视偏差）",
        f"**优化准则**：Youden's J（灵敏度 + 特异度 - 1）",
        f"**经济学约束**：已启用（Phase 2A 成分诊断 + 文献综述 #04）",
        f"**IQR 过滤**：M-Score 和 O-Score 在校准前过滤极端异常值",
        "",
        "---",
        "",
        "## 一、经济学约束摘要",
        "",
        "每个模型的校准都有经济学依据，非纯统计拟合：",
        "",
    ]

    for model_name, result in calibration_results.items():
        if "error" in result:
            continue
        narrative = result.get("economic_narrative", "")
        warnings = result.get("data_quality_warnings", [])
        lines.append(f"### {model_name}")
        lines.append("")
        if narrative:
            lines.append(f"**诊断**：{narrative}")
        if warnings:
            lines.append(f"**数据质量**：{'; '.join(warnings)}")
        iqr = result.get("iqr_removed", 0)
        if iqr > 0:
            lines.append(f"**IQR 过滤**：移除 {iqr} 个极端异常值")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 二、训练集校准结果",
        "",
        "| 模型 | 原版阈值 | 校准阈值 | AUC | Youden's J | 灵敏度 | 特异度 | IQR移除 |",
        "|------|---------|---------|-----|-----------|-------|-------|:------:|",
    ])

    for name, r in calibration_results.items():
        if "error" in r:
            lines.append(f"| {name} | — | ERROR | — | — | — | — | — |")
            continue
        orig = ORIGINAL_THRESHOLDS.get(name, {}).get("display", "—")
        calib = _format_calibrated_threshold(name, r)
        iqr = r.get("iqr_removed", 0)
        lines.append(
            f"| {name} | {orig} | {calib} "
            f"| {r['auc_roc']:.3f} | {r['youden_index']:.3f} "
            f"| {r['sensitivity']:.3f} | {r['specificity']:.3f} "
            f"| {iqr if iqr > 0 else '—'} |"
        )

    lines.extend([
        "",
        "## 三、测试集验证结果（36家，不参与校准）",
        "",
        "| 模型 | 原版区分度 | 校准区分度 | 改进 | AUC | 暴雷报🔴 | 对照报🔴 |",
        "|------|----------|----------|------|-----|---------|---------|",
    ])

    for c in test_comparison:
        if c["calib_gap"] is None:
            lines.append(
                f"| {c['model']} | {c['orig_gap']:+.1f}% | ERROR | — | — | — | — |"
            )
        else:
            flag = "✅" if c["improvement"] > 10 else ("⚠️" if c["improvement"] > 0 else "❌")
            auc = c.get("auc_roc", 0)
            lines.append(
                f"| {c['model']} | {c['orig_gap']:+.1f}% | {c['calib_gap']:+.1f}% "
                f"| {c['improvement']:+.1f}% {flag} "
                f"| {auc:.3f} "
                f"| {c.get('calib_distress_high', '?')}/{c.get('n_distress', '?')} "
                f"| {c.get('calib_control_high', '?')}/{c.get('n_control', '?')} |"
            )

    lines.extend([
        "",
        "## 四、校准决策总结",
        "",
    ])

    for c in test_comparison:
        name = c["model"]
        if c["improvement"] is not None and c["improvement"] > 0:
            lines.append(f"- **{name}**：✅ 校准有效，区分度提升 {c['improvement']:+.1f}%")
        elif c["improvement"] is not None:
            lines.append(f"- **{name}**：⚠️ 校准后区分度未提升（{c['improvement']:+.1f}%），需进一步评估")
        else:
            lines.append(f"- **{name}**：❌ 校准失败")

    lines.extend([
        "",
        "---",
        "",
        "## 五、方法论说明",
        "",
        "### 防前视偏差措施",
        "- ✅ 公司级划分：同一公司所有年份进入同一集合（训练或测试）",
        "- ✅ 测试集 36 家仅用于验证，不参与阈值搜索",
        "- ✅ 校准结果不根据测试集表现反馈调参",
        "",
        "### 经济学约束来源",
        "- Phase 2A 成分分解诊断（84家训练集，252条观测）",
        "- 文献综述 #04（EMS模型、中国Cscore、跨国迁移研究）",
        "- IQR 过滤：移除不代表正常经济行为的极端异常值",
        "",
        "### 局限性",
        f"- 训练集 {len(train_samples)} 家公司，样本量仍有限",
        "- IQR 过滤可能移除有意义的极端案例（如系统性造假特征）",
        "- 经济学约束的参数（如阈值范围）基于专家判断，存在主观性",
        "",
        f"*报告生成于 {date.today()}*",
    ])

    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(INTERMEDIATE_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
