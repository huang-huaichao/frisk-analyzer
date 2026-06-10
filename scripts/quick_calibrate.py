"""
scripts/quick_calibrate.py — Phase 1.5 快速校准

用现有 26 家样本做 train/test 划分，校准阈值并验证效果。
输出校准前后对比报告 + 中间结果 #02。
"""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from datetime import date
from pathlib import Path

from core import Registry, Engine
from core.explanation import ExplanationEngine
from calibration.optimal_threshold import (
    MODEL_DIRECTION,
    ORIGINAL_THRESHOLDS,
    collect_scores,
    calibrate_all_models,
    save_thresholds,
    print_calibration_report,
    _format_calibrated_threshold,
)
from datasets.split import split_train_test, get_samples_by_split

# 中间结果输出路径
INTERMEDIATE_DIR = Path(__file__).parent.parent / "intermediate_results"
INTERMEDIATE_FILE = INTERMEDIATE_DIR / "02_calibration_results.md"


def main():
    print("=" * 70)
    print("  Phase 1.5A: 快速校准验证")
    print("  使用现有 26 家样本（18 train / 8 test）")
    print("=" * 70)

    # 1. 初始化
    registry = Registry()
    registry.register_all()
    engine = Engine(registry)

    # 2. 划分数据
    print("\n[1/4] 划分训练集/测试集...")
    train_samples, test_samples = split_train_test(seed=42, train_ratio=0.7)

    td = sum(1 for s in train_samples if s["label"] == 1)
    tc = sum(1 for s in train_samples if s["label"] == 0)
    print(f"  训练集: {len(train_samples)} 家 (暴雷 {td} + 对照 {tc})")

    vd = sum(1 for s in test_samples if s["label"] == 1)
    vc = sum(1 for s in test_samples if s["label"] == 0)
    print(f"  测试集: {len(test_samples)} 家 (暴雷 {vd} + 对照 {vc})")

    # 3. 收集训练集分数
    print("\n[2/4] 收集训练集评分...")
    train_records = collect_scores(registry, train_samples, cache_only=True)
    print(f"  收集到 {len(train_records)} 条评分记录")

    # 4. 校准
    print("\n[3/4] 执行阈值校准（Youden's J）...")
    calibration_results = calibrate_all_models(registry, train_records, method="youden")

    # 打印校准报告
    print_calibration_report(calibration_results)

    # 保存
    filepath = save_thresholds(
        calibration_results,
        n_train_distress=td,
        n_train_control=tc,
    )
    print(f"  校准结果已保存: {filepath}")

    # 5. 在测试集上验证
    print("\n[4/4] 在测试集上验证校准效果...")
    test_records = collect_scores(registry, test_samples, cache_only=True)
    print(f"  测试集记录: {len(test_records)} 条")

    test_comparison = _evaluate_on_test(registry, test_records, calibration_results)

    # 6. 保存中间结果
    _save_intermediate_results(
        train_samples, test_samples, td, tc, vd, vc,
        train_records, test_records,
        calibration_results, test_comparison,
    )
    print(f"\n  中间结果已保存: {INTERMEDIATE_FILE}")

    print("\n" + "=" * 70)
    print("  Phase 1.5A 完成！请查看上方校准前后对比。")
    print("=" * 70)


def _evaluate_on_test(
    registry: Registry,
    test_records: list[dict],
    calibration_results: dict[str, dict],
) -> list[dict]:
    """在测试集上对比原版阈值 vs 校准阈值的分类效果"""

    print(f"\n  {'模型':12s} | {'原版区分度':>10s} | {'校准区分度':>10s} | {'改进':>8s}")
    print("  " + "-" * 50)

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
            print(f"  {model_name:12s} | {orig_gap:>+9.1f}% | {'ERROR':>10s} | {'—':>8s}")
            comparison.append({
                "model": model_name, "orig_gap": orig_gap,
                "calib_gap": None, "improvement": None, "status": "error",
            })
            continue

        calib_high = calib.get("threshold_high", orig_high)
        calib_low = calib.get("threshold_low", orig_low)
        calib_d_high = _count_high_risk(scores_d, model_name, calib_high, calib_low)
        calib_c_high = _count_high_risk(scores_c, model_name, calib_high, calib_low)
        calib_gap = calib_d_high / len(scores_d) * 100 - calib_c_high / len(scores_c) * 100

        improvement = calib_gap - orig_gap
        flag = "✅" if improvement > 10 else ("⚠️" if improvement > 0 else "❌")

        print(f"  {model_name:12s} | {orig_gap:>+9.1f}% | {calib_gap:>+9.1f}% | {improvement:>+7.1f}% {flag}")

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
        # 反向模型（M/O）：score > threshold_low → High Risk
        return sum(1 for s in scores if s > threshold_low)
    else:
        # 正向模型：score < threshold_low → High Risk
        return sum(1 for s in scores if s < threshold_low)


def _save_intermediate_results(
    train_samples, test_samples, td, tc, vd, vc,
    train_records, test_records,
    calibration_results, test_comparison,
):
    """保存中间结果 #02：校准前后对比"""

    lines = [
        f"# 中间结果 #02：Phase 1.5A 校准前后对比",
        "",
        f"**生成时间**：{date.today()}（Phase 1.5A 完成后）",
        f"**数据规模**：训练集 {len(train_samples)} 家（暴雷 {td} + 对照 {tc}）× 测试集 {len(test_samples)} 家（暴雷 {vd} + 对照 {vc}）",
        f"**划分方式**：seed=42, train_ratio=0.7, 公司级分层",
        f"**优化准则**：Youden's J（灵敏度 + 特异度 - 1）",
        "",
        "---",
        "",
        "## 一、训练集校准结果",
        "",
        "| 模型 | 原版阈值 | 校准阈值 | AUC | Youden's J | 灵敏度 | 特异度 |",
        "|------|---------|---------|-----|-----------|-------|-------|",
    ]

    for name, r in calibration_results.items():
        if "error" in r:
            lines.append(f"| {name} | — | ERROR | — | — | — | — |")
            continue
        orig = ORIGINAL_THRESHOLDS.get(name, {}).get("display", "—")
        calib = _format_calibrated_threshold(name, r)
        lines.append(
            f"| {name} | {orig} | {calib} "
            f"| {r['auc_roc']:.3f} | {r['youden_index']:.3f} "
            f"| {r['sensitivity']:.3f} | {r['specificity']:.3f} |"
        )

    lines.extend([
        "",
        "## 二、测试集验证结果",
        "",
        "| 模型 | 原版区分度 | 校准区分度 | 改进 | 暴雷报🔴 | 对照报🔴 |",
        "|------|----------|----------|------|---------|---------|",
    ])

    for c in test_comparison:
        if c["calib_gap"] is None:
            lines.append(
                f"| {c['model']} | {c['orig_gap']:+.1f}% | ERROR | — | — | — |"
            )
        else:
            flag = "✅" if c["improvement"] > 10 else ("⚠️" if c["improvement"] > 0 else "❌")
            lines.append(
                f"| {c['model']} | {c['orig_gap']:+.1f}% | {c['calib_gap']:+.1f}% "
                f"| {c['improvement']:+.1f}% {flag} "
                f"| {c.get('calib_distress_high', '?')}/{c.get('n_distress', '?')} "
                f"| {c.get('calib_control_high', '?')}/{c.get('n_control', '?')} |"
            )

    lines.extend([
        "",
        "## 三、决策建议",
        "",
    ])

    # 根据校准结果给出建议
    for c in test_comparison:
        name = c["model"]
        if c["improvement"] is not None and c["improvement"] > 0:
            lines.append(f"- **{name}**：✅ 校准有效，区分度提升 {c['improvement']:+.1f}%，保留并使用校准阈值")
        elif c["improvement"] is not None:
            lines.append(f"- **{name}**：⚠️ 校准后区分度未提升（{c['improvement']:+.1f}%），需进一步评估")
        else:
            lines.append(f"- **{name}**：❌ 校准失败，数据不足")

    lines.extend([
        "",
        "---",
        "",
        "## 四、局限说明",
        "",
        f"- 训练集仅 {len(train_samples)} 家公司，样本量有限",
        f"- 测试集仅 {len(test_samples)} 家公司，验证结论可能不稳定",
        "- 校准阈值将在 Phase 2（60+60 样本）中重新校准",
        "- O-Score 若校准后仍无效，建议标记为「不适配 A 股」",
        "",
    ])

    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(INTERMEDIATE_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
