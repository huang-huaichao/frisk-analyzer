"""
research/bootstrap.py — Bootstrap 置信区间

公司级重采样：同一公司所有年份一起重采样，计算 AUC 的 95% CI。
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from core import Registry, Engine
from analyzers.ensemble import FRISKEnsembleAnalyzer
from data.loader import load_financial_data
from datasets.distress import DISTRESS_SAMPLES
from datasets.control import CONTROL_SAMPLES
from calibration.optimal_threshold import _compute_auc


def _group_by_company(
    samples: list[dict],
    analyzers: list,
    registry: Registry | None = None,
) -> tuple[dict, list[dict]]:
    """
    按公司分组收集分数。每组 = 一个公司 × 其所有年份。

    Returns:
        ({model_name: [[scores_per_company], ...]}, [company_info])
    """
    # 按公司分组
    companies = defaultdict(list)  # ticker -> [sample_dict, ...]
    for s in samples:
        companies[s["ticker"]].append(s)

    company_scores = defaultdict(list)  # model_name -> [[scores], ...]
    company_labels = []
    company_infos = []

    for ticker, sample_list in companies.items():
        sample = sample_list[0]  # 同一公司的样本信息相同
        label = sample["label"]
        company_infos.append({
            "ticker": ticker,
            "name": sample.get("name", ticker),
            "label": label,
            "n_years": len(sample.get("data_years", [])),
        })
        company_labels.append(label)

        # 收集该公司所有年份的分数
        per_company = defaultdict(list)  # model_name -> [scores]
        for s in sample_list:
            for year in s["data_years"]:
                try:
                    data = load_financial_data(ticker, year, cache_only=True)
                except Exception:
                    continue

                # 运行所有分析器
                for analyzer in analyzers:
                    try:
                        result = analyzer.calculate(data)
                        per_company[analyzer.name].append(result.score)
                    except Exception:
                        pass

                # 运行 Ensemble（如果有）
                if registry is not None:
                    try:
                        engine = Engine(registry)
                        results = engine.run(data, ticker=ticker, year=year)
                        if "FRISK Ensemble" in results:
                            per_company["FRISK Ensemble"].append(
                                results["FRISK Ensemble"].score
                            )
                    except Exception:
                        pass

        for model_name, scores in per_company.items():
            company_scores[model_name].append(scores)

    return dict(company_scores), company_infos


def bootstrap_ci(
    registry: Registry | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> dict:
    """
    公司级 Bootstrap 置信区间。

    对全量 120 家数据进行公司级重采样，每次计算 AUC，得到 95% CI。

    Args:
        registry: 已注册所有分析器的 Registry（含 Ensemble）
        n_boot: Bootstrap 重采样次数
        seed: 随机种子
        ci: 置信水平（默认 0.95）

    Returns:
        {model_name: {"auc_mean", "auc_std", "ci_low", "ci_high", "boot_aucs"}}
    """
    if registry is None:
        registry = Registry()
        registry.register_all()
        registry.register(FRISKEnsembleAnalyzer())

    print(f"\n{'='*60}")
    print(f"  Bootstrap 置信区间 (B={n_boot}, ci={ci})")
    print(f"{'='*60}")

    # 收集全量数据的公司级分数
    all_samples = []
    for s in DISTRESS_SAMPLES:
        all_samples.append({**s, "label": 1})
    for s in CONTROL_SAMPLES:
        all_samples.append({**s, "label": 0})

    analyzers = registry.all()
    company_scores, company_infos = _group_by_company(
        all_samples, analyzers, registry=registry
    )

    n_companies = len(company_infos)
    company_labels = np.array([c["label"] for c in company_infos])
    alpha = (1 - ci) / 2

    rng = np.random.RandomState(seed)
    results = {}

    for model_name, per_company_scores in company_scores.items():
        if len(per_company_scores) != n_companies:
            continue

        # 确保 per_company_scores 和 company_infos 对齐
        # 展平为观测级别
        boot_aucs = []
        for b in range(n_boot):
            # 公司级重采样
            indices = rng.choice(n_companies, size=n_companies, replace=True)

            # 收集重采样后的分数和标签
            all_scores = []
            all_labels = []
            for idx in indices:
                scores = per_company_scores[idx]
                label = company_labels[idx]
                for s in scores:
                    all_scores.append(s)
                    all_labels.append(label)

            if len(all_scores) < 10 or len(set(all_labels)) < 2:
                continue

            s_arr = np.array(all_scores)
            y_arr = np.array(all_labels)

            # 方向处理
            if model_name in ("M-Score", "M-Score (Calibrated)",
                              "O-Score", "O-Score (Calibrated)",
                              "AS-Score", "AS-Score (Calibrated)",
                              "FRISK Ensemble"):
                risk = s_arr
            else:
                risk = -s_arr

            try:
                auc = float(_compute_auc(risk, y_arr))
                boot_aucs.append(auc)
            except Exception:
                continue

        if len(boot_aucs) < 100:
            continue

        boot_arr = np.array(boot_aucs)
        results[model_name] = {
            "auc_mean": round(float(np.mean(boot_arr)), 4),
            "auc_std": round(float(np.std(boot_arr)), 4),
            "ci_low": round(float(np.percentile(boot_arr, alpha * 100)), 4),
            "ci_high": round(float(np.percentile(boot_arr, (1 - alpha) * 100)), 4),
            "n_boot": len(boot_aucs),
        }
        print(f"  {model_name}: {results[model_name]['auc_mean']:.3f} "
              f"[{results[model_name]['ci_low']:.3f}, {results[model_name]['ci_high']:.3f}]")

    return results


def generate_bootstrap_report(results: dict) -> str:
    """生成 Bootstrap CI 报告"""
    lines = []
    lines.append("# Bootstrap 置信区间报告")
    lines.append("")
    lines.append(f"> 公司级 Bootstrap 重采样（B={list(results.values())[0]['n_boot'] if results else 1000} 次）")
    lines.append(f"> 95% CI = [2.5th, 97.5th] 百分位")
    lines.append("")

    key_models = [
        ("FRISK Ensemble", "FRISK 集成"),
        ("AS-Score (Calibrated)", "AS-Score"),
        ("O-Score (Calibrated)", "O-Score"),
        ("Z-Score (Calibrated)", "Z-Score"),
        ("M-Score (Calibrated)", "M-Score"),
        ("G-Score (Calibrated)", "G-Score"),
        ("F-Score (Calibrated)", "F-Score"),
        ("C-Score (Calibrated)", "C-Score"),
    ]

    lines.append("| 模型 | AUC (mean) | 95% CI | 宽度 |")
    lines.append("|---|:---:|:---:|:---:|")

    for model_key, display_name in key_models:
        if model_key not in results:
            continue
        r = results[model_key]
        width = r["ci_high"] - r["ci_low"]
        lines.append(
            f"| {display_name} | {r['auc_mean']:.3f} | "
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {width:.3f} |"
        )

    lines.append("")
    lines.append("*报告由 bootstrap.py 自动生成*")
    return "\n".join(lines)
