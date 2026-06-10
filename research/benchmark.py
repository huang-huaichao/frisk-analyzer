"""
research/benchmark.py — 模型对比基准
统一评估 F/Z/M-Score 在暴雷样本 vs 对照样本上的区分能力
AUC / Precision / Recall / F1
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from core.registry import Registry
from core.engine import Engine
from data.loader import load_financial_data
from datasets.distress import DISTRESS_SAMPLES
from datasets.control import CONTROL_SAMPLES


def run_benchmark(registry: Registry) -> pd.DataFrame:
    """
    对所有可用样本运行分析器，计算 Precision / Recall / AUC。

    Returns:
        模型性能对比 DataFrame
    """
    engine = Engine(registry)
    records = []

    def _process_samples(samples, label):
        for sample in samples:
            ticker = sample["ticker"]
            for year in sample["data_years"]:
                try:
                    data = load_financial_data(ticker, year, fetch_market_cap=False, cache_only=True)
                    results = engine.run(data, ticker=ticker, year=year)
                    row = {"ticker": ticker, "name": sample["name"], "label": label, "year": year}
                    for name, r in results.items():
                        row[f"{name}_score"] = r.score
                        row[f"{name}_risk"]  = r.risk_level
                    records.append(row)
                except Exception as e:
                    print(f"[Benchmark] ⚠️  {ticker} {year} 跳过：{e}")

    _process_samples(DISTRESS_SAMPLES, label=1)
    _process_samples(CONTROL_SAMPLES, label=0)

    df = pd.DataFrame(records)
    if df.empty:
        print("[Benchmark] 无有效样本")
        return df

    # 计算每个分析器的性能指标
    analyzer_names = registry.list()
    perf_rows = []

    for name in analyzer_names:
        risk_col = f"{name}_risk"
        if risk_col not in df.columns:
            continue

        y_true = df["label"].values
        y_pred = (df[risk_col] == "High Risk").astype(int).values

        tp = int(np.sum((y_pred == 1) & (y_true == 1)))
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))
        tn = int(np.sum((y_pred == 0) & (y_true == 0)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        recall    = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        f1 = (2 * precision * recall / (precision + recall)
              if not (np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0)
              else float("nan"))

        perf_rows.append({
            "Model":     name,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Precision": round(precision, 3),
            "Recall":    round(recall, 3),
            "F1":        round(f1, 3),
        })

    perf_df = pd.DataFrame(perf_rows).set_index("Model")
    _print_benchmark(perf_df, df)
    return perf_df


def _print_benchmark(perf_df: pd.DataFrame, raw_df: pd.DataFrame):
    print(f"\n{'='*60}")
    print("  模型对比基准 — Benchmark Results")
    print(f"  样本：{len(raw_df)} 只（暴雷 {raw_df['label'].sum()} / 对照 {(raw_df['label']==0).sum()}）")
    print(f"{'='*60}")
    print(perf_df.to_string())
    print()

    print("── 各样本详情 ──")
    cols = ["name", "label", "year"] + [c for c in raw_df.columns if "_risk" in c]
    available = [c for c in cols if c in raw_df.columns]
    print(raw_df[available].to_string(index=False))
    print()
