"""
research/report_generator.py — 研究报告生成
将分析结果汇总为结构化文本报告
"""
from __future__ import annotations

from datetime import datetime
import pandas as pd

from analyzers.base import AnalysisResult
from core.explanation import ExplanationEngine
from research.ensemble_analysis import majority_vote, weighted_vote


def generate_single_report(
    ticker: str,
    year: int,
    results: dict[str, AnalysisResult],
    company_name: str = "",
) -> str:
    """生成单股票单年度完整风险分析报告（文本格式）"""

    ee = ExplanationEngine()
    consensus = ee.consensus(results)
    v1 = majority_vote(results)
    v2 = weighted_vote(results)

    level_icon = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}
    label = f"{company_name}（{ticker}）" if company_name else ticker

    lines = []
    lines.append("=" * 56)
    lines.append(f"  FRIS-AShare 财务风险分析报告")
    lines.append(f"  股票：{label}    报告期：{year}")
    lines.append(f"  生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("=" * 56)
    lines.append("")

    # 风险矩阵
    lines.append("【风险矩阵】")
    for name, r in results.items():
        icon = level_icon.get(r.risk_level, "⚪")
        lines.append(f"  {name:<20} {icon} {r.risk_level:<14}  (分值: {r.score:.2f})")
    lines.append("")

    # Consensus
    lines.append("【综合判断】")
    lines.append(f"  {consensus['label']}")
    lines.append(f"  整体风险：{level_icon.get(consensus['overall'],'')} {consensus['overall']}")
    lines.append(f"  {consensus['summary']}")
    lines.append("")

    # Ensemble
    lines.append("【集成分析】")
    lines.append(f"  V1 多数投票：{level_icon[v1['overall']]} {v1['overall']}")
    lines.append(f"  V2 加权投票：{level_icon[v2['overall']]} {v2['overall']}  (综合分={v2['composite_score']:.3f})")
    lines.append("")

    # 风险信号
    lines.append("【关键风险信号】")
    for sig in consensus.get("signals", []):
        lines.append(f"  ⚡ {sig}")
    lines.append("")

    # 各模型详细解释
    lines.append("【模型详情】")
    for name, r in results.items():
        lines.append(f"  ── {name} ──")
        for ln in r.explanation.split("\n"):
            lines.append(f"    {ln}")
        lines.append("")

    lines.append("=" * 56)
    return "\n".join(lines)


def generate_series_report(
    ticker: str,
    series_df: pd.DataFrame,
    company_name: str = "",
    distress_year: int | None = None,
) -> str:
    """生成时间序列趋势报告"""
    if series_df.empty:
        return f"[{ticker}] 无有效时间序列数据"

    label = f"{company_name}（{ticker}）" if company_name else ticker
    lines = []
    lines.append("=" * 56)
    lines.append(f"  时间序列风险报告：{label}")
    if distress_year:
        lines.append(f"  暴雷年份：{distress_year}（以下数据均为暴雷前）")
    lines.append("=" * 56)
    lines.append("")
    lines.append(series_df.to_string())
    lines.append("")

    # 趋势分析
    score_cols = [c for c in series_df.columns if "_score" in c]
    for col in score_cols:
        name = col.replace("_score", "")
        vals = series_df[col].dropna()
        if len(vals) >= 2:
            delta = vals.iloc[-1] - vals.iloc[0]
            trend = "↗ 上升" if delta > 0.1 else ("↘ 下降" if delta < -0.1 else "→ 平稳")
            lines.append(f"  {name} 趋势：{trend}  ({vals.iloc[0]:.2f} → {vals.iloc[-1]:.2f})")

    lines.append("")
    lines.append("=" * 56)
    return "\n".join(lines)
