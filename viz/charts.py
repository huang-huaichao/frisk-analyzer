"""
viz/charts.py — 可复用的 Plotly 图表构建器

为 FRIS-AShare 提供 5 种标准可视化图表：
- radar_chart: 多模型风险雷达图
- gauge_chart: 单模型评分仪表盘
- risk_trend_area: 风险等级面积趋势图
- comparison_heatmap: 多股票对比热力图
- distribution_comparison: 暴雷/对照组分布直方图
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from analyzers.base import AnalysisResult

LEVEL_COLOR = {"Low Risk": "#2ecc71", "Medium Risk": "#f39c12", "High Risk": "#e74c3c"}
LEVEL_ICON  = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}
LEVEL_NUM   = {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2}


def radar_chart(results: dict[str, AnalysisResult], title: str = "多模型风险雷达图") -> go.Figure:
    """
    多模型风险雷达图。

    将每个分析器的风险等级归一化为 0~1 的危险度：
      Low Risk → 0.2, Medium Risk → 0.6, High Risk → 1.0
    """
    if not results:
        return go.Figure()

    categories = list(results.keys())
    values = [
        {"Low Risk": 0.2, "Medium Risk": 0.6, "High Risk": 1.0}[r.risk_level]
        for r in results.values()
    ]

    fig = go.Figure(go.Scatterpolar(
        r=values,
        theta=categories,
        fill="toself",
        fillcolor="rgba(231,76,60,0.25)",
        line=dict(color="#e74c3c", width=2),
        marker=dict(size=8, color=[LEVEL_COLOR[r.risk_level] for r in results.values()]),
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1], tickvals=[0.2, 0.6, 1.0],
                                   ticktext=["Low", "Medium", "High"])),
        showlegend=False,
        title=title,
        height=400,
    )
    return fig


def gauge_chart(result: AnalysisResult, max_score: float | None = None) -> go.Figure:
    """
    单模型评分仪表盘。

    Args:
        result: 单个分析器的结果
        max_score: 仪表盘最大值，None 时自动推断
    """
    score = result.score
    color = LEVEL_COLOR[result.risk_level]

    # 自动推断最大值
    if max_score is None:
        if score <= 9:
            max_score = 9
        elif score <= 10:
            max_score = 10
        else:
            max_score = max(abs(score) * 1.5, 5)

    # 对于负分模型（Z/O-Score），调整范围
    score_min = None
    if score < 0:
        score_min = -max_score

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain=dict(x=[0, 1], y=[0, 1]),
        gauge=dict(
            axis=dict(range=[score_min, max_score]),
            bar=dict(color=color),
            steps=[
                dict(range=[score_min or 0, max_score * 0.33], color="#d5f5e3"),
                dict(range=[max_score * 0.33, max_score * 0.66], color="#fdebd0"),
                dict(range=[max_score * 0.66, max_score], color="#fadbd8"),
            ] if score_min is None else [
                dict(range=[score_min, 0], color="#d5f5e3"),
                dict(range=[0, max_score * 0.5], color="#fdebd0"),
                dict(range=[max_score * 0.5, max_score], color="#fadbd8"),
            ],
        ),
        title=dict(text=f"{result.analyzer_name} {LEVEL_ICON.get(result.risk_level, '')}"),
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def risk_trend_area(df: pd.DataFrame) -> go.Figure:
    """
    风险等级面积趋势图（时间序列）。

    展示每年各风险等级的模型数量变化。

    Args:
        df: 时间序列 DataFrame（index=年份，包含 *_risk 列）
    """
    risk_cols = [c for c in df.columns if "_risk" in c]
    if not risk_cols:
        return go.Figure()

    years = df.index.tolist()
    high_counts, med_counts, low_counts = [], [], []
    for _, row in df.iterrows():
        levels = [row[c] for c in risk_cols if c in df.columns and pd.notna(row[c])]
        high_counts.append(levels.count("High Risk"))
        med_counts.append(levels.count("Medium Risk"))
        low_counts.append(levels.count("Low Risk"))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=years, y=high_counts, stackgroup="one", name="High Risk 🔴",
        fillcolor="#e74c3c", line=dict(color="#e74c3c", width=1),
    ))
    fig.add_trace(go.Scatter(
        x=years, y=med_counts, stackgroup="one", name="Medium Risk 🟡",
        fillcolor="#f39c12", line=dict(color="#f39c12", width=1),
    ))
    fig.add_trace(go.Scatter(
        x=years, y=low_counts, stackgroup="one", name="Low Risk 🟢",
        fillcolor="#2ecc71", line=dict(color="#2ecc71", width=1),
    ))
    fig.update_layout(
        title="风险等级趋势（模型数量）",
        xaxis_title="年份",
        yaxis_title="模型数量",
        height=350,
        hovermode="x unified",
    )
    return fig


def comparison_heatmap(
    cmp_data: dict[str, dict[str, AnalysisResult]],
    tickers_display: dict[str, str] | None = None,
) -> go.Figure:
    """
    多股票风险对比热力图。

    Args:
        cmp_data: {ticker: {analyzer_name: AnalysisResult}}
        tickers_display: {ticker: 显示名称} 可选
    """
    tickers = list(cmp_data.keys())
    if not tickers:
        return go.Figure()

    # 从第一个股票获取分析器列表
    first_results = next(iter(cmp_data.values()))
    analyzer_names = list(first_results.keys())

    z_values = []
    text_values = []
    y_labels = []
    for ticker in tickers:
        label = (tickers_display or {}).get(ticker, ticker)
        y_labels.append(label)
        row_z = []
        row_text = []
        for name in analyzer_names:
            r = cmp_data[ticker].get(name)
            if r:
                row_z.append(LEVEL_NUM[r.risk_level])
                row_text.append(f"{r.score:.1f}")
            else:
                row_z.append(-1)
                row_text.append("N/A")
        z_values.append(row_z)
        text_values.append(row_text)

    fig = go.Figure(go.Heatmap(
        z=z_values, x=analyzer_names, y=y_labels,
        text=text_values, texttemplate="%{text}",
        colorscale=[[0, "#2ecc71"], [0.5, "#f39c12"], [1, "#e74c3c"]],
        zmin=0, zmax=2,
        hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
    ))
    fig.update_layout(
        title="多股票风险对比热力图",
        height=max(300, len(tickers) * 60 + 100),
        xaxis_title="分析模型",
    )
    return fig


def distribution_comparison(
    distress_scores: list[float],
    control_scores: list[float],
    model_name: str,
) -> go.Figure:
    """
    暴雷组 vs 对照组分数分布直方图。

    Args:
        distress_scores: 暴雷组评分列表
        control_scores: 对照组评分列表
        model_name: 模型名称（用于标题）
    """
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=distress_scores, name="暴雷组",
        opacity=0.7, marker_color="#e74c3c",
        nbinsx=15,
    ))
    fig.add_trace(go.Histogram(
        x=control_scores, name="对照组",
        opacity=0.7, marker_color="#2ecc71",
        nbinsx=15,
    ))
    fig.update_layout(
        barmode="overlay",
        title=f"{model_name}: 暴雷组 vs 对照组评分分布",
        xaxis_title="评分",
        yaxis_title="样本数",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def score_bar_chart(result: AnalysisResult) -> go.Figure:
    """
    单个分析器的指标柱状图。

    自动检测：二值指标用水平柱状图，连续因子用垂直柱状图。
    """
    d = result.details
    if not d:
        return go.Figure()

    # 排除总分键
    score_keys = {f"{result.analyzer_name.split('-')[0].lower()}_score"}
    filtered = {k: v for k, v in d.items() if k not in score_keys}

    if not filtered:
        return go.Figure()

    # 检测是否全为二值指标
    all_binary = all(v in (0, 1) for v in filtered.values() if isinstance(v, (int, float)))

    if all_binary:
        # 水平柱状图（F-Score / G-Score / C-Score 风格）
        fig = go.Figure(go.Bar(
            x=list(filtered.values()),
            y=list(filtered.keys()),
            orientation="h",
            marker_color=["#2ecc71" if v else "#e74c3c" for v in filtered.values()],
        ))
        fig.update_layout(
            title=f"{result.analyzer_name} 子指标（通过/未通过）",
            xaxis=dict(tickvals=[0, 1], ticktext=["✗", "✓"]),
            height=max(250, len(filtered) * 30),
            margin=dict(l=120, r=10, t=40, b=30),
        )
    else:
        # 垂直柱状图（Z-Score / M-Score / O-Score 风格）
        colors = []
        for v in filtered.values():
            if isinstance(v, (int, float)):
                if v < 0:
                    colors.append("#e74c3c")
                elif v > 1:
                    colors.append("#f39c12")
                else:
                    colors.append("#3498db")
            else:
                colors.append("#3498db")

        fig = go.Figure(go.Bar(
            x=list(filtered.keys()),
            y=list(filtered.values()),
            marker_color=colors,
        ))
        fig.update_layout(
            title=f"{result.analyzer_name} 因子值",
            height=300,
            margin=dict(l=10, r=10, t=40, b=60),
        )

    return fig
