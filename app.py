"""
app.py — Streamlit Web 界面
运行：streamlit run app.py
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO

from core import Registry, Engine
from core.explanation import ExplanationEngine
from data.loader import load_financial_data
from research.case_study import run_case_study
from research.benchmark import run_benchmark
from research.ensemble_analysis import majority_vote, weighted_vote
from research.report_generator import generate_single_report
from datasets.distress import DISTRESS_SAMPLES
from datasets.control import CONTROL_SAMPLES
from viz.charts import (
    radar_chart, gauge_chart, risk_trend_area,
    comparison_heatmap, distribution_comparison, score_bar_chart,
)

# ── 页面配置 ──────────────────────────────────────────────
st.set_page_config(
    page_title="FRIS-AShare 财务风险分析系统",
    page_icon="📊",
    layout="wide",
)

# ── 注册中心（自动发现所有分析器） ────────────────────────
@st.cache_resource
def get_registry():
    r = Registry()
    r.register_all()  # 自动发现 analyzers/ 包中所有子类
    return r

registry = get_registry()
engine   = Engine(registry)
ee       = ExplanationEngine()

# ── 常量 ──────────────────────────────────────────────────
LEVEL_COLOR = {"Low Risk": "#2ecc71", "Medium Risk": "#f39c12", "High Risk": "#e74c3c"}
LEVEL_ICON  = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}

ALL_SAMPLES = {
    s["ticker"]: f"{s['name']}（{s['ticker']}）"
    for s in DISTRESS_SAMPLES + CONTROL_SAMPLES
}

# ── 侧边栏 ────────────────────────────────────────────────
st.sidebar.title("🔍 FRIS-AShare")
st.sidebar.caption("A股财务风险研究平台")

page = st.sidebar.radio(
    "功能导航",
    ["📋 单股诊断", "📈 时间序列分析", "📊 多股对比", "🏆 模型对比基准", "📚 关于本项目"],
)

# ── 分析器选择（分组排序） ────────────────────────────────
st.sidebar.divider()
st.sidebar.subheader("选择分析模型")

ANALYZER_GROUPS = [
    ("🏆 综合评分", ["FRISK Ensemble"], True),
    ("🇨🇳 A股原创模型", ["AS-Score", "AS-Score (Calibrated)"], True),
    ("📊 西方经典模型（校准版）", [
        "Z-Score (Calibrated)", "F-Score (Calibrated)", "M-Score (Calibrated)",
        "O-Score (Calibrated)", "G-Score (Calibrated)", "C-Score (Calibrated)",
    ], False),
    ("📋 西方经典模型（原版）", [
        "Z-Score", "F-Score", "M-Score", "O-Score", "G-Score", "C-Score",
    ], False),
]

selected_analyzers = []
for group_label, model_names, default_on in ANALYZER_GROUPS:
    available = [n for n in model_names if n in registry.list()]
    if not available:
        continue
    st.sidebar.caption(group_label)
    for name in available:
        analyzer = registry.get(name)
        if st.sidebar.checkbox(f"{name}", value=default_on, key=f"cb_{name}",
                               help=analyzer.description):
            selected_analyzers.append(name)


# ══════════════════════════════════════════════════════════
# 页面 1：单股诊断
# ══════════════════════════════════════════════════════════
if page == "📋 单股诊断":
    st.title("📋 单股财务风险诊断")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        ticker_display = st.selectbox(
            "选择股票（内置样本）",
            options=list(ALL_SAMPLES.keys()),
            format_func=lambda t: ALL_SAMPLES[t],
        )
        custom_ticker = st.text_input("或手动输入股票代码（需网络访问 akshare）", "")
        ticker = custom_ticker.strip() or ticker_display

    all_samples = DISTRESS_SAMPLES + CONTROL_SAMPLES
    meta = next((s for s in all_samples if s["ticker"] == ticker), None)
    available_years = meta["data_years"] if meta else [2017]

    with col2:
        year = st.selectbox("报告年份", options=sorted(available_years, reverse=True))
    with col3:
        st.write("")
        st.write("")
        run_btn = st.button("🚀 开始分析", type="primary", use_container_width=True)

    if run_btn:
        if not selected_analyzers:
            st.warning("请至少选择一个分析模型")
            st.stop()

        with st.spinner("正在加载财务数据并运行分析..."):
            try:
                data    = load_financial_data(ticker, year)
                results = engine.run(data, ticker=ticker, year=year,
                                     analyzer_names=selected_analyzers)
                consensus = ee.consensus(results, registry=registry)
            except Exception as e:
                st.error(f"数据加载失败：{e}")
                st.stop()

        # ── 风险矩阵卡片 ──────────────────────────────────
        st.subheader("风险矩阵")
        metric_cols = st.columns(len(results) + 1)

        for i, (name, r) in enumerate(results.items()):
            color = LEVEL_COLOR[r.risk_level]
            with metric_cols[i]:
                st.markdown(
                    f"""<div style="background:{color}22;border-left:4px solid {color};
                    padding:12px;border-radius:6px;text-align:center">
                    <div style="font-size:1.1em;font-weight:600">{name}</div>
                    <div style="font-size:1.8em">{LEVEL_ICON[r.risk_level]}</div>
                    <div style="font-weight:700;color:{color}">{r.risk_level}</div>
                    <div style="color:#666;font-size:0.9em">分值 {r.score:.2f}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        # Consensus
        with metric_cols[-1]:
            oc = LEVEL_COLOR[consensus["overall"]]
            st.markdown(
                f"""<div style="background:{oc}22;border-left:4px solid {oc};
                padding:12px;border-radius:6px;text-align:center">
                <div style="font-size:1.1em;font-weight:600">Consensus</div>
                <div style="font-size:1.8em">{LEVEL_ICON[consensus['overall']]}</div>
                <div style="font-weight:700;color:{oc}">{consensus['overall']}</div>
                <div style="color:#666;font-size:0.85em">{consensus['label']}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.divider()

        # ── 雷达图 ─────────────────────────────────────────
        st.subheader("风险轮廓")
        fig_radar = radar_chart(results, title=f"{ALL_SAMPLES.get(ticker, ticker)} 风险雷达图")
        st.plotly_chart(fig_radar, use_container_width=True)

        st.divider()

        # ── Ensemble + 风险信号 ──────────────────────────
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("集成分析")
            v1 = majority_vote(results)
            v2 = weighted_vote(results)
            st.write(f"**V1 多数投票：** {LEVEL_ICON[v1['overall']]} {v1['overall']}")
            st.write(f"**V2 加权投票：** {LEVEL_ICON[v2['overall']]} {v2['overall']}  （综合分 {v2['composite_score']:.3f}）")
            # 动态显示权重
            weight_parts = [f"{n} {w:.0%}" for n, w in v2["weights_used"].items()]
            st.caption(f"加权：{' / '.join(weight_parts)}")

        with col_b:
            st.subheader("关键风险信号")
            for sig in consensus["signals"]:
                if "暂未" in sig:
                    st.success(sig)
                else:
                    st.warning(sig)

        st.divider()

        # ── 各模型详情（仪表盘 + 柱状图） ────────────────
        st.subheader("模型详情")
        tabs = st.tabs(list(results.keys()))
        for tab, (name, r) in zip(tabs, results.items()):
            with tab:
                col_gauge, col_bar = st.columns([1, 2])
                with col_gauge:
                    fig_gauge = gauge_chart(r)
                    st.plotly_chart(fig_gauge, use_container_width=True)
                with col_bar:
                    st.markdown(f"**评分：{r.score:.2f} → {LEVEL_ICON[r.risk_level]} {r.risk_level}**")
                    st.text(r.explanation)
                    fig_bar = score_bar_chart(r)
                    st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()

        # ── 导出 ──────────────────────────────────────────
        st.subheader("导出报告")
        col_csv, col_txt, col_xlsx = st.columns(3)

        # CSV 导出
        export_rows = []
        for name, r in results.items():
            row = {"分析器": name, "评分": r.score, "风险等级": r.risk_level, **r.details}
            export_rows.append(row)
        export_df = pd.DataFrame(export_rows)

        with col_csv:
            st.download_button(
                "📥 导出 CSV",
                data=export_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"FRIS_{ticker}_{year}.csv",
                mime="text/csv",
            )
        with col_txt:
            report_text = generate_single_report(ticker, year, results)
            st.download_button(
                "📥 下载完整报告（TXT）",
                data=report_text,
                file_name=f"FRIS_{ticker}_{year}.txt",
                mime="text/plain",
            )
        with col_xlsx:
            try:
                buffer = BytesIO()
                with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
                    export_df.to_excel(writer, index=False, sheet_name="分析结果")
                st.download_button(
                    "📥 导出 Excel",
                    data=buffer.getvalue(),
                    file_name=f"FRIS_{ticker}_{year}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            except Exception:
                st.caption("Excel 导出需要 xlsxwriter：`pip install xlsxwriter`")


# ══════════════════════════════════════════════════════════
# 页面 2：时间序列分析
# ══════════════════════════════════════════════════════════
elif page == "📈 时间序列分析":
    st.title("📈 时间序列风险追踪")
    st.caption("追踪暴雷前 1~3 年的风险信号演变")

    ticker_ts = st.selectbox(
        "选择股票",
        options=list(ALL_SAMPLES.keys()),
        format_func=lambda t: ALL_SAMPLES[t],
    )
    meta_ts = next((s for s in DISTRESS_SAMPLES + CONTROL_SAMPLES if s["ticker"] == ticker_ts), None)
    years_ts = meta_ts["data_years"] if meta_ts else [2017]

    if st.button("🚀 运行时间序列分析", type="primary"):
        if not selected_analyzers:
            st.warning("请至少选择一个分析模型")
            st.stop()
        with st.spinner("逐年计算中..."):
            df = run_case_study(
                ticker_ts, years_ts, registry,
                company_name=meta_ts.get("name", "") if meta_ts else "",
                distress_year=meta_ts.get("distress_year") if meta_ts else None,
                analyzer_names=selected_analyzers,
            )

        if df.empty:
            st.warning("暂无数据")
        else:
            # 评分折线图
            score_cols = [c for c in df.columns if "_score" in c]
            fig = go.Figure()
            colors = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12", "#1abc9c"]
            for i, col in enumerate(score_cols):
                name = col.replace("_score", "")
                fig.add_trace(go.Scatter(
                    x=df.index, y=df[col],
                    mode="lines+markers", name=name,
                    line=dict(color=colors[i % len(colors)], width=2),
                    marker=dict(size=8),
                ))

            if meta_ts and meta_ts.get("distress_year"):
                fig.add_vline(
                    x=meta_ts["distress_year"] - 0.5,
                    line_dash="dash", line_color="red",
                    annotation_text="暴雷", annotation_position="top right",
                )

            fig.update_layout(
                title=f"{ALL_SAMPLES[ticker_ts]} 风险评分趋势",
                xaxis_title="年份", yaxis_title="评分",
                height=420, hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True)

            # 风险等级热力图
            risk_cols = [c for c in df.columns if "_risk" in c]
            if risk_cols:
                risk_num = df[risk_cols].replace({"Low Risk": 0, "Medium Risk": 1, "High Risk": 2})
                fig2 = px.imshow(
                    risk_num.T,
                    color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
                    zmin=0, zmax=2,
                    labels=dict(color="风险等级"),
                    title="风险等级热力图",
                )
                fig2.update_layout(height=200 + len(risk_cols) * 20)
                st.plotly_chart(fig2, use_container_width=True)

            # 面积趋势图
            fig3 = risk_trend_area(df)
            st.plotly_chart(fig3, use_container_width=True)

            st.dataframe(df, use_container_width=True)


# ══════════════════════════════════════════════════════════
# 页面 3：多股对比
# ══════════════════════════════════════════════════════════
elif page == "📊 多股对比":
    st.title("📊 多股票风险对比")
    st.caption("选择多只股票，横向对比各模型评分")

    col_sel1, col_sel2 = st.columns([3, 1])
    with col_sel1:
        selected_tickers = st.multiselect(
            "选择股票（至少2只）",
            options=list(ALL_SAMPLES.keys()),
            format_func=lambda t: ALL_SAMPLES[t],
            default=["600518", "000538"],
        )
    with col_sel2:
        year_cmp = st.selectbox("报告年份", options=[2015, 2016, 2017, 2018, 2019, 2020], index=2)

    if st.button("🚀 运行对比", type="primary") and len(selected_tickers) >= 2:
        if not selected_analyzers:
            st.warning("请至少选择一个分析模型")
            st.stop()

        cmp_data = {}
        for t in selected_tickers:
            try:
                data = load_financial_data(t, year_cmp, fetch_market_cap=False, cache_only=True)
                results = engine.run(data, ticker=t, year=year_cmp,
                                     analyzer_names=selected_analyzers)
                cmp_data[t] = results
            except Exception as e:
                st.warning(f"{ALL_SAMPLES.get(t, t)}: {e}")

        if not cmp_data:
            st.error("无有效数据，请检查年份或切换到有缓存数据的年份")
            st.stop()

        # 对比表格
        st.subheader("对比表格")
        rows = []
        for t, results in cmp_data.items():
            label = ALL_SAMPLES.get(t, t)
            row = {"股票": label}
            for name, r in results.items():
                row[f"{name} 评分"] = round(r.score, 2)
                row[f"{name} 风险"] = f"{LEVEL_ICON[r.risk_level]} {r.risk_level}"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # 热力图
        st.subheader("风险热力图")
        fig_heatmap = comparison_heatmap(cmp_data, tickers_display=ALL_SAMPLES)
        st.plotly_chart(fig_heatmap, use_container_width=True)

        # 各股雷达图
        st.subheader("各股风险轮廓")
        radar_cols = st.columns(min(len(cmp_data), 3))
        for i, (t, results) in enumerate(cmp_data.items()):
            with radar_cols[i % len(radar_cols)]:
                label = ALL_SAMPLES.get(t, t)
                fig_r = radar_chart(results, title=label)
                st.plotly_chart(fig_r, use_container_width=True)

        # 导出 CSV
        st.divider()
        export_rows_cmp = []
        for t, results in cmp_data.items():
            for name, r in results.items():
                export_rows_cmp.append({
                    "股票": ALL_SAMPLES.get(t, t),
                    "代码": t,
                    "分析器": name,
                    "评分": r.score,
                    "风险等级": r.risk_level,
                    **r.details,
                })
        st.download_button(
            "📥 导出对比结果（CSV）",
            data=pd.DataFrame(export_rows_cmp).to_csv(index=False).encode("utf-8-sig"),
            file_name=f"FRIS_对比_{year_cmp}.csv",
            mime="text/csv",
        )
    elif len(selected_tickers) < 2:
        st.info("请选择至少 2 只股票进行对比")


# ══════════════════════════════════════════════════════════
# 页面 4：模型对比基准
# ══════════════════════════════════════════════════════════
elif page == "🏆 模型对比基准":
    import plotly.graph_objects as go

    st.title("🏆 模型对比基准")
    st.caption("对所有样本运行所有模型，统一评估预警能力")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶ 运行 Benchmark", type="primary"):
            with st.spinner("运行中..."):
                perf_df = run_benchmark(registry)

            if not perf_df.empty:
                st.subheader("性能指标")
                st.dataframe(perf_df.style.highlight_max(
                    subset=["Precision", "Recall", "F1"], color="#d4edda"
                ), use_container_width=True)

                # 柱状图
                fig = go.Figure()
                for metric in ["Precision", "Recall", "F1"]:
                    if metric in perf_df.columns:
                        fig.add_trace(go.Bar(name=metric, x=perf_df.index, y=perf_df[metric]))
                fig.update_layout(barmode="group", title="Precision / Recall / F1 对比", height=350)
                st.plotly_chart(fig, use_container_width=True)

                # 分布对比图
                st.subheader("评分分布对比")
                # 收集各模型的暴雷/对照组评分
                from data.loader import load_financial_data as _load
                from core.engine import Engine as _Engine
                _engine = _Engine(registry)

                distress_scores = {}
                control_scores = {}
                for name in registry.list():
                    distress_scores[name] = []
                    control_scores[name] = []

                for sample in DISTRESS_SAMPLES:
                    for y in sample["data_years"]:
                        try:
                            d = _load(sample["ticker"], y, fetch_market_cap=False, cache_only=True)
                            res = _engine.run(d)
                            for name, r in res.items():
                                distress_scores[name].append(r.score)
                        except Exception:
                            pass

                for sample in CONTROL_SAMPLES:
                    for y in sample["data_years"]:
                        try:
                            d = _load(sample["ticker"], y, fetch_market_cap=False, cache_only=True)
                            res = _engine.run(d)
                            for name, r in res.items():
                                control_scores[name].append(r.score)
                        except Exception:
                            pass

                dist_cols = st.columns(min(len(registry.list()), 3))
                for i, name in enumerate(registry.list()):
                    if distress_scores[name] and control_scores[name]:
                        with dist_cols[i % len(dist_cols)]:
                            fig_dist = distribution_comparison(
                                distress_scores[name], control_scores[name], name,
                            )
                            st.plotly_chart(fig_dist, use_container_width=True)

            else:
                st.info("样本量不足。请在 `data/cache/` 中放置对应 CSV 数据。")

    with col2:
        st.info(
            "**关于 Benchmark**\n\n"
            f"当前内置 {len(DISTRESS_SAMPLES)} 家暴雷样本 + "
            f"{len(CONTROL_SAMPLES)} 家对照样本。\n\n"
            f"已注册 {len(registry)} 个分析模型：{', '.join(registry.list())}\n\n"
            "在 `datasets/distress.py` 和 `datasets/control.py` "
            "中追加样本，并在 `data/cache/` 中放置对应 CSV 即可自动纳入。"
        )


# ══════════════════════════════════════════════════════════
# 页面 5：关于
# ══════════════════════════════════════════════════════════
elif page == "📚 关于本项目":
    st.title("📚 FRIS-AShare")
    st.markdown("""
**Financial Risk Intelligence System for Chinese A-Share Companies**

> 研究问题：经典西方财务风险模型在中国A股市场是否有效？如何构建更适合A股的风险评分体系？

---

### 系统架构
| 层次 | 内容 |
|------|------|
| **评分层** | 🏆 FRISK Ensemble（Top3 集成，测试集 AUC = 0.862） |
| **原创模型** | 🇨🇳 AS-Score（5因子A股专属模型，AUC = 0.844） |
| **西方模型** | 📊 Z/F/M/O/G/C-Score（6 个经典模型，经 A 股校准适配） |
| **数据层** | akshare 实时拉取 / 本地 CSV 缓存（120 家 × 3 年） |

---

### 四阶段研究路线
| 阶段 | 内容 | 关键成果 |
|------|------|---------|
| Phase 1 | 6 个西方模型基础实现 | 发现 A 股系统性偏差 |
| Phase 2 | 经济学约束校准 | O-Score AUC 0.506→0.780；发现 17.2% 集体漏检 |
| Phase 3 | AS-Score 原创模型 | AUC 0.844，捕获 87.5% 漏检案例 |
| Phase 4 | FRISK Ensemble 集成 | AUC 0.862，联合检出率 98.1% |

---

### 模型说明

#### 🏆 FRISK Ensemble（集成评分）
将 AS-Score + O-Score + M-Score 三个最强模型融合为统一的 FRISK 风险概率。
- 测试集 AUC = 0.862，训练/测试差异仅 0.003
- 精确度 87.2%（阈值 0.68 时）

#### 🇨🇳 AS-Score（A股专属模型）
原创 5 因子 Logistic Regression，专为中国 A 股设计：
| 因子 | 含义 | A股特色 |
|------|------|---------|
| NI_Par_R | 归母净利/净利 | ✅ 关联方信号 |
| AR_to_Rev | 应收账款/营收 | ✅ 盈余操纵信号 |
| RETA | 留存收益/总资产 | 历史盈利积累 |
| Asset_Gr | 总资产增长率 | 扩张节奏 |
| NITA | 净利润/总资产 | 当期盈利能力 |

#### 📊 六个西方经典模型（经A股校准）
| 模型 | 来源 | 核心维度 |
|------|------|---------|
| **Z-Score** | Altman (1968) | 综合财务健康 |
| **F-Score** | Piotroski (2000) | 盈利可持续性 |
| **M-Score** | Beneish (1999) | 盈余操纵嫌疑 |
| **O-Score** | Ohlson (1980) | 破产概率 |
| **G-Score** | Mohanram (2005) | 公司治理质量 |
| **C-Score** | Piotroski & So (2012) | 会计稳健性 |

---

### 如何扩展
新增分析器只需：
```python
class MyAnalyzer(Analyzer):
    name = "My-Score"
    def calculate(self, data): ...
    def explain(self, result): ...
    def data_requirements(self): ...

# 放在 analyzers/ 目录下即可被自动发现
```
""")
