# FRISK Analyzer — A 股财务风险分析系统

> **Financial Risk Intelligence System for Chinese A-Share Companies**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)]()
[![License](https://img.shields.io/badge/License-MIT-green)]()
[![Tests](https://img.shields.io/badge/Tests-122%20passed-brightgreen)]()

一套面向中国 A 股市场的多维度财务风险分析系统。从 6 个西方经典模型的校准适配，到 A 股原创 AS-Score 模型的从零构建，再到 7 模型 FRISK 集成评分，形成完整的研究闭环。

## 性能

| 指标 | 值 |
|---|---|
| FRISK 测试集 AUC | **0.862** |
| FRISK 5 折 CV AUC | **0.865 ± 0.037** |
| Year-3 提前预警 AUC | **0.888** |
| 全量精确度（阈值 70%） | **92.0%** |
| 误报率 | **5.0%** |
| 联合检出率 | **98.1%** |
| 误报灰度分析 | 78% 存在经营压力 / 样本量仅 9 例 |

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 启动 Web 界面
streamlit run app.py
```

浏览器打开 `http://localhost:8501`，选择股票和年份即可分析。

## 命令行使用

```python
from core import Registry, Engine
from analyzers.ensemble import FRISKEnsembleAnalyzer
from data.loader import load_financial_data

reg = Registry()
reg.register_all()
reg.register(FRISKEnsembleAnalyzer())
engine = Engine(reg)

# 分析任意股票
data = load_financial_data("000002", 2019)
results = engine.run(data, ticker="000002", year=2019)

# FRISK 综合评分
frisk = results["FRISK Ensemble"]
print(f"FRISK: {frisk.score:.1%} → {frisk.risk_level}")

# 各维度诊断
for key in ["Z", "F", "M", "O", "G", "C", "AS"]:
    r = results[f"{key}-Score (Calibrated)"]
    print(f"  {key}: {r.score:.2f} → {r.risk_level}")
```

## 项目结构

```
frisk-analyzer/
├── app.py                         # Streamlit Web 界面
├── diagnose.py                    # CLI 诊断入口
├── pyproject.toml                 # 项目元数据 & 依赖声明
├── LICENSE                        # MIT License
├── REPORT.md                      # 正式学术报告
├── ROADMAP.md                     # 四阶段研究路线图（已完成）
├── core/                          # 核心框架
│   ├── registry.py                # 分析器注册中心（自动发现）
│   ├── engine.py                  # 分析引擎
│   └── explanation.py             # 解释引擎
├── analyzers/                     # 模型实现
│   ├── base.py                    # 分析器抽象基类
│   ├── z_score.py / *_calibrated  # Z-Score (Altman 1968)
│   ├── f_score.py / *_calibrated  # F-Score (Piotroski 2000)
│   ├── m_score.py / *_calibrated  # M-Score (Beneish 1999)
│   ├── o_score.py / *_calibrated  # O-Score (Ohlson 1980)
│   ├── g_score.py / *_calibrated  # G-Score (Mohanram 2005)
│   ├── c_score.py / *_calibrated  # C-Score (Piotroski & So 2012)
│   ├── as_score.py / *_calibrated # ★ AS-Score (A股原创模型)
│   └── ensemble.py                # ★ FRISK Ensemble 集成
├── calibration/                   # 校准引擎
│   ├── thresholds.json            # 6 模型校准阈值
│   ├── as_score_params.json       # AS-Score 参数
│   ├── ensemble_params.json       # Ensemble 参数
│   ├── economic_constraints.py    # 经济学约束模块
│   └── optimal_threshold.py       # 最优阈值搜索
├── data/                          # 数据层
│   ├── loader.py                  # 数据加载器 (akshare + CSV)
│   └── cache/                     # 财务数据缓存 (需自行下载)
├── datasets/                      # 样本定义
│   ├── split.py                   # 公司级 train/test 划分 (seed=42)
│   ├── distress.py                # 60 家暴雷样本列表
│   ├── control.py                 # 60 家对照样本列表
│   ├── research_sample_v2.csv     # 316 家行业匹配样本 (158+158)
│   ├── genuine_delisted_library.csv # 356 家退市公司库
│   ├── genuine_st_library.csv     # 234 家 ST 公司库
│   ├── fraud_library_v1.csv       # 28 家证监会处罚案例
│   └── sample_builder.py          # 行业匹配对照组生成
├── screening/                     # 样本筛选
│   └── distress_screener.py       # 暴雷公司自动筛选
├── research/                      # 研究工具（Phase 2-5）
│   ├── component_diagnosis.py     # 成分分解诊断（因子级分析）
│   ├── cross_validation.py        # 5 折公司级交叉验证
│   ├── temporal_validation.py     # 时间维度验证（Year-3/2/1）
│   ├── bootstrap.py               # Bootstrap 置信区间 (B=1000)
│   ├── significance_test.py       # 统计显著性检验
│   ├── benchmark.py               # 模型基准评估
│   ├── ensemble_analysis.py       # 集成策略对比分析
│   ├── case_study.py              # 典型案例分析
│   └── report_generator.py        # 研究报告自动生成
├── scripts/                       # 可执行脚本
│   ├── calibrate_thresholds.py    # 校准流水线
│   ├── run_validation.py          # 综合验证编排
│   ├── reproduce_all.py           # 一键复现入口
│   ├── run_component_diagnosis.py # 成分诊断运行
│   ├── download_data.py           # 批量数据下载
│   ├── download_new_sample.py     # 扩展样本下载
│   ├── retry_download.py          # 下载重试脚本
│   ├── quick_calibrate.py         # 快速校准验证
│   └── generate_figures.py        # 图表生成
├── tests/                         # 单元测试 (122 个测试)
└── viz/                           # 可视化图表
```

## 五阶段研究路线

| 阶段 | 内容 | 关键成果 |
|---|---|---|
| **Phase 1** | 6 个西方模型基础实现 | 发现 A 股系统性偏差，原版阈值普遍失效 |
| **Phase 2** | 经济学约束校准 | O-Score AUC 0.506→0.780；发现 17.2% 集体漏检 |
| **Phase 3** | AS-Score 原创模型 | AUC 0.844，5 因子全部系数方向正确 |
| **Phase 4** | FRISK Ensemble 集成 | AUC 0.862，精确度 92.0%，误报率 5.0% |
| **Phase 5** | 严格验证 | CV 0.865±0.037，Year-3 AUC 0.888，误报灰度 78% 含风险事件 |

### AS-Score 模型（Phase 3 核心）

原创 5 因子 Logistic Regression，专为中国 A 股设计：

```
AS-Score = 3
    -9 × RETA_std      留存收益/总资产（历史盈利积累）
    -2 × NITA_std      净利润/总资产（当期盈利能力）
   +10 × AR_to_Rev_std  应收账款/营收（A股特有：盈余操纵信号）
    -4 × Asset_Gr_std  总资产增长率（扩张节奏）
   -10 × NI_Par_R_std  归母净利/净利（A股特有：关联方信号）
```

权重最大的两个因子（±10）都是 A 股特色因子。

### FRISK Ensemble（Phase 4 核心）

混合集成架构：
- **评分层**：Top3 (AS + O + M) Raw LogReg → FRISK 概率
- **诊断层**：全部 7 维度独立评分 + 风险分级

## 数据

- **样本**：120 家 A 股上市公司（60 暴雷 + 60 对照）
- **扩展样本**：316 家行业匹配样本（158 暴雷 + 158 对照）
- **风险事件库**：356 家退市 + 234 家 ST + 28 家证监会处罚
- **时间跨度**：每家 3 年财务数据
- **数据来源**：akshare（新浪财经/东方财富）
- **划分**：公司级分层 train/test（防数据泄露）

### 数据下载

```bash
# 批量下载财务数据
python scripts/download_data.py

# 或下载扩展样本数据
python scripts/download_new_sample.py
```

## Web 界面功能

| 页面 | 说明 |
|------|------|
| 📋 单股诊断 | FRISK 概率 + 7 维度风险矩阵 + 雷达图 + 报告导出 |
| 📈 时间序列 | 评分趋势 + 风险热力图 + 面积趋势图 |
| 📊 多股对比 | 横向对比表 + 风险热力图 + 各股雷达图 |
| 🏆 模型基准 | Precision/Recall/F1 + 评分分布对比 |
| 📚 关于 | 项目文档（含四阶段路线图） |

## 扩展模型

新增分析器只需继承 `Analyzer` 基类，放在 `analyzers/` 目录下即可被自动发现：

```python
from analyzers.base import Analyzer, AnalysisResult

class MyScoreAnalyzer(Analyzer):
    name = "My-Score"
    description = "我的自定义模型"
    default_thresholds = {"high": 1.0, "low": 0.5}

    def calculate(self, data: dict) -> AnalysisResult:
        # 实现计算逻辑
        ...
    def explain(self, result: AnalysisResult) -> str:
        # 实现解释逻辑
        ...
    def data_requirements(self) -> list[str]:
        return ["total_assets", "net_income", ...]
```

## 未来工作

- 添加其他应收款（关联方占款直接指标）、审计意见类型等 A 股特色数据字段
- 行业分层校准（金融/地产/制造业风险模式差异大）
- 扩大样本到全 A 股 5000+ 公司
- 多期滚动预测（从 t-1 年报预测 t 年风险）

## 技术栈

- Python 3.10+
- Streamlit（Web 界面）
- scikit-learn（Logistic Regression）
- akshare（A 股数据源）
- Plotly（可视化）

## 许可证

MIT License — 详见 [LICENSE](LICENSE) 文件。

## 引用

如果本研究对您的工作有帮助，欢迎引用：

```
@software{frisk_analyzer_2026,
  title       = {FRISK Analyzer: A Multi-Dimensional Financial Risk Early Warning System for Chinese A-Share Market},
  year        = {2026},
  url         = {https://github.com/username/frisk-analyzer}
}
```
