"""
research/component_diagnosis.py — Phase 2A 成分分解诊断

对每个模型的成分因子做因子级分析，搞清楚暴雷组 vs 对照组的差异来源。
输出：驱动因子（有效）、干扰因子（被A股偏差扭曲）、弱因子、校准建议。

用法：
    from research.component_diagnosis import diagnose_all_models
    results = diagnose_all_models(registry)

或者直接运行：
    /opt/miniconda3/bin/python scripts/component_diagnosis.py
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import stats as scipy_stats

from core.registry import Registry
from core.engine import Engine
from data.loader import load_financial_data
from datasets.split import get_samples_by_split
from calibration.optimal_threshold import MODEL_DIRECTION


# ══════════════════════════════════════════════════════════════════════
# 1. MODEL_COMPONENTS — 每个模型的因子元数据
# ══════════════════════════════════════════════════════════════════════

MODEL_COMPONENTS = {
    # ── Z-Score (Altman 1968) ──────────────────────────────────────
    "Z-Score": {
        "factor_type": "continuous",
        "composite_key": "z_score",
        "model_direction": -1,  # higher score = safer
        "fields": {
            "X1_working_capital_ratio": {
                "label": "X1: 营运资本/总资产",
                "weight": 1.200,
                "meaning": "短期流动性",
                "us_benchmark": 0.15,
                "direction": -1,  # higher = safer
            },
            "X2_retained_earnings_ratio": {
                "label": "X2: 留存收益/总资产",
                "weight": 1.400,
                "meaning": "累计盈利能力",
                "us_benchmark": 0.20,
                "direction": -1,
            },
            "X3_ebit_ratio": {
                "label": "X3: EBIT/总资产",
                "weight": 3.300,
                "meaning": "主业盈利能力",
                "us_benchmark": 0.08,
                "direction": -1,
            },
            "X4_market_to_debt": {
                "label": "X4: 市值/总负债",
                "weight": 0.600,
                "meaning": "市场估值vs杠杆",
                "us_benchmark": 2.00,
                "direction": -1,
            },
            "X5_asset_turnover": {
                "label": "X5: 营收/总资产(资产周转率)",
                "weight": 0.999,
                "meaning": "运营效率",
                "us_benchmark": 1.40,
                "direction": -1,
                "known_issue": "A股重资产行业系统性偏低",
            },
        },
    },

    # ── F-Score (Piotroski 2000) ───────────────────────────────────
    "F-Score": {
        "factor_type": "binary",
        "composite_key": None,
        "model_direction": -1,  # higher score = safer
        "fields": {
            "F1_ROE_positive": {
                "label": "F1: ROE > 0",
                "weight": 1,
                "meaning": "盈利能力",
                "trigger_meaning": "公司盈利",
                "direction": -1,  # triggered=1 means healthy → low risk
            },
            "F2_CFO_positive": {
                "label": "F2: 经营现金流 > 0",
                "weight": 1,
                "meaning": "现金生成能力",
                "trigger_meaning": "经营现金流入",
                "direction": -1,
            },
            "F3_accrual_quality": {
                "label": "F3: CFO > 净利润",
                "weight": 1,
                "meaning": "应计项质量",
                "trigger_meaning": "利润含金量高",
                "direction": -1,
            },
            "F4_leverage_down": {
                "label": "F4: 长期负债率下降",
                "weight": 1,
                "meaning": "杠杆改善",
                "trigger_meaning": "去杠杆",
                "direction": -1,
            },
            "F5_liquidity_up": {
                "label": "F5: 流动比率上升",
                "weight": 1,
                "meaning": "流动性改善",
                "trigger_meaning": "短期偿债改善",
                "direction": -1,
            },
            "F6_no_dilution": {
                "label": "F6: 未增发新股",
                "weight": 1,
                "meaning": "股权稳定",
                "trigger_meaning": "无摊薄",
                "direction": -1,
            },
            "F7_gross_margin_up": {
                "label": "F7: 毛利率上升",
                "weight": 1,
                "meaning": "盈利质量改善",
                "trigger_meaning": "毛利扩张",
                "direction": -1,
            },
            "F8_asset_turnover_up": {
                "label": "F8: 资产周转率上升",
                "weight": 1,
                "meaning": "运营效率改善",
                "trigger_meaning": "周转加快",
                "direction": -1,
                "known_issue": "A股资产周转率基数偏低，同比改善容易触发",
            },
            "F9_asset_growth": {
                "label": "F9: 总资产增长",
                "weight": 1,
                "meaning": "规模扩张",
                "trigger_meaning": "资产增长",
                "direction": -1,
            },
        },
    },

    # ── M-Score (Beneish 1999) ─────────────────────────────────────
    "M-Score": {
        "factor_type": "continuous",
        "composite_key": "m_score",
        "model_direction": +1,  # higher score = riskier
        "fields": {
            "DSRI": {
                "label": "DSRI: 应收账款指数",
                "weight": 0.920,
                "meaning": "收入确认质量",
                "us_benchmark": 1.00,
                "direction": +1,  # higher = riskier
                "known_issue": "A股存在极端异常值(雅百特46.72)",
            },
            "GMI": {
                "label": "GMI: 毛利率指数",
                "weight": 0.528,
                "meaning": "利润率恶化",
                "us_benchmark": 1.00,
                "direction": +1,
            },
            "AQI": {
                "label": "AQI: 资产质量指数",
                "weight": 0.404,
                "meaning": "资产质量恶化",
                "us_benchmark": 1.00,
                "direction": +1,
            },
            "SGI": {
                "label": "SGI: 营收增长指数",
                "weight": 0.892,
                "meaning": "营收异常增长",
                "us_benchmark": 1.10,
                "direction": +1,
            },
            "DEPI": {
                "label": "DEPI: 折旧指数",
                "weight": -0.172,
                "meaning": "折旧政策变化",
                "us_benchmark": 1.00,
                "direction": +1,
            },
            "SGAI": {
                "label": "SGAI: 销管费用指数",
                "weight": 0.115,
                "meaning": "运营效率变化",
                "us_benchmark": 1.00,
                "direction": +1,
            },
            "LVGI": {
                "label": "LVGI: 杠杆指数",
                "weight": 0.472,
                "meaning": "杠杆变化",
                "us_benchmark": 1.00,
                "direction": +1,
            },
            "TATA": {
                "label": "TATA: 应计项/总资产",
                "weight": 4.679,
                "meaning": "盈利含金量",
                "us_benchmark": 0.02,
                "direction": +1,
            },
        },
    },

    # ── O-Score (Ohlson 1980) ──────────────────────────────────────
    "O-Score": {
        "factor_type": "mixed",  # 7 continuous + 2 binary
        "composite_key": "o_score",
        "model_direction": +1,  # higher score = riskier
        "fields": {
            "SIZE": {
                "label": "SIZE: log(总资产)",
                "weight": -0.407,
                "meaning": "公司规模",
                "us_benchmark": 20.0,  # log(≈5亿人民币)
                "direction": +1,
                "factor_type": "continuous",
                "known_issue": "A股公司资产规模普遍偏大,压缩O-Score分布",
            },
            "TLTA": {
                "label": "TLTA: 总负债/总资产",
                "weight": 6.03,
                "meaning": "杠杆水平",
                "us_benchmark": 0.45,
                "direction": +1,
                "factor_type": "continuous",
            },
            "WCTA": {
                "label": "WCTA: 营运资本/总资产",
                "weight": -1.43,
                "meaning": "短期流动性",
                "us_benchmark": 0.10,
                "direction": -1,
                "factor_type": "continuous",
            },
            "CLCA": {
                "label": "CLCA: 流动负债/流动资产",
                "weight": 0.0757,
                "meaning": "流动比率倒数",
                "us_benchmark": 0.70,
                "direction": +1,
                "factor_type": "continuous",
            },
            "OENEG": {
                "label": "OENEG: 资不抵债(0/1)",
                "weight": -1.72,
                "meaning": "资不抵债标记",
                "direction": +1,
                "factor_type": "binary",
            },
            "NITA": {
                "label": "NITA: 净利润/总资产",
                "weight": -2.37,
                "meaning": "盈利能力",
                "us_benchmark": 0.04,
                "direction": -1,
                "factor_type": "continuous",
            },
            "CFO": {
                "label": "CFO: 经营现金流/总负债",
                "weight": -1.83,
                "meaning": "现金偿债能力",
                "us_benchmark": 0.15,
                "direction": -1,
                "factor_type": "continuous",
            },
            "INTWO": {
                "label": "INTWO: 连续两年亏损(0/1)",
                "weight": 0.285,
                "meaning": "持续亏损标记",
                "direction": +1,
                "factor_type": "binary",
            },
            "CHIN": {
                "label": "CHIN: 净利润变化率",
                "weight": -0.521,
                "meaning": "盈利趋势",
                "us_benchmark": 0.0,
                "direction": -1,
                "factor_type": "continuous",
            },
        },
    },

    # ── G-Score (Mohanram 2005) ────────────────────────────────────
    "G-Score": {
        "factor_type": "binary",
        "composite_key": None,
        "model_direction": -1,  # higher score = safer
        "fields": {
            "G1_ROA_positive": {
                "label": "G1: ROA > 0",
                "weight": 1,
                "meaning": "盈利能力",
                "trigger_meaning": "资产回报为正",
                "direction": -1,  # triggered=1 means healthy
            },
            "G2_CFO_positive": {
                "label": "G2: 经营现金流 > 0",
                "weight": 1,
                "meaning": "现金生成",
                "trigger_meaning": "现金流入",
                "direction": -1,
            },
            "G3_ROA_improving": {
                "label": "G3: ROA改善",
                "weight": 1,
                "meaning": "盈利趋势",
                "trigger_meaning": "盈利改善",
                "direction": -1,
            },
            "G4_CFO_efficiency_improving": {
                "label": "G4: 现金流效率改善",
                "weight": 1,
                "meaning": "现金效率趋势",
                "trigger_meaning": "现金效率提升",
                "direction": -1,
            },
            "G5_RD_sustained": {
                "label": "G5: 研发持续投入",
                "weight": 1,
                "meaning": "创新投入",
                "trigger_meaning": "研发稳定",
                "direction": -1,
                "known_issue": "2018年前A股未强制披露研发费用,大量0值",
            },
            "G6_CapEx_sustained": {
                "label": "G6: 资本支出持续",
                "weight": 1,
                "meaning": "投资活动",
                "trigger_meaning": "投资稳定",
                "direction": -1,
            },
            "G7_SGA_sustained": {
                "label": "G7: 销管费用持续",
                "weight": 1,
                "meaning": "市场投入",
                "trigger_meaning": "市场投入稳定",
                "direction": -1,
            },
            "G8_Labor_investment": {
                "label": "G8: 劳动力投入增长",
                "weight": 1,
                "meaning": "人力投入",
                "trigger_meaning": "管理费用增长",
                "direction": -1,
            },
        },
    },

    # ── C-Score (Piotroski & So 2012) ──────────────────────────────
    "C-Score": {
        "factor_type": "binary",
        "composite_key": None,
        "model_direction": -1,  # higher score = safer (more conservative)
        "fields": {
            "C1_conservative_accruals": {
                "label": "C1: 应计项保守(CFO>NI)",
                "weight": 1,
                "meaning": "应计项质量",
                "trigger_meaning": "利润保守",
                "direction": -1,  # triggered=1 means conservative (healthy)
            },
            "C2_depreciation_accelerated": {
                "label": "C2: 折旧加速",
                "weight": 1,
                "meaning": "费用确认及时性",
                "trigger_meaning": "折旧加速",
                "direction": -1,
            },
            "C3_accruals_shrinking": {
                "label": "C3: 应计项缩小",
                "weight": 1,
                "meaning": "盈余管理减少",
                "trigger_meaning": "应计项收敛",
                "direction": -1,
            },
            "C4_core_earnings_improving": {
                "label": "C4: 核心盈利改善",
                "weight": 1,
                "meaning": "主业盈利质量",
                "trigger_meaning": "核心盈利好转",
                "direction": -1,
            },
            "C5_non_op_stable": {
                "label": "C5: 非营业利润稳定",
                "weight": 1,
                "meaning": "盈利结构",
                "trigger_meaning": "非营业利润可控",
                "direction": -1,
            },
            "C6_AR_not_inflated": {
                "label": "C6: 应收账款未膨胀",
                "weight": 1,
                "meaning": "收入确认质量",
                "trigger_meaning": "应收正常",
                "direction": -1,
            },
        },
    },
}


# ══════════════════════════════════════════════════════════════════════
# 2. 数据收集
# ══════════════════════════════════════════════════════════════════════

def collect_factor_data(
    registry: Registry,
    samples: list[dict],
    cache_only: bool = True,
) -> dict[str, dict[str, dict]]:
    """
    对训练集样本运行所有分析器，收集各因子的原始值。

    Args:
        registry: 分析器注册中心
        samples: 样本列表（含 ticker, data_years, label）
        cache_only: 仅从缓存加载

    Returns:
        {
            model_name: {
                factor_key: {
                    "distress": [values...],
                    "control":  [values...],
                }
            }
        }
    """
    engine = Engine(registry)

    # 初始化数据结构
    factor_data: dict[str, dict[str, dict]] = {}
    for model_name, meta in MODEL_COMPONENTS.items():
        factor_data[model_name] = {}
        for field_key in meta["fields"]:
            factor_data[model_name][field_key] = {"distress": [], "control": []}

    skipped = 0
    collected = 0

    for sample in samples:
        ticker = sample["ticker"]
        label = sample.get("label", 0)
        group = "distress" if label == 1 else "control"

        for year in sample.get("data_years", []):
            try:
                data = load_financial_data(
                    ticker, year,
                    fetch_market_cap=False,
                    cache_only=cache_only,
                )
                results = engine.run(data, ticker=ticker, year=year)

                for model_name, result in results.items():
                    if model_name not in MODEL_COMPONENTS:
                        continue
                    meta = MODEL_COMPONENTS[model_name]
                    composite_key = meta.get("composite_key")

                    for key, val in result.details.items():
                        # 跳过复合分 key
                        if key == composite_key:
                            continue
                        if key not in meta["fields"]:
                            continue
                        factor_data[model_name][key][group].append(val)

                collected += 1
            except Exception as e:
                skipped += 1
                print(f"  [Diagnosis] 跳过 {ticker} {year}: {e}")

    print(f"  收集完成: {collected} 条有效, {skipped} 条跳过")
    return factor_data


# ══════════════════════════════════════════════════════════════════════
# 3. 统计分析函数
# ══════════════════════════════════════════════════════════════════════

def _compute_auc(risk_scores: np.ndarray, y_true: np.ndarray) -> float:
    """
    手动计算 ROC-AUC（正确处理 tied values）。

    在每个唯一阈值处计算 TPR/FPR，避免逐元素 trapezoidal 计算
    在同分值组内产生偏差（对二值因子尤其重要）。

    risk_scores: 已统一方向（越高越危险）。
    """
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    if n_pos == 0 or n_neg == 0:
        return 0.5

    # 获取唯一阈值（降序：从最严格到最宽松）
    unique_thresholds = np.sort(np.unique(risk_scores))[::-1]

    # 在每个阈值处计算 (FPR, TPR)
    roc_points = [(0.0, 0.0)]  # 起点：无预测为正

    for threshold in unique_thresholds:
        predicted_pos = risk_scores >= threshold
        tp = int(np.sum(predicted_pos & (y_true == 1)))
        fp = int(np.sum(predicted_pos & (y_true == 0)))
        tpr = tp / n_pos
        fpr = fp / n_neg
        roc_points.append((fpr, tpr))

    # 终点：全部预测为正
    roc_points.append((1.0, 1.0))

    # Trapezoidal AUC
    auc = 0.0
    for i in range(1, len(roc_points)):
        fpr_prev, tpr_prev = roc_points[i - 1]
        fpr_cur, tpr_cur = roc_points[i]
        auc += (fpr_cur - fpr_prev) * (tpr_cur + tpr_prev) / 2

    return float(auc)


def _compute_factor_auc(
    d_vals: list[float],
    c_vals: list[float],
    direction: int,
) -> float:
    """
    计算单因子的 AUC。
    direction: +1 表示因子值越高越危险, -1 表示因子值越低越危险。
    """
    risk_d = np.array([direction * v for v in d_vals])
    risk_c = np.array([direction * v for v in c_vals])
    risk_all = np.concatenate([risk_d, risk_c])
    y_true = np.array([1] * len(risk_d) + [0] * len(risk_c))
    return _compute_auc(risk_all, y_true)


def _compute_continuous_stats(
    d_vals: list[float],
    c_vals: list[float],
    direction: int,
) -> dict:
    """计算连续因子的完整统计量"""
    d = np.array(d_vals, dtype=float)
    c = np.array(c_vals, dtype=float)

    n_d, n_c = len(d), len(c)
    if n_d < 2 or n_c < 2:
        return {"n_d": n_d, "n_c": n_c, "error": "insufficient data"}

    # 描述性统计
    mean_d, mean_c = float(np.mean(d)), float(np.mean(c))
    median_d, median_c = float(np.median(d)), float(np.median(c))
    std_d, std_c = float(np.std(d, ddof=1)), float(np.std(c, ddof=1))

    # Cohen's d
    pooled_std = math.sqrt(
        ((n_d - 1) * std_d ** 2 + (n_c - 1) * std_c ** 2)
        / max(n_d + n_c - 2, 1)
    )
    cohens_d = (mean_d - mean_c) / max(pooled_std, 1e-8)

    # 单因子 AUC
    auc = _compute_factor_auc(d_vals, c_vals, direction)

    # Welch's t-test
    try:
        t_stat, t_pval = scipy_stats.ttest_ind(d, c, equal_var=False)
        t_stat, t_pval = float(t_stat), float(t_pval)
    except Exception:
        t_stat, t_pval = 0.0, 1.0

    # Mann-Whitney U
    try:
        u_stat, u_pval = scipy_stats.mannwhitneyu(d, c, alternative="two-sided")
        u_stat, u_pval = float(u_stat), float(u_pval)
    except Exception:
        u_stat, u_pval = 0.0, 1.0

    return {
        "n_d": n_d,
        "n_c": n_c,
        "mean_d": round(mean_d, 4),
        "mean_c": round(mean_c, 4),
        "median_d": round(median_d, 4),
        "median_c": round(median_c, 4),
        "std_d": round(std_d, 4),
        "std_c": round(std_c, 4),
        "cohens_d": round(cohens_d, 4),
        "auc": round(auc, 4),
        "welch_t": round(t_stat, 4),
        "welch_p": round(t_pval, 6),
        "mw_u": round(u_stat, 2),
        "mw_p": round(u_pval, 6),
    }


def _compute_binary_stats(
    d_vals: list[float],
    c_vals: list[float],
    direction: int,
) -> dict:
    """计算二值因子的完整统计量"""
    d = np.array(d_vals, dtype=float)
    c = np.array(c_vals, dtype=float)

    n_d, n_c = len(d), len(c)
    if n_d < 2 or n_c < 2:
        return {"n_d": n_d, "n_c": n_c, "error": "insufficient data"}

    # 触发率
    trigger_rate_d = float(np.mean(d))
    trigger_rate_c = float(np.mean(c))
    trigger_gap = trigger_rate_d - trigger_rate_c

    # Cohen's d for binary
    pooled_std = math.sqrt(
        ((n_d - 1) * np.var(d, ddof=1) + (n_c - 1) * np.var(c, ddof=1))
        / max(n_d + n_c - 2, 1)
    )
    cohens_d = float(trigger_gap / max(pooled_std, 1e-8))

    # 单因子 AUC
    auc = _compute_factor_auc(d_vals, c_vals, direction)

    # 卡方检验
    tp = int(np.sum(d))  # distress triggered
    fn = n_d - tp
    tn = int(np.sum(1 - c))  # control not triggered
    fp = n_c - tn

    try:
        # 2x2 列联表
        table = np.array([[tp, fn], [fp, tn]])
        if np.min(table) < 5:
            # Fisher exact test for small samples
            _, chi2_p = scipy_stats.fisher_exact(table, alternative="two-sided")
            chi2_stat = 0.0
            test_used = "fisher"
        else:
            chi2_stat, chi2_p, _, _ = scipy_stats.chi2_contingency(table, correction=False)
            chi2_stat, chi2_p = float(chi2_stat), float(chi2_p)
            test_used = "chi2"
    except Exception:
        chi2_stat, chi2_p = 0.0, 1.0
        test_used = "none"

    return {
        "n_d": n_d,
        "n_c": n_c,
        "trigger_rate_d": round(trigger_rate_d, 4),
        "trigger_rate_c": round(trigger_rate_c, 4),
        "trigger_gap": round(trigger_gap, 4),
        "cohens_d": round(cohens_d, 4),
        "auc": round(auc, 4),
        "chi2_stat": round(chi2_stat, 4),
        "chi2_p": round(chi2_p, 6),
        "test_used": test_used,
    }


# ══════════════════════════════════════════════════════════════════════
# 4. 因子分类
# ══════════════════════════════════════════════════════════════════════

def classify_factor(
    stats_dict: dict,
    factor_meta: dict,
    factor_type: str,
    model_direction: int,
) -> tuple[str, str]:
    """
    将因子分类为 driving / interfering / weak。

    Returns:
        (classification, interpretation)
    """
    if "error" in stats_dict:
        return "weak", "数据不足，无法判断"

    label = factor_meta["label"]
    has_known_issue = "known_issue" in factor_meta

    if factor_type == "continuous":
        cohens_d = abs(stats_dict["cohens_d"])
        auc = stats_dict["auc"]

        # 检查 A 股系统性偏差
        us_benchmark = factor_meta.get("us_benchmark")
        control_mean = stats_dict["mean_c"]
        bias_ratio = 0.0
        if us_benchmark and us_benchmark != 0:
            direction = factor_meta["direction"]
            if direction == -1:
                # higher = safer, 检查 control 是否显著低于 benchmark
                bias_ratio = control_mean / us_benchmark
            else:
                bias_ratio = control_mean / us_benchmark

        is_interfering = has_known_issue or (
            us_benchmark and us_benchmark != 0
            and bias_ratio < 0.5  # A股对照均值不到美国基准的 50%
        )

        if is_interfering:
            interp = f"{label}: A股系统性偏差"
            if has_known_issue:
                interp += f"（{factor_meta['known_issue']}）"
            else:
                interp += f"（A股对照均值{control_mean:.2f} vs 美国基准{us_benchmark:.2f}）"
            return "interfering", interp

        if cohens_d >= 0.5 and auc >= 0.6:
            direction_word = "高" if stats_dict["cohens_d"] > 0 else "低"
            interp = (
                f"{label}: 区分度好 ✅ "
                f"(Cohen's d={cohens_d:.2f}, AUC={auc:.3f}, "
                f"暴雷组{direction_word}于对照组)"
            )
            return "driving", interp

        if cohens_d < 0.3 or auc < 0.55:
            return "weak", f"{label}: 区分度弱 (Cohen's d={cohens_d:.2f}, AUC={auc:.3f})"

        return "moderate", (
            f"{label}: 区分度中等 "
            f"(Cohen's d={cohens_d:.2f}, AUC={auc:.3f})"
        )

    else:  # binary
        trigger_gap = abs(stats_dict["trigger_gap"])
        auc = stats_dict["auc"]
        cohens_d = abs(stats_dict["cohens_d"])

        if has_known_issue:
            return "interfering", (
                f"{label}: 已知问题（{factor_meta['known_issue']}）"
            )

        if trigger_gap >= 0.20 and auc >= 0.6:
            direction_word = "高" if stats_dict["trigger_gap"] > 0 else "低"
            interp = (
                f"{label}: 区分度好 ✅ "
                f"(触发率差={trigger_gap:.0%}, AUC={auc:.3f}, "
                f"暴雷组触发率{direction_word}于对照组)"
            )
            return "driving", interp

        if trigger_gap < 0.10 or auc < 0.55:
            return "weak", (
                f"{label}: 区分度弱 "
                f"(触发率差={trigger_gap:.0%}, AUC={auc:.3f})"
            )

        return "moderate", (
            f"{label}: 区分度中等 "
            f"(触发率差={trigger_gap:.0%}, AUC={auc:.3f})"
        )


# ══════════════════════════════════════════════════════════════════════
# 5. 单模型诊断
# ══════════════════════════════════════════════════════════════════════

def diagnose_model(
    model_name: str,
    factor_data: dict[str, dict],
) -> dict:
    """
    对单个模型执行完整的成分分解诊断。

    Returns:
        {
            "model": str,
            "factor_results": {factor_key: {stats, classification, interpretation}},
            "summary": {"driving": int, "interfering": int, "weak": int, "moderate": int},
            "overall_interpretation": str,
            "calibration_guidance": dict,
        }
    """
    meta = MODEL_COMPONENTS[model_name]
    model_direction = meta["model_direction"]
    overall_type = meta["factor_type"]

    factor_results = {}
    classification_counts = {"driving": 0, "interfering": 0, "weak": 0, "moderate": 0}

    for field_key, field_meta in meta["fields"].items():
        d_vals = factor_data.get(field_key, {}).get("distress", [])
        c_vals = factor_data.get(field_key, {}).get("control", [])

        # 确定因子类型
        if overall_type == "mixed":
            factor_type = field_meta.get("factor_type", "continuous")
        else:
            factor_type = overall_type

        # 计算统计量
        direction = field_meta.get("direction", -1 * model_direction)

        if factor_type == "continuous":
            stats_dict = _compute_continuous_stats(d_vals, c_vals, direction)
        else:
            stats_dict = _compute_binary_stats(d_vals, c_vals, direction)

        # 分类
        classification, interpretation = classify_factor(
            stats_dict, field_meta, factor_type, model_direction
        )

        # 数据质量：检查零值比例（仅对连续因子有意义）
        zero_ratio_d = sum(1 for v in d_vals if v == 0) / max(len(d_vals), 1)
        zero_ratio_c = sum(1 for v in c_vals if v == 0) / max(len(c_vals), 1)
        data_quality_flag = ""
        # 二值因子(0/1)的零值比例是正常的，不需要标记
        if factor_type == "continuous" and (zero_ratio_d > 0.3 or zero_ratio_c > 0.3):
            data_quality_flag = f"⚠️ 零值比例高(暴雷{zero_ratio_d:.0%}/对照{zero_ratio_c:.0%}),可能为缺失数据"

        factor_results[field_key] = {
            "label": field_meta["label"],
            "factor_type": factor_type,
            "stats": stats_dict,
            "classification": classification,
            "interpretation": interpretation,
            "data_quality": data_quality_flag,
        }
        classification_counts[classification] = classification_counts.get(classification, 0) + 1

    # 生成整体解释
    overall_interp = _generate_overall_interpretation(
        model_name, meta, factor_results, classification_counts
    )

    # 生成校准建议
    calibration_guidance = _generate_calibration_guidance(
        model_name, meta, factor_results, classification_counts
    )

    return {
        "model": model_name,
        "factor_results": factor_results,
        "summary": classification_counts,
        "overall_interpretation": overall_interp,
        "calibration_guidance": calibration_guidance,
    }


def _generate_overall_interpretation(
    model_name: str,
    meta: dict,
    factor_results: dict,
    counts: dict,
) -> str:
    """为单个模型生成整体经济学解释"""
    lines = []

    driving = [
        (k, v) for k, v in factor_results.items()
        if v["classification"] == "driving"
    ]
    interfering = [
        (k, v) for k, v in factor_results.items()
        if v["classification"] == "interfering"
    ]
    weak = [
        (k, v) for k, v in factor_results.items()
        if v["classification"] == "weak"
    ]

    if interfering:
        factor_names = ", ".join(v["label"].split(":")[0] for _, v in interfering)
        reasons = "; ".join(v["interpretation"] for _, v in interfering)
        lines.append(
            f"**{model_name} 在 A 股的失效主因**：干扰因子 {factor_names}。"
            f"{reasons}"
        )

    if driving:
        factor_names = ", ".join(v["label"].split(":")[0] for _, v in driving)
        lines.append(
            f"**有效因子**：{factor_names}，这些因子在 A 股保留了区分能力。"
        )

    if weak:
        factor_names = ", ".join(v["label"].split(":")[0] for _, v in weak)
        lines.append(
            f"**弱因子**：{factor_names}，区分度有限但不会扭曲总分。"
        )

    return "\n".join(lines)


def _generate_calibration_guidance(
    model_name: str,
    meta: dict,
    factor_results: dict,
    counts: dict,
) -> dict:
    """为 Phase 2B 生成结构化校准建议"""
    driving_factors = []
    interfering_factors = []
    weight_adjustments = {}
    outlier_factors = []

    for key, result in factor_results.items():
        field_meta = meta["fields"][key]
        cls = result["classification"]

        if cls == "driving":
            driving_factors.append(key)
        elif cls == "interfering":
            interfering_factors.append(key)
            # 建议降低干扰因子权重
            original_weight = field_meta.get("weight", 1)
            if original_weight != 0:
                weight_adjustments[key] = {
                    "original": original_weight,
                    "suggested": round(original_weight * 0.5, 3),
                    "reason": result["interpretation"],
                }

        # 检测异常值因子
        stats = result.get("stats", {})
        if result.get("factor_type") == "continuous":
            std_d = stats.get("std_d", 0)
            std_c = stats.get("std_c", 0)
            mean_d = stats.get("mean_d", 0)
            if std_d > abs(mean_d) * 3 and std_d > 1:
                outlier_factors.append({
                    "factor": key,
                    "reason": f"暴雷组标准差({std_d:.2f})远超均值({mean_d:.2f})",
                })

    return {
        "driving_factors": driving_factors,
        "interfering_factors": interfering_factors,
        "weight_adjustments": weight_adjustments,
        "outlier_factors": outlier_factors,
        "has_interfering": len(interfering_factors) > 0,
        "needs_threshold_adjustment": counts.get("interfering", 0) > 0 or counts.get("weak", 0) > 0,
    }


# ══════════════════════════════════════════════════════════════════════
# 6. Markdown 报告生成
# ══════════════════════════════════════════════════════════════════════

INTERMEDIATE_DIR = Path(__file__).parent.parent / "intermediate_results"
INTERMEDIATE_FILE = INTERMEDIATE_DIR / "03_component_diagnosis.md"


def generate_markdown_report(
    all_results: dict[str, dict],
    n_train: int,
    n_distress: int,
    n_control: int,
    n_observations: int,
) -> str:
    """生成完整的 Markdown 诊断报告"""
    lines = [
        f"# 中间结果 #03：Phase 2A 成分分解诊断",
        "",
        f"**生成时间**：{date.today()}（Phase 2A 完成后）",
        f"**数据规模**：训练集 {n_train} 家（暴雷 {n_distress} + 对照 {n_control}），{n_observations} 条年观测",
        f"**方法**：因子级分布比较 + Cohen's d + 单因子 AUC + Welch's t-test",
        f"**因子分类标准**：",
        f"  - 驱动因子：|Cohen's d| ≥ 0.5 且 AUC ≥ 0.6（连续） / |触发率差| ≥ 20% 且 AUC ≥ 0.6（二值）",
        f"  - 干扰因子：A股系统性偏差（对照均值 < 美国基准 50%）或有已知结构性问题",
        f"  - 弱因子：|Cohen's d| < 0.3 或 AUC < 0.55",
        "",
        "---",
        "",
        "## 一、总览",
        "",
        "| 模型 | 因子总数 | 🟢 驱动因子 | ⚠️ 干扰因子 | 🔵 弱因子 | 🟡 中等 | 核心诊断 |",
        "|------|:------:|:--------:|:--------:|:------:|:------:|---------|",
    ]

    for model_name, result in all_results.items():
        s = result["summary"]
        driving = s.get("driving", 0)
        interfering = s.get("interfering", 0)
        weak = s.get("weak", 0)
        moderate = s.get("moderate", 0)
        total = driving + interfering + weak + moderate

        # 核心诊断一句话
        if interfering > 0:
            diag = f"{interfering}个干扰因子拖累"
        elif driving >= total * 0.6:
            diag = "大部分因子有效"
        else:
            diag = "部分因子有效"

        lines.append(
            f"| {model_name} | {total} | {driving} | {interfering} | {weak} | {moderate} | {diag} |"
        )

    lines.extend(["", "---", "", "## 二、逐模型详细分析", ""])

    model_idx = 1
    for model_name, result in all_results.items():
        lines.extend(_format_model_section(model_idx, model_name, result))
        model_idx += 1

    # 跨模型共性发现
    lines.extend(_format_cross_model_section(all_results))

    # Phase 2B 校准建议
    lines.extend(_format_calibration_section(all_results))

    return "\n".join(lines)


def _format_model_section(idx: int, model_name: str, result: dict) -> list[str]:
    """格式化单个模型的详细分析"""
    meta = MODEL_COMPONENTS[model_name]
    overall_type = meta["factor_type"]
    lines = [
        f"### 2.{idx} {model_name}",
        "",
        result["overall_interpretation"],
        "",
    ]

    factor_results = result["factor_results"]

    if overall_type in ("continuous", "mixed"):
        # 连续因子表
        lines.append(
            "| 因子 | 暴雷均值 | 对照均值 | Cohen's d | AUC | Welch p | 分类 |"
        )
        lines.append(
            "|------|:------:|:------:|:-------:|:---:|:------:|:----:|"
        )
        for key, fr in factor_results.items():
            if fr["factor_type"] == "continuous":
                s = fr["stats"]
                if "error" in s:
                    lines.append(f"| {fr['label']} | — | — | — | — | — | 数据不足 |")
                    continue
                cls_icon = {"driving": "✅", "interfering": "⚠️", "weak": "🔵", "moderate": "🟡"}
                icon = cls_icon.get(fr["classification"], "")
                p_flag = "***" if s.get("welch_p", 1) < 0.001 else ""
                lines.append(
                    f"| {fr['label']} "
                    f"| {s['mean_d']:.4f} | {s['mean_c']:.4f} "
                    f"| {s['cohens_d']:.3f} | {s['auc']:.3f} "
                    f"| {s.get('welch_p', 1):.4f}{p_flag} "
                    f"| {icon} {fr['classification']} |"
                )
        lines.append("")

    if overall_type in ("binary", "mixed"):
        # 二值因子表
        lines.append(
            "| 因子 | 暴雷触发率 | 对照触发率 | 触发率差 | AUC | p值 | 分类 |"
        )
        lines.append(
            "|------|:-------:|:-------:|:-----:|:---:|:---:|:----:|"
        )
        for key, fr in factor_results.items():
            if fr["factor_type"] == "binary":
                s = fr["stats"]
                if "error" in s:
                    lines.append(f"| {fr['label']} | — | — | — | — | — | 数据不足 |")
                    continue
                cls_icon = {"driving": "✅", "interfering": "⚠️", "weak": "🔵", "moderate": "🟡"}
                icon = cls_icon.get(fr["classification"], "")
                lines.append(
                    f"| {fr['label']} "
                    f"| {s['trigger_rate_d']:.1%} | {s['trigger_rate_c']:.1%} "
                    f"| {s['trigger_gap']:+.1%} | {s['auc']:.3f} "
                    f"| {s.get('chi2_p', 1):.4f} "
                    f"| {icon} {fr['classification']} |"
                )
        lines.append("")

    # 数据质量警告
    quality_issues = [
        fr for fr in factor_results.values() if fr.get("data_quality")
    ]
    if quality_issues:
        lines.append("**数据质量警告**：")
        for fr in quality_issues:
            lines.append(f"- {fr['label']}: {fr['data_quality']}")
        lines.append("")

    # 干扰因子详细解释
    interfering = [
        (k, v) for k, v in factor_results.items()
        if v["classification"] == "interfering"
    ]
    if interfering:
        lines.append("**干扰因子详解**：")
        for key, fr in interfering:
            field_meta = meta["fields"][key]
            lines.append(f"- **{fr['label']}**：{fr['interpretation']}")
            if "us_benchmark" in field_meta:
                stats = fr["stats"]
                lines.append(
                    f"  - A股对照均值: {stats.get('mean_c', stats.get('trigger_rate_c', '?'))} "
                    f"vs 美国论文基准: {field_meta['us_benchmark']}"
                )
                lines.append(f"  - 原始权重: {field_meta['weight']}")
        lines.append("")

    # 校准指引
    guidance = result["calibration_guidance"]
    lines.append("**校准指引**：")
    if guidance["driving_factors"]:
        labels = [
            meta["fields"][k]["label"].split(":")[0]
            for k in guidance["driving_factors"]
        ]
        lines.append(f"- 保留并依赖的因子: {', '.join(labels)}")
    if guidance["interfering_factors"]:
        labels = [
            meta["fields"][k]["label"].split(":")[0]
            for k in guidance["interfering_factors"]
        ]
        lines.append(f"- 需降低权重的因子: {', '.join(labels)}")
        for k, adj in guidance["weight_adjustments"].items():
            lines.append(
                f"  - {meta['fields'][k]['label']}: {adj['original']} → {adj['suggested']}"
            )
    if guidance["outlier_factors"]:
        lines.append("- 异常值敏感因子:")
        for of in guidance["outlier_factors"]:
            lines.append(f"  - {meta['fields'][of['factor']]['label']}: {of['reason']}")
    if not guidance["interfering_factors"] and not guidance["outlier_factors"]:
        lines.append("- 模型在 A 股因子结构基本合理，阈值调整即可")
    lines.extend(["", "---", ""])

    return lines


def _format_cross_model_section(all_results: dict) -> list[str]:
    """跨模型共性发现"""
    lines = [
        "## 三、跨模型共性发现",
        "",
        "### 3.1 A股系统性偏差因子",
        "",
    ]

    all_interfering = []
    for model_name, result in all_results.items():
        meta = MODEL_COMPONENTS[model_name]
        for key, fr in result["factor_results"].items():
            if fr["classification"] == "interfering":
                all_interfering.append((model_name, fr["label"], fr["interpretation"]))

    if all_interfering:
        for model, label, interp in all_interfering:
            lines.append(f"- **{model} / {label}**：{interp}")
    else:
        lines.append("未发现显著的跨模型系统性偏差。")

    # 找出所有模型中最具区分力的因子
    lines.extend(["", "### 3.2 最具区分力的因子（跨模型排名）", ""])
    all_driving = []
    for model_name, result in all_results.items():
        meta = MODEL_COMPONENTS[model_name]
        for key, fr in result["factor_results"].items():
            if fr["classification"] == "driving":
                auc = fr["stats"].get("auc", 0)
                all_driving.append((model_name, fr["label"], auc))

    all_driving.sort(key=lambda x: x[2], reverse=True)
    if all_driving:
        lines.append("| 排名 | 模型 | 因子 | 单因子AUC |")
        lines.append("|:---:|------|------|:-------:|")
        for i, (model, label, auc) in enumerate(all_driving[:15], 1):
            lines.append(f"| {i} | {model} | {label} | {auc:.3f} |")
    else:
        lines.append("未发现强驱动因子。")

    lines.extend(["", "---", ""])
    return lines


def _format_calibration_section(all_results: dict) -> list[str]:
    """Phase 2B 校准建议"""
    lines = [
        "## 四、Phase 2B 校准建议摘要",
        "",
        "以下建议供 Phase 2B 校准引擎参考，提供经济学依据约束阈值搜索空间。",
        "",
    ]

    for model_name, result in all_results.items():
        guidance = result["calibration_guidance"]
        meta = MODEL_COMPONENTS[model_name]

        lines.append(f"### {model_name}")
        lines.append("")

        if guidance["has_interfering"]:
            lines.append("- ⚠️ 存在干扰因子，校准时需考虑:")
            for k in guidance["interfering_factors"]:
                adj = guidance["weight_adjustments"].get(k, {})
                if adj:
                    lines.append(
                        f"  - {meta['fields'][k]['label']}: "
                        f"建议权重从 {adj['original']} 降至 {adj['suggested']}"
                    )
                else:
                    lines.append(f"  - {meta['fields'][k]['label']}")
        else:
            lines.append("- ✅ 无干扰因子，原模型结构在 A 股基本适用")

        if guidance["outlier_factors"]:
            lines.append("- ⚠️ 异常值敏感因子，校准前需 IQR 过滤:")
            for of in guidance["outlier_factors"]:
                lines.append(f"  - {meta['fields'][of['factor']]['label']}")

        if guidance["needs_threshold_adjustment"]:
            lines.append("- 🔄 阈值需调整（不能直接使用原版阈值）")
        else:
            lines.append("- 原版阈值可能已经适用")

        lines.append("")

    lines.extend(["---", "", f"*报告生成于 {date.today()}*"])
    return lines


# ══════════════════════════════════════════════════════════════════════
# 7. 顶层入口
# ══════════════════════════════════════════════════════════════════════

def diagnose_all_models(registry: Registry | None = None) -> dict[str, dict]:
    """
    在训练集上对所有模型执行成分分解诊断。

    Args:
        registry: 分析器注册中心（None 时自动创建）

    Returns:
        {model_name: diagnosis_result} 结构化结果
    """
    # 1. 初始化
    if registry is None:
        registry = Registry()
        registry.register_all()

    # 2. 获取训练集
    print("[Phase 2A] 获取训练集样本...")
    train_samples = get_samples_by_split("train")
    n_distress = sum(1 for s in train_samples if s["label"] == 1)
    n_control = sum(1 for s in train_samples if s["label"] == 0)
    n_observations = sum(len(s.get("data_years", [])) for s in train_samples)
    print(f"  训练集: {len(train_samples)} 家 (暴雷 {n_distress} + 对照 {n_control})")
    print(f"  年观测数: {n_observations}")

    # 3. 收集因子数据
    print("\n[Phase 2A] 收集因子级数据...")
    factor_data = collect_factor_data(registry, train_samples, cache_only=True)

    # 4. 逐模型诊断
    print("\n[Phase 2A] 执行成分分解诊断...")
    all_results = {}
    for model_name in MODEL_COMPONENTS:
        print(f"\n  诊断 {model_name}...")
        result = diagnose_model(model_name, factor_data[model_name])
        all_results[model_name] = result
        s = result["summary"]
        print(
            f"    驱动={s.get('driving', 0)}, "
            f"干扰={s.get('interfering', 0)}, "
            f"弱={s.get('weak', 0)}, "
            f"中等={s.get('moderate', 0)}"
        )

    # 5. 生成报告
    print("\n[Phase 2A] 生成诊断报告...")
    report = generate_markdown_report(
        all_results, len(train_samples),
        n_distress, n_control, n_observations,
    )

    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(INTERMEDIATE_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  报告已保存: {INTERMEDIATE_FILE}")

    return all_results


def get_calibration_guidance(results: dict[str, dict] | None = None) -> dict:
    """
    返回 Phase 2B 可消费的结构化校准建议。

    Args:
        results: diagnose_all_models() 的返回值（None 时自动运行）

    Returns:
        {model_name: calibration_guidance_dict}
    """
    if results is None:
        results = diagnose_all_models()

    return {
        model_name: result["calibration_guidance"]
        for model_name, result in results.items()
    }
