"""
calibration/economic_constraints.py — 校准经济学约束

每个约束都有明确的经济学/金融学依据，来源可追溯到：
  - Phase 2A 成分分解诊断（intermediate_results/03_component_diagnosis.md）
  - 文献综述（intermediate_results/04_literature_review.md）

设计原则：
  1. 所有约束都有经济学解释，不做"因为 AUC 更高所以调"的无依据调整
  2. 防止前视偏差（look-ahead bias）：约束仅基于训练集诊断 + 学术文献
  3. 约束限制阈值搜索空间，但不硬编码具体阈值

使用方式：
    from calibration.economic_constraints import get_model_constraints
    constraints = get_model_constraints("Z-Score")
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FactorConstraint:
    """单个因子的经济学约束"""
    factor_key: str
    reason: str               # 经济学依据（一句话）
    source: str               # 来源（Phase 2A / 文献编号）
    needs_iqr_filter: bool = False  # 是否需要 IQR 异常值过滤
    iqr_multiplier: float = 1.5     # IQR 过滤倍数


@dataclass
class ModelConstraint:
    """单个模型的完整经济学约束"""
    model_name: str

    # --- 异常值过滤 ---
    outlier_factors: list[FactorConstraint] = field(default_factory=list)
    """需要在校准前做 IQR 过滤的因子（及其经济学依据）"""

    # --- 阈值搜索空间限制 ---
    threshold_range: dict = field(default_factory=dict)
    """阈值搜索空间的合理范围约束。
    格式: {"high": (min, max), "low": (min, max)}
    原因：A股结构性偏差导致原版阈值范围可能不合理"""

    threshold_range_reason: str = ""
    """阈值范围约束的经济学依据"""

    # --- 已知数据质量问题 ---
    data_quality_warnings: list[str] = field(default_factory=list)
    """数据质量警告（校准时需注意但不一定排除）"""

    # --- 经济学解释模板 ---
    calibration_narrative: str = ""
    """一段话解释这个模型为什么需要校准以及校准方向"""


# ══════════════════════════════════════════════════════════════════════
# 6 个模型的经济学约束定义
# ══════════════════════════════════════════════════════════════════════

_MODEL_CONSTRAINTS: dict[str, ModelConstraint] = {
    # ── Z-Score ──────────────────────────────────────────────────────
    "Z-Score": ModelConstraint(
        model_name="Z-Score",
        outlier_factors=[],  # Z-Score 连续因子无极端异常值问题
        threshold_range={
            "high": (0.0, 3.0),   # 原版2.99，A股系统性偏低 → 上限放宽到3.0即可
            "low": (-1.0, 2.0),   # 原版1.81，A股值偏低 → 下限允许负值
        },
        threshold_range_reason=(
            "Z-Score 3/5 因子受 A 股结构性偏差影响（Phase 2A）："
            "X5(资产周转率)对照均值0.15 vs 美国基准1.4；"
            "X4(市值/负债)98%为零值退化为账面指标；"
            "X3(EBIT率)对照均值0.03 vs 美国基准0.08。"
            "三个因子系统性偏低导致 Z-Score 在 A 股整体偏低，"
            "阈值需大幅下移。文献佐证：EMS模型(Altman 1995)已移除资产周转率因子（文献#04）。"
        ),
        data_quality_warnings=[
            "X4(市值/总负债): 98% 零值，market_cap 未正确填充，退化为账面权益/负债",
        ],
        calibration_narrative=(
            "Z-Score 是 A 股适配问题最严重的模型。5 个因子中 3 个被 A 股结构性偏差扭曲："
            "资产周转率偏低（重资产行业）、市值/负债数据缺失、EBIT率整体偏低。"
            "校准方向：阈值大幅下移。仅 X2(留存收益/总资产, AUC=0.774) 保留可靠区分力。"
        ),
    ),

    # ── F-Score ──────────────────────────────────────────────────────
    "F-Score": ModelConstraint(
        model_name="F-Score",
        outlier_factors=[],
        threshold_range={
            "high": (3, 9),    # 原版7，A股可能需要更宽松
            "low": (1, 5),     # 原版4
        },
        threshold_range_reason=(
            "F-Score 9 个二值因子中仅 F1(ROE>0, AUC=0.714) 和 F9(总资产增长, AUC=0.663) "
            "有可靠区分力（Phase 2A）。F8(资产周转率上升)被 A 股基数偏低扭曲。"
            "多数因子区分度弱，导致 F-Score 在 A 股区分力有限（Phase 1.5A AUC=0.67）。"
        ),
        data_quality_warnings=[
            "F8(资产周转率上升): A股资产周转率基数偏低，同比改善容易触发，属已知干扰因子",
        ],
        calibration_narrative=(
            "F-Score 的因子结构在 A 股基本合理（无严重干扰因子），但大部分因子区分度弱。"
            "F1(ROE)和F9(资产增长)是主要驱动力。校准方向：阈值适度调整即可。"
        ),
    ),

    # ── M-Score ──────────────────────────────────────────────────────
    "M-Score": ModelConstraint(
        model_name="M-Score",
        outlier_factors=[
            FactorConstraint(
                factor_key="overall_score",  # 对整体 M-Score 做过滤
                reason=(
                    "SGI(营收增长指数)暴雷组标准差37.74远超均值4.63，"
                    "雅百特等极端值扭曲阈值搜索（Phase 2A）。"
                    "康得新案(文献#04)也显示造假公司可产生极端异常值。"
                ),
                source="Phase 2A + 文献#04",
                needs_iqr_filter=True,
                iqr_multiplier=1.5,
            ),
        ],
        threshold_range={
            "high": (-4.0, -1.0),  # 原版-2.22
            "low": (-3.0, -0.5),   # 原版-1.78
        },
        threshold_range_reason=(
            "M-Score 8 个因子中 7 个为弱因子（Phase 2A），整体区分力不足。"
            "原版阈值 -2.22/-1.78 在 Phase 1.5A 中导致 96.7% 暴雷 + 93.8% 对照全员报警（中间结果#01）。"
            "需要上移（更严格的造假判断标准）并过滤极端值后重新搜索。"
        ),
        data_quality_warnings=[
            "DSRI(应收账款指数): 受雅百特等极端异常值影响，需 IQR 过滤",
            "SGI(营收增长指数): 标准差远超均值，IQR 过滤后更可靠",
        ],
        calibration_narrative=(
            "M-Score 是最难校准的模型：7/8 因子区分度弱，且存在极端异常值问题。"
            "校准策略：(1)先做 IQR 过滤去除极端值，(2)在过滤后数据上搜索阈值。"
            "即使校准后，M-Score 在 A 股的有效性仍需谨慎评估。"
        ),
    ),

    # ── O-Score ──────────────────────────────────────────────────────
    "O-Score": ModelConstraint(
        model_name="O-Score",
        outlier_factors=[
            FactorConstraint(
                factor_key="overall_score",
                reason=(
                    "CHIN(净利润变化率)暴雷组标准差6.82远超均值-1.31（Phase 2A），"
                    "极端变化率扭曲 O-Score 分布。"
                ),
                source="Phase 2A",
                needs_iqr_filter=True,
                iqr_multiplier=1.5,
            ),
        ],
        threshold_range={
            "high": (-12.0, -2.0),  # 原版-0.5，A股需大幅下移
            "low": (-10.0, 2.0),    # 原版0.5
        },
        threshold_range_reason=(
            "O-Score 是 AUC 最强的模型(Phase 1.5A: 0.82)，但 SIZE 和 CFO 两个因子被 A 股扭曲（Phase 2A）："
            "SIZE(log总资产)A股对照均值25 vs 美国基准20，负系数(-0.407)压缩分布；"
            "CFO(经营现金流/总负债)A股对照均值0.02 vs 美国基准0.15。"
            "两个负系数因子对大盘股产生过大的负向偏移，导致 O-Score 整体偏低。"
            "Phase 1.5A 校准结果显示阈值需从 -0.5/0.5 大幅下移至约 -9/-8。"
        ),
        data_quality_warnings=[
            "SIZE: A股公司规模偏大，log(总资产)均值约25，远超Ohlson原始样本(约20)",
            "CFO: 经营现金流/总负债A股对照均值仅0.02，远低于美国基准0.15",
        ],
        calibration_narrative=(
            "O-Score 是最有潜力的模型——AUC=0.82 为全场最高（Phase 1.5A）。"
            "NITA(净利润/总资产, AUC=0.817)和 INTWO(连续亏损, AUC=0.639)是核心驱动力。"
            "校准方向：阈值大幅下移，补偿 SIZE 和 CFO 因子对大盘股的过度惩罚。"
        ),
    ),

    # ── G-Score ──────────────────────────────────────────────────────
    "G-Score": ModelConstraint(
        model_name="G-Score",
        outlier_factors=[],
        threshold_range={
            "high": (1, 8),    # 原版6
            "low": (0, 5),     # 原版3
        },
        threshold_range_reason=(
            "G-Score 仅 G1(ROA>0, AUC=0.714) 有可靠区分力（Phase 2A）。"
            "G5(研发投入)因 2018 年前 A 股无强制披露而大量零值，属已知干扰因子。"
            "G6(资本支出)两组触发率均为0%，完全无区分力。"
        ),
        data_quality_warnings=[
            "G5(研发持续投入): 2018年前A股未强制披露研发费用，大量0值",
            "G6(资本支出持续): 两组触发率均为0%，capex_prev 数据可能缺失",
        ],
        calibration_narrative=(
            "G-Score 在 A 股表现中等（Phase 1.5A AUC=0.72）。"
            "G1(ROA)是唯一驱动因子。校准方向：适度调整阈值。"
        ),
    ),

    # ── C-Score ──────────────────────────────────────────────────────
    "C-Score": ModelConstraint(
        model_name="C-Score",
        outlier_factors=[],
        threshold_range={
            "high": (1, 6),    # 原版5
            "low": (0, 4),     # 原版3
        },
        threshold_range_reason=(
            "C-Score 无干扰因子（Phase 2A），但 5/6 因子区分度弱。"
            "原版阈值碰巧在 A 股区分度较好（中间结果#01: +27.5%），但 AUC 最低(0.57)。"
            "阈值搜索空间保持宽泛。"
        ),
        data_quality_warnings=[],
        calibration_narrative=(
            "C-Score 模型结构在 A 股基本合理（无干扰因子），但整体区分力有限。"
            "校准方向：阈值适度调整，不预期大幅改善。"
        ),
    ),
}


def get_model_constraints(model_name: str) -> ModelConstraint:
    """获取指定模型的经济学约束"""
    if model_name not in _MODEL_CONSTRAINTS:
        return ModelConstraint(model_name=model_name)
    return _MODEL_CONSTRAINTS[model_name]


def get_all_constraints() -> dict[str, ModelConstraint]:
    """获取所有模型的经济学约束"""
    return _MODEL_CONSTRAINTS.copy()


def needs_iqr_filter(model_name: str) -> bool:
    """判断模型是否需要 IQR 异常值过滤"""
    constraint = get_model_constraints(model_name)
    return len(constraint.outlier_factors) > 0


def apply_iqr_filter(
    scores: list[float],
    multiplier: float = 1.5,
) -> list[float]:
    """
    对分数列表应用 IQR 异常值过滤。

    经济学依据：极端异常值（如雅百特 DSRI=46.72、康得新 SGI 极端值）
    不代表正常的经济行为，而是数据错误或极端个案，不应参与阈值搜索。

    方法：Q1 - multiplier*IQR ≤ score ≤ Q3 + multiplier*IQR

    Args:
        scores: 原始分数列表
        multiplier: IQR 倍数（默认1.5，标准箱线图阈值）

    Returns:
        过滤后的分数列表
    """
    import numpy as np

    arr = np.array(scores, dtype=float)
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    filtered = [s for s in scores if lower <= s <= upper]

    n_removed = len(scores) - len(filtered)
    if n_removed > 0:
        print(
            f"    [IQR过滤] {len(scores)} → {len(filtered)} 条 "
            f"(移除 {n_removed} 个异常值, 范围 [{lower:.2f}, {upper:.2f}])"
        )

    return filtered
