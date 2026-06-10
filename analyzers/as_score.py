"""
analyzers/as_score.py — AS-Score（A-Share Score）分析器

原创模型，专为中国 A 股市场设计的财务风险评分模型。

方法论：
  - 5 因子 Logistic Regression，经 IQR 清洗后在 84 家训练集上拟合
  - 整数权重由标准化系数缩放得出，保持可解释性
  - 分数越高 = 风险越高（同 O-Score / M-Score 方向）

因子构成：
  RETA      (留存收益/总资产)    — 历史盈利积累，A股最强单因子 (AUC=0.789)
  NITA      (净利润/总资产)      — 当期盈利能力 (AUC=0.779)
  AR_to_Rev (应收账款/营收)      — A股特有：回款能力/盈余操纵信号 (AUC=0.728)
  Asset_Gr  (总资产增长率)       — 扩张节奏 (AUC=0.701)
  NI_Par_R  (归母净利/净利)      — A股特有：关联方/少数股东信号 (AUC=0.643)

训练集 AUC = 0.871，测试集 AUC = 0.844（差异仅 0.027）
"""
from __future__ import annotations

import json
from pathlib import Path

from analyzers.base import Analyzer, AnalysisResult


class ASScoreAnalyzer(Analyzer):
    name = "AS-Score"
    description = "A股专属财务风险评分模型，5因子Logistic Regression，专为中国市场设计"

    # 默认阈值：基于训练集 Youden 最优切点
    # AS-Score 方向：分数越高越危险
    # "high": 低于此值 → Low Risk（安全区）
    # "low":  高于此值 → High Risk（危险区）
    default_thresholds = {"high": -5.0, "low": 0.32}

    # ── 训练集拟合参数（来自 calibration/as_score_params.json） ──
    FACTOR_NAMES = ["RETA", "NITA", "AR_to_Rev", "Asset_Gr", "NI_Par_R"]

    # StandardScaler 参数（训练集 IQR 清洗后）
    SCALER_MEAN  = [0.17285243437487247, 0.013069921603633053,
                    0.92959508976581, 0.14522132223104367, 0.4737449772927506]
    SCALER_SCALE = [0.20779081872728294, 0.022936600310178662,
                    0.9931336907791374, 0.22096239337747575, 0.8284753774905079]

    # 整数权重（由标准化系数 × 10 四舍五入）
    INT_WEIGHTS   = [-9, -2, 10, -4, -10]
    INT_INTERCEPT = 3

    # 因子经济含义
    FACTOR_MEANINGS = {
        "RETA":      {"label": "留存收益/总资产", "dir": "↓",
                      "desc": "历史盈利积累——公司自成立以来盈利储备"},
        "NITA":      {"label": "净利润/总资产",   "dir": "↓",
                      "desc": "当期盈利能力——资产创造利润的效率"},
        "AR_to_Rev": {"label": "应收账款/营收",   "dir": "↑",
                      "desc": "回款能力——值高暗示收入虚增或坏账风险"},
        "Asset_Gr":  {"label": "总资产增长率",     "dir": "↓",
                      "desc": "扩张节奏——激进扩张常伴随风险管理失控"},
        "NI_Par_R":  {"label": "归母净利/净利",   "dir": "↓",
                      "desc": "利润归属——值低暗示少数股东/关联方占款"},
    }

    def calculate(self, data: dict) -> AnalysisResult:
        d = data

        def safe_div(a, b, fallback=0.0):
            return a / b if (b and b != 0) else fallback

        ta = max(d.get("total_assets", 1), 1)
        ta_prev = d.get("total_assets_prev", 1)
        revenue = max(d.get("revenue", 1), 1)

        # ── 因子计算 ──
        # RETA: 留存收益 / 总资产
        RETA = safe_div(d.get("retained_earnings", 0), ta)

        # NITA: 净利润 / 总资产
        NITA = safe_div(d.get("net_income", 0), ta)

        # AR_to_Rev: 应收账款 / 营业收入（A股特有：关联方占款/盈余操纵信号）
        AR_to_Rev = safe_div(d.get("accounts_receivable", 0), revenue)

        # Asset_Gr: 总资产增长率
        Asset_Gr = safe_div(d.get("total_assets", 0) - ta_prev, max(ta_prev, 1))

        # NI_Par_R: 归母净利润 / 净利润（A股特有：少数股东/关联方信号）
        ni = d.get("net_income", 0)
        NI_Par_R = safe_div(d.get("net_income_parent", 0), max(abs(ni), 1))

        raw_factors = [RETA, NITA, AR_to_Rev, Asset_Gr, NI_Par_R]

        # ── 标准化 ──
        standardized = []
        for i, val in enumerate(raw_factors):
            z = (val - self.SCALER_MEAN[i]) / self.SCALER_SCALE[i]
            standardized.append(z)

        # ── 计算 AS-Score ──
        as_score = self.INT_INTERCEPT
        for i, w in enumerate(self.INT_WEIGHTS):
            as_score += w * standardized[i]

        details = {
            "RETA":      round(RETA, 4),
            "NITA":      round(NITA, 4),
            "AR_to_Rev": round(AR_to_Rev, 4),
            "Asset_Gr":  round(Asset_Gr, 4),
            "NI_Par_R":  round(NI_Par_R, 4),
        }

        # 标准化后的值也记录（用于调试）
        for i, fn in enumerate(self.FACTOR_NAMES):
            details[f"{fn}_std"] = round(standardized[i], 4)

        details["as_score"] = round(as_score, 4)

        # ── 风险分级（AS-Score 越高越危险） ──
        high_thresh = self._thresholds.get("low", 0.32)    # > low → High Risk
        low_thresh = self._thresholds.get("high", -5.0)     # < high → Low Risk

        if as_score > high_thresh:
            risk_level = "High Risk"
        elif as_score < low_thresh:
            risk_level = "Low Risk"
        else:
            risk_level = "Medium Risk"

        return AnalysisResult(
            analyzer_name=self.name,
            score=round(as_score, 4),
            risk_level=risk_level,
            details=details,
            explanation="",
        )

    def explain(self, result: AnalysisResult) -> str:
        s = result.score
        d = result.details
        lines = [f"AS-Score: {s:.2f}  →  {result.risk_level}"]
        lines.append(f"  阈值：< {self._thresholds.get('high', -5.0):.1f} 低风险"
                     f" | {self._thresholds.get('high', -5.0):.1f}~{self._thresholds.get('low', 0.32):.2f} 中等"
                     f" | > {self._thresholds.get('low', 0.32):.2f} 高风险")
        lines.append("")

        # 列出各因子贡献
        for fn in self.FACTOR_NAMES:
            info = self.FACTOR_MEANINGS[fn]
            raw = d.get(fn, 0)
            std = d.get(f"{fn}_std", 0)
            weight = self.INT_WEIGHTS[self.FACTOR_NAMES.index(fn)]
            contribution = weight * std
            dir_sign = info["dir"]

            flag = ""
            if dir_sign == "↓" and raw < 0:
                flag = " ⚠"
            elif dir_sign == "↑" and raw > 1.0:
                flag = " ⚠"
            elif fn == "NI_Par_R" and raw < 0.5:
                flag = " ⚠"

            lines.append(f"  {fn:12s} = {raw:>8.4f} (z={std:>6.2f}) "
                         f"权重={weight:>3d} → 贡献 {contribution:>7.2f}{flag}")

        lines.append(f"  {'截距':12s} = {self.INT_INTERCEPT}")
        lines.append(f"  {'AS-Score':12s} = {s:.2f}")

        return "\n".join(lines)

    def get_signals(self, result: AnalysisResult) -> list[str]:
        d = result.details
        signals = []

        if d.get("RETA", 0) < 0:
            signals.append(f"留存收益为负（{d['RETA']:.2%}）：历史累计亏损，持续经营能力堪忧")

        if d.get("NITA", 0) < -0.05:
            signals.append(f"净利润率极低（{d['NITA']:.2%}）：主业严重亏损")

        if d.get("AR_to_Rev", 0) > 1.0:
            signals.append(f"应收账款/营收比异常高（{d['AR_to_Rev']:.2f}）：可能存在收入虚增或回款困难")

        if d.get("NI_Par_R", 0) < 0.3:
            signals.append(f"归母净利占比低（{d['NI_Par_R']:.2%}）：少数股东权益占比大，关联方利益输送风险")

        if result.score > 10:
            signals.append("AS-Score 极高（>10），多个风险因子同时报警，综合风险极大")

        return signals

    def score_to_probability(self, score: float) -> float:
        """AS-Score → 风险概率映射

        基于训练集分布：暴雷组均值≈17.6，对照组均值≈-11.6
        线性插值到 [0, 1]
        """
        return max(0.0, min(1.0, (score + 11.6) / 29.2))

    def data_requirements(self) -> list[str]:
        return [
            "total_assets", "total_assets_prev",
            "retained_earnings",
            "net_income", "net_income_parent",
            "accounts_receivable",
            "revenue",
        ]

    # ── 训练流程（用于交叉验证） ──────────────────────────────────

    @classmethod
    def compute_factors(cls, data: dict) -> list[float]:
        """从原始财务数据计算 5 个因子原始值"""
        d = data

        def safe_div(a, b, fallback=0.0):
            return a / b if (b and b != 0) else fallback

        ta = max(d.get("total_assets", 1), 1)
        ta_prev = d.get("total_assets_prev", 1)
        revenue = max(d.get("revenue", 1), 1)

        RETA = safe_div(d.get("retained_earnings", 0), ta)
        NITA = safe_div(d.get("net_income", 0), ta)
        AR_to_Rev = safe_div(d.get("accounts_receivable", 0), revenue)
        Asset_Gr = safe_div(d.get("total_assets", 0) - ta_prev, max(ta_prev, 1))
        ni = d.get("net_income", 0)
        NI_Par_R = safe_div(d.get("net_income_parent", 0), max(abs(ni), 1))

        return [RETA, NITA, AR_to_Rev, Asset_Gr, NI_Par_R]

    @classmethod
    def fit(cls, data_list: list[dict], labels: list[int]) -> dict:
        """
        从训练数据拟合 AS-Score 参数。

        Args:
            data_list: 财务数据字典列表（每个元素是 load_financial_data 的返回值）
            labels: 对应标签（1=暴雷, 0=对照）

        Returns:
            拟合参数字典，可用于 from_params() 创建实例
        """
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        # 1. 计算因子原始值
        factor_matrix = []
        valid_labels = []
        for data, label in zip(data_list, labels):
            try:
                factors = cls.compute_factors(data)
                if all(np.isfinite(f) for f in factors):
                    factor_matrix.append(factors)
                    valid_labels.append(label)
            except Exception:
                continue

        X = np.array(factor_matrix)
        y = np.array(valid_labels)

        # 2. IQR 清洗（3×IQR，异常值替换为中位数）
        for col in range(X.shape[1]):
            col_vals = X[:, col]
            q1 = np.percentile(col_vals, 25)
            q3 = np.percentile(col_vals, 75)
            iqr = q3 - q1
            lower = q1 - 3 * iqr
            upper = q3 + 3 * iqr
            median = np.median(col_vals)
            mask = (col_vals < lower) | (col_vals > upper)
            X[mask, col] = median

        # 3. 标准化
        scaler = StandardScaler()
        X_std = scaler.fit_transform(X)

        # 4. LogReg 拟合
        lr = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)
        lr.fit(X_std, y)

        # 5. 整数权重转换
        raw_coefs = lr.coef_[0]
        int_weights = [int(round(c * 10)) for c in raw_coefs]
        int_intercept = int(round(lr.intercept_[0] * 10))

        # 6. 计算训练集 AUC
        from calibration.optimal_threshold import _compute_auc
        scores = int_intercept + np.dot(X_std, np.array(int_weights))
        auc = float(_compute_auc(scores, y))

        # 7. Youden 最优阈值
        sorted_scores = np.sort(scores)
        best_j = -1
        best_thresh_high = float(np.min(scores))
        best_thresh_low = float(np.max(scores))
        for t in np.percentile(scores, np.linspace(5, 95, 20)):
            pred = (scores > t).astype(int)
            tp = np.sum((pred == 1) & (y == 1))
            fn = np.sum((pred == 0) & (y == 1))
            tn = np.sum((pred == 0) & (y == 0))
            fp = np.sum((pred == 1) & (y == 0))
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
            j = sens + spec - 1
            if j > best_j:
                best_j = j
                # Low Risk 上界（安全阈值）= 当前阈值 - IQR margin
                # High Risk 下界（危险阈值）= 当前阈值
                q75_s, q25_s = np.percentile(scores, [75, 25])
                iqr_s = q75_s - q25_s
                margin = iqr_s * 0.15
                best_thresh_high = float(t - margin)  # < this = Low Risk
                best_thresh_low = float(t)             # > this = High Risk

        return {
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "int_weights": int_weights,
            "int_intercept": int_intercept,
            "thresholds": {"high": round(best_thresh_high, 4), "low": round(best_thresh_low, 4)},
            "train_auc": round(auc, 4),
            "lr_coefs": raw_coefs.tolist(),
            "lr_intercept": float(lr.intercept_[0]),
        }

    @classmethod
    def from_params(cls, params: dict) -> "ASScoreAnalyzer":
        """用拟合参数创建分析器实例（不使用硬编码默认值）"""
        instance = cls.__new__(cls)
        instance.name = cls.name
        instance.description = cls.description
        instance.default_thresholds = params.get("thresholds", cls.default_thresholds)
        instance._thresholds = dict(instance.default_thresholds)
        # 覆盖为拟合参数
        instance.SCALER_MEAN = params["scaler_mean"]
        instance.SCALER_SCALE = params["scaler_scale"]
        instance.INT_WEIGHTS = params["int_weights"]
        instance.INT_INTERCEPT = params["int_intercept"]
        return instance
