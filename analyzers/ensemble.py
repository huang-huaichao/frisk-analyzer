"""
analyzers/ensemble.py — FRISK Ensemble 综合风险评估分析器

混合集成架构：
  - 评分层：Top3 (AS + O + M) LogReg → FRISK 概率（AUC = 0.862）
  - 诊断层：全部 7 个维度的独立评分和风险分级

评分模型：AS-Score (35.9%) + O-Score (39.7%) + M-Score (24.4%)
诊断维度：Z / F / M / O / G / C / AS 各自的风险分级

性能：
  训练集 AUC = 0.866，测试集 AUC = 0.862（差异仅 0.003）
  阈值 0.50 时：灵敏度 79.6%，精确度 74.1%
  阈值 0.68 时：灵敏度 63.0%，精确度 87.2%，特异度 90.7%
"""
from __future__ import annotations

import math

from analyzers.base import Analyzer, AnalysisResult

# 子模型导入
from analyzers.z_score_calibrated import ZScoreCalibratedAnalyzer
from analyzers.f_score_calibrated import FScoreCalibratedAnalyzer
from analyzers.m_score_calibrated import MScoreCalibratedAnalyzer
from analyzers.o_score_calibrated import OScoreCalibratedAnalyzer
from analyzers.g_score_calibrated import GScoreCalibratedAnalyzer
from analyzers.c_score_calibrated import CScoreCalibratedAnalyzer
from analyzers.as_score_calibrated import ASScoreCalibratedAnalyzer


class FRISKEnsembleAnalyzer(Analyzer):
    name = "FRISK Ensemble"
    description = "Top3 评分 + 7 维度诊断混合集成，FRISK 综合风险概率"

    # 风险概率阈值
    default_thresholds = {"high": 0.70, "low": 0.30}

    # ── 全部 7 个子模型（诊断层） ──
    ALL_KEYS = ["Z", "F", "M", "O", "G", "C", "AS"]

    MODEL_LABELS = {
        "Z": "综合财务健康",
        "F": "盈利可持续性",
        "M": "盈余操纵嫌疑",
        "O": "破产概率",
        "G": "公司治理质量",
        "C": "会计稳健性",
        "AS": "A股专属风险",
    }

    # ── Top3 评分模型参数（AS=6, O=3, M=2） ──
    TOP3_KEYS = ["AS", "O", "M"]
    TOP3_IDX = [6, 3, 2]  # 在 ALL_KEYS 中的位置

    # StandardScaler 参数（训练集拟合）
    TOP3_SCALER_MEAN = [3.8402, -8.7798, 0.8202]
    TOP3_SCALER_SCALE = [35.2986, 11.1592, 24.1625]

    # LogReg 系数
    TOP3_LR_COEFS = [1.7583, 1.9422, 1.1939]
    TOP3_LR_INTERCEPT = 0.1002

    def __init__(self, thresholds: dict | None = None):
        super().__init__(thresholds=thresholds)
        self._sub_models = [
            ZScoreCalibratedAnalyzer(),   # 0: Z
            FScoreCalibratedAnalyzer(),   # 1: F
            MScoreCalibratedAnalyzer(),   # 2: M
            OScoreCalibratedAnalyzer(),   # 3: O
            GScoreCalibratedAnalyzer(),   # 4: G
            CScoreCalibratedAnalyzer(),   # 5: C
            ASScoreCalibratedAnalyzer(),  # 6: AS
        ]

    def calculate(self, data: dict) -> AnalysisResult:
        # ── Step 1: 运行全部 7 个子模型 ──
        sub_results = []
        sub_scores = []
        for model in self._sub_models:
            result = model.calculate(data)
            sub_results.append(result)
            sub_scores.append(result.score)

        # ── Step 2: Top3 标准化 ──
        top3_raw = [sub_scores[i] for i in self.TOP3_IDX]
        top3_std = []
        for i, score in enumerate(top3_raw):
            z = (score - self.TOP3_SCALER_MEAN[i]) / self.TOP3_SCALER_SCALE[i]
            top3_std.append(z)

        # ── Step 3: LogReg → FRISK 概率 ──
        logit = self.TOP3_LR_INTERCEPT
        for i, coef in enumerate(self.TOP3_LR_COEFS):
            logit += coef * top3_std[i]

        prob = 1.0 / (1.0 + math.exp(-max(min(logit, 500), -500)))
        prob = max(0.0, min(1.0, prob))

        # ── Step 4: 风险分级 ──
        high_thresh = self._thresholds.get("high", 0.70)
        low_thresh = self._thresholds.get("low", 0.30)

        if prob >= high_thresh:
            risk_level = "High Risk"
        elif prob >= low_thresh:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"

        # ── Step 5: 构建详情 ──
        details = {
            "frisk_probability": round(prob, 4),
            "logit": round(logit, 4),
        }

        # 各子模型诊断信息
        for i, key in enumerate(self.ALL_KEYS):
            details[f"{key}_score"] = round(sub_scores[i], 4)
            details[f"{key}_risk"] = sub_results[i].risk_level

        # Top3 评分贡献
        for i, key in enumerate(self.TOP3_KEYS):
            contrib = self.TOP3_LR_COEFS[i] * top3_std[i]
            details[f"{key}_contribution"] = round(contrib, 4)

        # 高风险维度计数（诊断层）
        high_risk_count = sum(
            1 for r in sub_results if r.risk_level == "High Risk"
        )
        details["high_risk_dimensions"] = high_risk_count

        # 首要风险驱动（Top3 中贡献最大的）
        top3_contributions = [
            (self.TOP3_LR_COEFS[i] * top3_std[i], key)
            for i, key in enumerate(self.TOP3_KEYS)
        ]
        top3_contributions.sort(key=lambda x: -x[0])
        details["top_risk_driver"] = top3_contributions[0][1]
        details["top_risk_driver_contribution"] = round(top3_contributions[0][0], 4)

        return AnalysisResult(
            analyzer_name=self.name,
            score=round(prob, 4),
            risk_level=risk_level,
            details=details,
            explanation="",
        )

    def explain(self, result: AnalysisResult) -> str:
        d = result.details
        lines = [
            f"FRISK 风险概率: {result.score:.1%}  →  {result.risk_level}",
            f"  阈值：< {self._thresholds.get('low', 0.30):.0%} 低风险"
            f" | {self._thresholds.get('low', 0.30):.0%}~{self._thresholds.get('high', 0.70):.0%} 中等"
            f" | > {self._thresholds.get('high', 0.70):.0%} 高风险",
            "",
            "【Top3 评分模型贡献】(AS+O+M → FRISK 概率)",
        ]

        for key in self.TOP3_KEYS:
            score = d.get(f"{key}_score", 0)
            contrib = d.get(f"{key}_contribution", 0)
            label = self.MODEL_LABELS[key]
            lines.append(
                f"  {key}: {label}  score={score:>8.2f}  贡献={contrib:>7.2f}"
            )

        lines.append("")
        lines.append("【7 维度诊断】")

        for key in self.ALL_KEYS:
            score = d.get(f"{key}_score", 0)
            risk = d.get(f"{key}_risk", "?")
            label = self.MODEL_LABELS[key]
            flag = " ⚠" if risk == "High Risk" else ""
            star = " ★" if key in self.TOP3_KEYS else ""
            lines.append(
                f"  {key}: {label}  score={score:>8.2f}  {risk}{flag}{star}"
            )

        top = d.get("top_risk_driver", "?")
        top_c = d.get("top_risk_driver_contribution", 0)
        n_high = d.get("high_risk_dimensions", 0)
        lines.append("")
        lines.append(f"  首要风险驱动: {top} (贡献 {top_c:.2f})")
        lines.append(f"  高风险维度数: {n_high}/7")

        return "\n".join(lines)

    def get_signals(self, result: AnalysisResult) -> list[str]:
        d = result.details
        signals = []

        high_dims = []
        for key in self.MODEL_LABELS:
            if d.get(f"{key}_risk") == "High Risk":
                high_dims.append(f"{key}({self.MODEL_LABELS[key]})")

        if high_dims:
            signals.append(f"多维度报警: {', '.join(high_dims)}")

        if result.score > 0.8:
            signals.append(f"FRISK 概率极高 ({result.score:.0%})，综合风险极大")

        if d.get("high_risk_dimensions", 0) >= 4:
            signals.append(f"7个维度中 {d['high_risk_dimensions']} 个同时报警，高度一致")

        return signals

    def score_to_probability(self, score: float) -> float:
        """FRISK Score 本身就是概率"""
        return score

    def data_requirements(self) -> list[str]:
        reqs = set()
        for model in self._sub_models:
            reqs.update(model.data_requirements())
        return sorted(reqs)

    # ── 训练流程（用于交叉验证） ──────────────────────────────────

    @classmethod
    def fit(cls, sub_model_scores: dict, labels: list[int],
            top3_keys: list[str] | None = None,
            top3_idx: list[int] | None = None) -> dict:
        """
        从子模型分数拟合 FRISK Ensemble LogReg 参数。

        Args:
            sub_model_scores: {model_name: [score_per_observation]}
                每个 model_name 对应 ALL_KEYS 中的模型
            labels: 对应标签（1=暴雷, 0=对照）
            top3_keys: Top3 模型名（默认 AS, O, M）
            top3_idx: Top3 在 ALL_KEYS 中的索引

        Returns:
            拟合参数字典
        """
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        if top3_keys is None:
            top3_keys = ["AS", "O", "M"]
        if top3_idx is None:
            top3_idx = [6, 3, 2]

        # 构建 Top3 分数矩阵
        all_keys = cls.ALL_KEYS  # ["Z", "F", "M", "O", "G", "C", "AS"]
        n_obs = len(labels)

        # 从 sub_model_scores 提取，key 需要映射
        # sub_model_scores 的 key 是 "AS-Score (Calibrated)" 等
        top3_matrix = []
        valid_idx = []

        for obs_i in range(n_obs):
            row = []
            valid = True
            for key in top3_keys:
                # 尝试多种 key 格式
                candidates = [
                    f"{key}-Score (Calibrated)",
                    f"{key}-Score",
                    key,
                ]
                found = False
                for cand in candidates:
                    if cand in sub_model_scores and obs_i < len(sub_model_scores[cand]):
                        val = sub_model_scores[cand][obs_i]
                        if np.isfinite(val):
                            row.append(val)
                            found = True
                            break
                if not found:
                    valid = False
                    break
            if valid:
                top3_matrix.append(row)
                valid_idx.append(obs_i)

        X = np.array(top3_matrix)
        y = np.array([labels[i] for i in valid_idx])

        if len(X) < 10 or len(np.unique(y)) < 2:
            # 样本不足，返回默认参数
            return {
                "scaler_mean": cls.TOP3_SCALER_MEAN,
                "scaler_scale": cls.TOP3_SCALER_SCALE,
                "lr_coefficients": cls.TOP3_LR_COEFS,
                "lr_intercept": cls.TOP3_LR_INTERCEPT,
                "train_auc": 0.0,
                "top3_keys": top3_keys,
                "top3_idx": top3_idx,
            }

        # StandardScaler
        scaler = StandardScaler()
        X_std = scaler.fit_transform(X)

        # LogReg
        lr = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)
        lr.fit(X_std, y)

        # 计算训练集 AUC
        logit = lr.intercept_[0] + np.dot(X_std, lr.coef_[0])
        prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -500, 500)))
        from calibration.optimal_threshold import _compute_auc
        auc = float(_compute_auc(prob, y))

        return {
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "lr_coefficients": lr.coef_[0].tolist(),
            "lr_intercept": float(lr.intercept_[0]),
            "train_auc": round(auc, 4),
            "top3_keys": top3_keys,
            "top3_idx": top3_idx,
        }

    @classmethod
    def from_params(cls, params: dict, sub_models: list | None = None) -> "FRISKEnsembleAnalyzer":
        """用拟合参数创建 Ensemble 实例"""
        instance = cls.__new__(cls)
        instance.name = cls.name
        instance.description = cls.description
        instance.default_thresholds = {"high": 0.70, "low": 0.30}
        instance._thresholds = dict(instance.default_thresholds)
        instance.ALL_KEYS = cls.ALL_KEYS
        instance.MODEL_LABELS = cls.MODEL_LABELS
        instance.TOP3_KEYS = params.get("top3_keys", cls.TOP3_KEYS)
        instance.TOP3_IDX = params.get("top3_idx", cls.TOP3_IDX)
        instance.TOP3_SCALER_MEAN = params["scaler_mean"]
        instance.TOP3_SCALER_SCALE = params["scaler_scale"]
        instance.TOP3_LR_COEFS = params["lr_coefficients"]
        instance.TOP3_LR_INTERCEPT = params["lr_intercept"]
        instance._sub_models = sub_models or [
            ZScoreCalibratedAnalyzer(),
            FScoreCalibratedAnalyzer(),
            MScoreCalibratedAnalyzer(),
            OScoreCalibratedAnalyzer(),
            GScoreCalibratedAnalyzer(),
            CScoreCalibratedAnalyzer(),
            ASScoreCalibratedAnalyzer(),
        ]
        return instance
