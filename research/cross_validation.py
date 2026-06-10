"""
research/cross_validation.py — 5 折公司级交叉验证

完整内循环包含：
  1. 6 个西方模型阈值校准
  2. AS-Score 因子拟合
  3. FRISK Ensemble LogReg 拟合
  4. 验证集评估 AUC

严格防止信息泄露：所有参数在训练折内拟合，验证折仅评估。
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from core import Registry, Engine
from analyzers.as_score import ASScoreAnalyzer
from analyzers.as_score_calibrated import ASScoreCalibratedAnalyzer
from analyzers.ensemble import FRISKEnsembleAnalyzer
from analyzers.z_score import ZScoreAnalyzer
from analyzers.f_score import FScoreAnalyzer
from analyzers.m_score import MScoreAnalyzer
from analyzers.o_score import OScoreAnalyzer
from analyzers.g_score import GScoreAnalyzer
from analyzers.c_score import CScoreAnalyzer
from data.loader import load_financial_data
from datasets.split import kfold_splits
from calibration.optimal_threshold import (
    find_optimal_threshold,
    _compute_auc,
    MODEL_DIRECTION,
)

# 原始模型类映射
ORIGINAL_MODELS = {
    "Z-Score": ZScoreAnalyzer,
    "F-Score": FScoreAnalyzer,
    "M-Score": MScoreAnalyzer,
    "O-Score": OScoreAnalyzer,
    "G-Score": GScoreAnalyzer,
    "C-Score": CScoreAnalyzer,
}

# 校准版模型类映射
CALIBRATED_MODEL_CLASSES = {
    "Z-Score (Calibrated)": None,  # 动态创建
    "F-Score (Calibrated)": None,
    "M-Score (Calibrated)": None,
    "O-Score (Calibrated)": None,
    "G-Score (Calibrated)": None,
    "C-Score (Calibrated)": None,
}


def _create_calibrated_analyzer(original_cls, model_name: str, thresholds: dict):
    """动态创建一个使用指定阈值的校准版分析器"""
    instance = original_cls(thresholds=thresholds)
    instance.name = f"{model_name} (Calibrated)"
    return instance


def _collect_scores_and_labels(
    samples: list[dict],
    analyzers: list,
) -> tuple[dict, list[int]]:
    """
    对一组样本运行分析器，收集分数和标签。

    Returns:
        ({analyzer_name: [scores]}, [labels])
    """
    scores_dict = defaultdict(list)
    labels = []

    for sample in samples:
        ticker = sample["ticker"]
        for year in sample["data_years"]:
            try:
                data = load_financial_data(ticker, year, cache_only=True)
            except Exception:
                continue

            label = sample["label"]
            labels.append(label)

            for analyzer in analyzers:
                try:
                    result = analyzer.calculate(data)
                    scores_dict[analyzer.name].append(result.score)
                except Exception:
                    scores_dict[analyzer.name].append(float("nan"))

    return dict(scores_dict), labels


def run_5fold_cv(n_folds: int = 5, seed: int = 42) -> dict:
    """
    完整 5 折公司级交叉验证。

    每折内循环：
      1. 收集训练集分数
      2. 对 6 个西方模型做阈值校准
      3. 拟合 AS-Score 参数
      4. 拟合 FRISK Ensemble LogReg 参数
      5. 在验证集上评估 AUC

    Returns:
        {
            "folds": {
                fold_idx: {
                    "train_size": int,
                    "val_size": int,
                    "models": {
                        model_name: {"auc": float, "detection_rate": float, ...},
                        ...
                    }
                },
            },
            "summary": {
                model_name: {"auc_mean": float, "auc_std": float, "aucs": [...]},
            }
        }
    """
    folds = kfold_splits(n_folds=n_folds, seed=seed, stratify=True)

    fold_results = {}
    all_aucs = defaultdict(list)  # model_name -> [auc_per_fold]

    for fold_idx, (train_samples, val_samples) in enumerate(folds):
        print(f"\n{'='*60}")
        print(f"  Fold {fold_idx + 1}/{n_folds}")
        td = sum(1 for s in train_samples if s["label"] == 1)
        tc = sum(1 for s in train_samples if s["label"] == 0)
        vd = sum(1 for s in val_samples if s["label"] == 1)
        vc = sum(1 for s in val_samples if s["label"] == 0)
        print(f"  训练: {len(train_samples)} 家 ({td} 暴雷 + {tc} 对照)")
        print(f"  验证: {len(val_samples)} 家 ({vd} 暴雷 + {vc} 对照)")
        print(f"{'='*60}")

        # ── Step 1: 训练集分数收集 ──
        print(f"  [1/5] 收集训练集分数...")
        original_analyzers = [cls() for cls in ORIGINAL_MODELS.values()]
        train_scores, train_labels = _collect_scores_and_labels(
            train_samples, original_analyzers
        )

        # ── Step 2: 6 个西方模型阈值校准 ──
        print(f"  [2/5] 校准 6 个西方模型阈值...")
        calibrated_analyzers = []
        calibrated_thresholds = {}

        for model_name, model_cls in ORIGINAL_MODELS.items():
            if model_name not in train_scores:
                continue

            scores = train_scores[model_name]
            distress_scores = [s for s, l in zip(scores, train_labels) if l == 1 and np.isfinite(s)]
            control_scores = [s for s, l in zip(scores, train_labels) if l == 0 and np.isfinite(s)]

            if len(distress_scores) < 3 or len(control_scores) < 3:
                # 样本不足，使用默认阈值
                cal = _create_calibrated_analyzer(model_cls, model_name, model_cls.default_thresholds)
                calibrated_analyzers.append(cal)
                calibrated_thresholds[model_name] = model_cls.default_thresholds
                continue

            try:
                result = find_optimal_threshold(
                    distress_scores, control_scores, model_name,
                    method="youden", apply_economic_constraints=True,
                )
                thresholds = {
                    "high": result["threshold_high"],
                    "low": result["threshold_low"],
                }
            except Exception:
                thresholds = model_cls.default_thresholds

            cal = _create_calibrated_analyzer(model_cls, model_name, thresholds)
            calibrated_analyzers.append(cal)
            calibrated_thresholds[model_name] = thresholds
            print(f"    {model_name}: thresholds={thresholds}")

        # ── Step 3: AS-Score 拟合 ──
        print(f"  [3/5] 拟合 AS-Score...")
        as_train_data = []
        as_train_labels = []
        for sample in train_samples:
            for year in sample["data_years"]:
                try:
                    data = load_financial_data(sample["ticker"], year, cache_only=True)
                    as_train_data.append(data)
                    as_train_labels.append(sample["label"])
                except Exception:
                    continue

        try:
            as_params = ASScoreAnalyzer.fit(as_train_data, as_train_labels)
            as_calibrated = ASScoreAnalyzer.from_params(as_params)
            as_calibrated.name = "AS-Score (Calibrated)"
            print(f"    AS-Score AUC: {as_params['train_auc']:.3f}, "
                  f"weights={as_params['int_weights']}, "
                  f"thresholds={as_params['thresholds']}")
        except Exception as e:
            print(f"    AS-Score 拟合失败: {e}，使用默认参数")
            as_params = None
            as_calibrated = ASScoreAnalyzer()
            as_calibrated.name = "AS-Score (Calibrated)"

        # ── Step 4: 收集训练集上的校准版分数（用于 Ensemble 拟合） ──
        print(f"  [4/5] 拟合 FRISK Ensemble...")
        all_train_analyzers = calibrated_analyzers + [as_calibrated]
        train_cal_scores, _ = _collect_scores_and_labels(
            train_samples, all_train_analyzers
        )

        # 同时收集原始模型分数（Ensemble 需要校准版的分数）
        try:
            ensemble_params = FRISKEnsembleAnalyzer.fit(
                train_cal_scores, train_labels
            )
            print(f"    Ensemble AUC: {ensemble_params['train_auc']:.3f}, "
                  f"coefs={[round(c, 3) for c in ensemble_params['lr_coefficients']]}")
        except Exception as e:
            print(f"    Ensemble 拟合失败: {e}，使用默认参数")
            ensemble_params = None

        # ── Step 5: 验证集评估 ──
        print(f"  [5/5] 验证集评估...")
        val_analyzers = list(all_train_analyzers)

        # 创建 Ensemble 实例
        if ensemble_params is not None:
            ensemble = FRISKEnsembleAnalyzer.from_params(
                ensemble_params, sub_models=val_analyzers
            )
        else:
            ensemble = FRISKEnsembleAnalyzer()
        val_analyzers_with_ensemble = val_analyzers + [ensemble]

        val_scores, val_labels = _collect_scores_and_labels(
            val_samples, val_analyzers_with_ensemble
        )

        # 计算验证集 AUC
        fold_model_results = {}
        for model_name, scores in val_scores.items():
            valid = [(s, l) for s, l in zip(scores, val_labels) if np.isfinite(s)]
            if len(valid) < 5:
                continue
            s_arr = np.array([v[0] for v in valid])
            y_arr = np.array([v[1] for v in valid])

            # 方向处理
            if model_name in ("M-Score", "M-Score (Calibrated)",
                              "O-Score", "O-Score (Calibrated)",
                              "AS-Score", "AS-Score (Calibrated)",
                              "FRISK Ensemble"):
                risk = s_arr
            else:
                risk = -s_arr

            auc = float(_compute_auc(risk, y_arr))
            all_aucs[model_name].append(auc)

            # 检出率
            if model_name == "FRISK Ensemble":
                n_high = int(np.sum(s_arr >= 0.70))
            elif model_name in ("M-Score", "M-Score (Calibrated)",
                                "O-Score", "O-Score (Calibrated)",
                                "AS-Score", "AS-Score (Calibrated)"):
                # 分数越高越危险
                thresh = calibrated_thresholds.get(
                    model_name.replace(" (Calibrated)", ""), {}
                ).get("low", 0)
                n_high = int(np.sum(s_arr > thresh))
            else:
                thresh = calibrated_thresholds.get(
                    model_name.replace(" (Calibrated)", ""), {}
                ).get("low", 0)
                n_high = int(np.sum(s_arr < thresh))

            det = n_high / max(len(s_arr), 1)

            fold_model_results[model_name] = {
                "auc": round(auc, 4),
                "detection_rate": round(det, 4),
                "n_obs": len(valid),
            }
            print(f"    {model_name}: AUC={auc:.3f}, 检出率={det:.1%}")

        fold_results[fold_idx] = {
            "train_size": len(train_samples),
            "val_size": len(val_samples),
            "calibrated_thresholds": {
                k: v for k, v in calibrated_thresholds.items()
            },
            "as_params": as_params,
            "ensemble_params": ensemble_params,
            "models": fold_model_results,
        }

    # ── 汇总 ──
    summary = {}
    for model_name, aucs in all_aucs.items():
        if len(aucs) == n_folds:
            summary[model_name] = {
                "auc_mean": round(float(np.mean(aucs)), 4),
                "auc_std": round(float(np.std(aucs)), 4),
                "aucs": [round(a, 4) for a in aucs],
            }

    return {"folds": fold_results, "summary": summary}


def generate_cv_report(results: dict) -> str:
    """生成 5 折交叉验证报告"""
    lines = []
    lines.append("# 5 折公司级交叉验证报告")
    lines.append("")
    lines.append("> 每折内循环包含：6 模型阈值校准 → AS-Score 拟合 → Ensemble 拟合 → 验证集评估")
    lines.append("> 严格公司级划分，同一公司所有年份始终在同一折中")
    lines.append("")

    # 关键模型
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

    # 汇总表
    lines.append("## 1. AUC 汇总（5 折均值 ± 标准差）")
    lines.append("")
    lines.append("| 模型 | AUC (mean±std) | 各折 AUC |")
    lines.append("|---|:---:|:---:|")

    for model_key, display_name in key_models:
        if model_key not in results["summary"]:
            continue
        s = results["summary"][model_key]
        auc_str = f"{s['auc_mean']:.3f} ± {s['auc_std']:.3f}"
        folds_str = " / ".join(f"{a:.3f}" for a in s["aucs"])
        lines.append(f"| {display_name} | {auc_str} | {folds_str} |")

    # 检出率表
    lines.append("")
    lines.append("## 2. 各折检出率")
    lines.append("")

    header = "| 模型 |"
    sep = "|---|"
    for i in range(len(results["folds"])):
        header += f" Fold {i+1} |"
        sep += ":---:|"
    lines.append(header)
    lines.append(sep)

    for model_key, display_name in key_models:
        row = f"| {display_name} |"
        for fold_idx in range(len(results["folds"])):
            fold = results["folds"].get(fold_idx, {})
            model_result = fold.get("models", {}).get(model_key, {})
            det = model_result.get("detection_rate", 0)
            row += f" {det:.1%} |"
        lines.append(row)

    lines.append("")
    lines.append("*报告由 cross_validation.py 自动生成*")
    return "\n".join(lines)
