"""
scripts/generate_figures.py — 发表级学术图表（6 张 PDF）

Usage:  python scripts/generate_figures.py
Output: latex_output/figures/fig_01.pdf ~ fig_06.pdf
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from pathlib import Path

# ═══════════════════════ Config ═══════════════════════
PROJECT  = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT / "intermediate_results" / "full_validation_120.csv"
OUT_DIR  = PROJECT / "latex_output" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════ Style ═══════════════════════
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family":         "sans-serif",
    "font.sans-serif":     ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size":           10,
    "axes.titlesize":      11,
    "axes.labelsize":      10,
    "xtick.labelsize":     9,
    "ytick.labelsize":     9,
    "legend.fontsize":     9,
    "figure.dpi":          150,
    "savefig.dpi":         300,
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.08,
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    "axes.linewidth":       0.6,
    "grid.alpha":           0.12,
    "grid.linewidth":       0.35,
})

# ═══════════════════════ Colors ═══════════════════════
C_DARK   = "#1a1a2e"
C_RED    = "#c0392b"
C_BLUE   = "#2471a3"
C_GREEN  = "#1e8449"
C_ORANGE = "#d35400"
C_PURPLE = "#7d3c98"
C_BROWN  = "#935116"
C_GREY   = "#7f8c8d"

MODEL_COLORS = {
    "FRISK Ensemble": C_DARK,
    "AS-Score":       C_RED,
    "O-Score":        C_BLUE,
    "Z-Score":        C_GREEN,
    "F-Score":        C_ORANGE,
    "G-Score":        C_PURPLE,
    "M-Score":        C_BROWN,
    "C-Score":        C_GREY,
    "FRISK":          C_DARK,
}
DISTRESS_C = "#d63031"
CONTROL_C  = "#0984e3"
PHASE_4 = ["#b0bec5", "#5c9ce6", "#f0a04b", "#e15554"]


def save(fig, name):
    fig.savefig(OUT_DIR / name, format="pdf")
    print(f"  [OK] {name}")
    plt.close(fig)


# ═══════════════════════ Data ═══════════════════════
df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
df["分组"] = df["分组"].str.strip()
df["划分"] = df["划分"].str.strip()
df_test = df[df["划分"] == "test"].copy()

MODEL_SCORES = {
    "AS-Score": "AS-Score_分数", "O-Score": "O-Score_分数",
    "Z-Score": "Z-Score_分数",   "F-Score": "F-Score_分数",
    "G-Score": "G-Score_分数",   "M-Score": "M-Score_分数",
    "C-Score": "C-Score_分数",
}
NEGATE = {"Z-Score", "F-Score", "G-Score", "C-Score"}


# ============================================================================
# 图 1 — ROC 曲线
# ============================================================================
def fig_01_roc():
    y_true = (df_test["分组"] == "暴雷").astype(int).values
    frisk_prob = df_test["FRISK_概率%"].values / 100.0

    fig, ax = plt.subplots(figsize=(5.2, 5.0), constrained_layout=True)

    ax.plot([0, 1], [0, 1], color="#bbb", lw=0.6, ls="--", alpha=0.4)
    fpr, tpr, _ = roc_curve(y_true, frisk_prob)
    a = auc(fpr, tpr)
    ax.plot(fpr, tpr, lw=2.2, color=C_DARK,
            label=f"FRISK Ensemble (AUC={a:.3f})")

    for name, col in MODEL_SCORES.items():
        s = df_test[col].values.copy()
        if name in NEGATE:
            s = -s
        mask = ~np.isnan(s)
        if mask.sum() < 10:
            continue
        fpr, tpr, _ = roc_curve(y_true[mask], s[mask])
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=0.8, color=MODEL_COLORS[name],
                alpha=0.78, label=f"{name} (AUC={a:.3f})")

    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Test Set (36 Companies, 108 Observations)",
                 fontweight="bold", pad=12)
    ax.legend(loc="lower right", framealpha=0.9, edgecolor="#ddd",
              fontsize=7.8, labelspacing=0.15, handlelength=1.5,
              handletextpad=0.5, ncol=1)
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    save(fig, "fig_01.pdf")


# ============================================================================
# 图 2 — FRISK 概率分布
# ============================================================================
def fig_02_distribution():
    d_d = df["FRISK_概率%"][df["分组"] == "暴雷"].values / 100.0
    d_c = df["FRISK_概率%"][df["分组"] == "对照"].values / 100.0
    mu_d, mu_c = np.mean(d_d), np.mean(d_c)
    bins = np.linspace(0, 1, 24)

    fig, ax = plt.subplots(figsize=(5.5, 3.4), constrained_layout=True)

    ax.hist(d_c,  bins=bins, alpha=0.72, color=CONTROL_C,  edgecolor="white", lw=0.3,
            label=f"Control  (n={len(d_c)},  μ={mu_c:.2f})")
    ax.hist(d_d, bins=bins, alpha=0.72, color=DISTRESS_C, edgecolor="white", lw=0.3,
            label=f"Distress  (n={len(d_d)},  μ={mu_d:.2f})")
    ax.axvline(0.70, color="#333", lw=1.1, ls="--", alpha=0.5)
    ymax = ax.get_ylim()[1]
    ax.text(0.70, ymax * 0.96, "Threshold\n(FRISK = 0.70)",
            ha="center", va="top", fontsize=8.5, color="#444")

    ax.set_xlabel("FRISK Probability"); ax.set_ylabel("Observations")
    ax.set_title("FRISK Probability Distribution — All 120 Companies (360 obs.)",
                 fontweight="bold", pad=12)
    ax.legend(loc="upper left", framealpha=0.9, edgecolor="#ddd", fontsize=9)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    save(fig, "fig_02.pdf")


# ============================================================================
# 图 3 — AUC 柱状图
# ============================================================================
def fig_03_auc_bar():
    models = ["FRISK Ensemble", "AS-Score", "O-Score", "F-Score",
              "Z-Score", "G-Score", "M-Score", "C-Score"]
    aucs   = [0.862, 0.844, 0.762, 0.727, 0.668, 0.636, 0.555, 0.567]
    colors = [MODEL_COLORS[m] for m in models]
    idx = np.argsort(aucs)[::-1]
    models, aucs, colors = [models[i] for i in idx], [aucs[i] for i in idx], [colors[i] for i in idx]

    cat = {
        "FRISK Ensemble": "Ensemble",
        "AS-Score": "A-Share Original", "O-Score": "Top Western (calib.)",
        "Z-Score": "Western (calib.)", "F-Score": "Western (calib.)",
        "G-Score": "Western (calib.)", "M-Score": "Western (calib.)",
        "C-Score": "Not applicable",
    }

    fig, ax = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
    y_pos = np.arange(len(models))
    bars = ax.barh(y_pos, aucs, height=0.55, color=colors,
                   edgecolor="white", lw=0.4)

    for i, v in enumerate(aucs):
        # All values shown outside the bar, clean and consistent
        ax.text(v + 0.008, i, f"{v:.3f}",
                va="center", ha="left",
                fontsize=9, fontweight="bold", color="#444")

    ax.set_yticks(y_pos); ax.set_yticklabels(models, fontweight="bold")
    ax.invert_yaxis(); ax.set_xlabel("AUC")
    ax.set_title("Test-Set AUC by Model (36 Companies, 108 obs.)",
                 fontweight="bold", pad=12)
    ax.set_xlim(0, 1.01)
    ax.axvline(0.50, color="#aaa", lw=0.6, ls="--", alpha=0.5)
    ax.text(0.50, 7.5, "Random (0.50)", ha="center", fontsize=8, color="#999", va="bottom")

    save(fig, "fig_03.pdf")


# ============================================================================
# 图 4 — 四阶段性能演进（分组柱状图 + 图例在顶部外侧）
# ============================================================================
def fig_04_evolution():
    metrics = ["AUC", "Detection Rate\n(Recall)", "1 − FPR\n(Specificity)"]
    phases  = ["Phase 1\n(Original)", "Phase 2\n(Calibrated)",
               "Phase 3\n(AS-Score)", "Phase 4\n(Ensemble)"]
    data = np.array([
        [0.650, 0.760, 0.844, 0.862],
        [0.750, 0.852, 0.926, 0.981],
        [0.600, 0.650, 0.648, 0.950],
    ])

    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)

    n_m, n_p, w = 3, 4, 0.18
    x = np.arange(n_p)
    for j in range(n_m):
        off = (j - (n_m - 1) / 2) * w
        ax.bar(x + off, data[j], w * 0.85, color=PHASE_4,
               edgecolor="white", lw=0.35)
        for i in range(n_p):
            ax.text(x[i] + off, data[j, i] + 0.022, f"{data[j, i]:.3f}",
                    ha="center", va="bottom", fontsize=7.5, color="#555")

    # Legend — above the plot, outside data area
    from matplotlib.patches import Patch
    leg_patches = [Patch(fc=c, ec="white", lw=0.3) for c in PHASE_4]
    ax.legend(leg_patches, [p.replace("\n", " ") for p in phases],
              loc="upper center", bbox_to_anchor=(0.5, 1.14),
              ncol=4, framealpha=0.9, edgecolor="#ddd",
              fontsize=9, title="Phase", title_fontsize=9.5)

    ax.set_xticks(x); ax.set_xticklabels(phases, fontsize=8.5)
    ax.set_ylabel("Score")
    ax.set_title("Four-Phase Performance Evolution", fontweight="bold", pad=35)

    # Footnote: Precision note
    fig.text(0.5, 0.92, "Precision (Phase 4 only, threshold 70%):  0.920",
             ha="center", fontsize=9, color="#777")

    ax.set_ylim(0, 1.12)
    save(fig, "fig_04.pdf")


# ============================================================================
# 图 5 — 时间维度 AUC 衰减
# ============================================================================
def fig_05_temporal():
    years = ["Year−3", "Year−2", "Year−1"]
    data = {
        "FRISK Ensemble": [0.888, 0.878, 0.825],
        "AS-Score":       [0.875, 0.869, 0.801],
        "O-Score":        [0.823, 0.795, 0.759],
        "Z-Score":        [0.752, 0.706, 0.652],
        "F-Score":        [0.672, 0.651, 0.646],
        "G-Score":        [0.707, 0.610, 0.571],
    }
    fig, ax = plt.subplots(figsize=(5.0, 3.2), constrained_layout=True)
    x = np.arange(3)
    for model in reversed(list(data.keys())):
        aucs = data[model]
        top = (model == "FRISK Ensemble")
        ax.plot(x, aucs, marker="o", lw=2.2 if top else 1.0,
                ms=7 if top else 4.5, linestyle="-" if top else (0, (4, 2.5)),
                color=MODEL_COLORS[model], alpha=1.0 if top else 0.5,
                label=model, zorder=8 if top else 2,
                markerfacecolor="white" if top else MODEL_COLORS[model],
                markeredgewidth=1.5 if top else 0.6)
        if top:
            for i, v in enumerate(aucs):
                ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points",
                            xytext=(0, 12), ha="center", fontsize=8.5,
                            fontweight="bold", color=C_DARK)

    ax.set_xticks(x); ax.set_xticklabels(years, fontsize=10)
    ax.set_ylabel("AUC")
    ax.set_title("AUC Decay by Years Before Distress Event",
                 fontweight="bold", pad=12)
    ax.legend(loc="lower left", framealpha=0.9, edgecolor="#ddd",
              fontsize=8.2, ncol=2, columnspacing=0.8)
    ax.set_ylim(0.38, 1.06)
    save(fig, "fig_05.pdf")


# ============================================================================
# 图 6 — 5 折 CV（strip + error bar）
# ============================================================================
def fig_06_cv_boxplot():
    cv_data = {
        "FRISK":      [0.874, 0.870, 0.924, 0.846, 0.810],
        "AS-Score":   [0.869, 0.862, 0.923, 0.777, 0.812],
        "O-Score":    [0.830, 0.784, 0.819, 0.766, 0.749],
        "Z-Score":    [0.708, 0.695, 0.763, 0.647, 0.707],
        "F-Score":    [0.792, 0.497, 0.697, 0.608, 0.598],
        "G-Score":    [0.782, 0.537, 0.688, 0.659, 0.498],
        "M-Score":    [0.593, 0.613, 0.458, 0.576, 0.502],
        "C-Score":    [0.547, 0.387, 0.457, 0.561, 0.358],
    }
    models = list(cv_data.keys())
    means  = [np.mean(cv_data[m]) for m in models]
    stds   = [np.std(cv_data[m], ddof=1) for m in models]

    fig, ax = plt.subplots(figsize=(6.0, 3.5), constrained_layout=True)
    y_pos = np.arange(len(models))
    rng = np.random.default_rng(42)

    for i in range(0, len(models), 2):
        ax.axhspan(i - 0.45, i + 0.45, facecolor="#f8f8f8", zorder=0, lw=0)

    for i, model in enumerate(models):
        pts = cv_data[model]
        c = MODEL_COLORS.get(model, C_GREY)
        ax.scatter(pts, np.full(5, i) + rng.uniform(-0.07, 0.07, 5),
                   s=42, color=c, alpha=0.8, zorder=5, edgecolor="white", lw=0.4)
        ax.errorbar(means[i], i, xerr=stds[i], fmt="D", color=c,
                    markersize=6, capsize=4, capthick=1.2, elinewidth=1.5,
                    zorder=8, markeredgecolor="white", markeredgewidth=0.5)

    ax.set_yticks(y_pos); ax.set_yticklabels(models, fontweight="bold")
    ax.set_xlabel("AUC")
    ax.set_title("5-Fold Cross-Validation AUC (Mean ± SD, n = 5 folds)",
                 fontweight="bold", pad=12)
    ax.axvline(0.50, color="#bbb", lw=0.6, ls="--", alpha=0.4)
    ax.set_xlim(0.26, 1.01)
    save(fig, "fig_06.pdf")


# ════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating 6 figures...\n")
    fig_01_roc()
    fig_02_distribution()
    fig_03_auc_bar()
    fig_04_evolution()
    fig_05_temporal()
    fig_06_cv_boxplot()
    print(f"\nDone -> {OUT_DIR}/")
