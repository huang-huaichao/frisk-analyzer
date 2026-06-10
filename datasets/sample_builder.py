"""
datasets/sample_builder.py — 研究样本构建器

功能：
  1. 加载风险事件库（退市/ST/欺诈）
  2. 从 A 股列表中匹配同行业对照公司
  3. 输出统一格式的研究样本 CSV

设计原则：
  - 行业匹配优先（使用深交所一级行业分类）
  - 排除所有风险事件库中的公司
  - 同行业 1:1 匹配（每家风险公司配一家对照）
  - 如果同行业无可用对照，标记为 unmatched

使用方式：
  python datasets/sample_builder.py
  输出：datasets/research_sample_v2.csv
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import pandas as pd

# ─── 路径 ──────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent
PROJECT_DIR = DATA_DIR.parent
OUTPUT_FILE = DATA_DIR / "research_sample_v2.csv"

# ─── 风险事件库 ────────────────────────────────────────────────
DELIST_FILE = DATA_DIR / "genuine_delisted_library.csv"
ST_FILE = DATA_DIR / "genuine_st_library.csv"
FRAUD_CSV = DATA_DIR / "fraud_library_v1.csv"

# ─── A 股列表 ──────────────────────────────────────────────────
# 由 sample_builder 运行前生成（或从 akshare 实时拉取）
SZ_ALL = Path("/tmp/sz_all_stocks.csv")
SH_ALL = Path("/tmp/sh_all_stocks.csv")
KC_ALL = Path("/tmp/kc_all_stocks.csv")


def load_risk_companies() -> pd.DataFrame:
    """加载所有风险事件库，合并为统一格式。"""
    frames = []

    # 退市库
    if DELIST_FILE.exists():
        dl = pd.read_csv(DELIST_FILE)
        dl = dl.rename(columns={"company": "name"})
        dl["event_type"] = "Delist"
        frames.append(dl[["ticker", "name", "event_type"]])

    # ST 库
    if ST_FILE.exists():
        st = pd.read_csv(ST_FILE)
        st = st.rename(columns={"company": "name"})
        st["event_type"] = "ST"
        frames.append(st[["ticker", "name", "event_type"]])

    # 欺诈库
    if FRAUD_CSV.exists():
        fr = pd.read_csv(FRAUD_CSV)
        fr = fr.rename(columns={"company": "name"})
        fr["event_type"] = "Fraud"
        frames.append(fr[["ticker", "name", "event_type"]])

    if not frames:
        raise FileNotFoundError("没有找到任何风险事件库文件")

    risk = pd.concat(frames, ignore_index=True)
    risk["ticker"] = risk["ticker"].astype(str).str.zfill(6)
    risk = risk.drop_duplicates(subset="ticker", keep="first")
    return risk


def load_stock_pool() -> pd.DataFrame:
    """加载 A 股股票池（含行业分类）。"""
    frames = []

    if SZ_ALL.exists():
        sz = pd.read_csv(SZ_ALL)
        frames.append(sz)

    if SH_ALL.exists():
        sh = pd.read_csv(SH_ALL)
        frames.append(sh)

    if KC_ALL.exists():
        kc = pd.read_csv(KC_ALL)
        frames.append(kc)

    if not frames:
        raise FileNotFoundError("没有找到 A 股列表文件，请先运行 akshare 抓取")

    pool = pd.concat(frames, ignore_index=True)
    pool["ticker"] = pool["ticker"].astype(str).str.zfill(6)
    pool = pool.drop_duplicates(subset="ticker", keep="first")
    return pool


def assign_industries(risk: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """从 A 股列表中获取风险公司的行业分类。"""
    industry_map = pool.set_index("ticker")["industry"].to_dict()
    risk["industry"] = risk["ticker"].map(industry_map).fillna("")
    return risk


def match_controls(
    risk: pd.DataFrame,
    pool: pd.DataFrame,
    risk_tickers: set[str],
) -> pd.DataFrame:
    """
    为每家风险公司匹配同行业对照公司。

    匹配规则：
      1. 同行业（level-1 行业分类）
      2. 不在任何风险事件库中
      3. 同交易所优先（深交所优先配深交所）
    """
    # 可用对照池（排除风险公司）
    available = pool[~pool["ticker"].isin(risk_tickers)].copy()

    controls = []
    matched_industries = {}  # industry -> [available tickers]

    for _, row in risk.iterrows():
        ticker = row["ticker"]
        industry = row.get("industry", "")

        if not industry:
            controls.append({
                "ticker": ticker,
                "name": row["name"],
                "industry": "",
                "match_for": ticker,
                "status": "unmatched",
            })
            continue

        # 找同行业可用公司
        if industry not in matched_industries:
            candidates = available[available["industry"] == industry]
            matched_industries[industry] = candidates["ticker"].tolist()

        candidates = matched_industries[industry]
        if candidates:
            control_ticker = candidates.pop(0)
            control_name = available[available["ticker"] == control_ticker]["name"].values[0]
            controls.append({
                "ticker": control_ticker,
                "name": control_name,
                "industry": industry,
                "match_for": ticker,
                "status": "matched",
            })
        else:
            controls.append({
                "ticker": "",
                "name": "",
                "industry": industry,
                "match_for": ticker,
                "status": "no_available",
            })

    return pd.DataFrame(controls)


def build_research_sample() -> pd.DataFrame:
    """构建完整研究样本。"""
    print("加载风险事件库...")
    risk = load_risk_companies()
    risk_tickers = set(risk["ticker"])
    print(f"  风险公司: {len(risk)}")

    print("加载 A 股股票池...")
    pool = load_stock_pool()
    print(f"  可用股票: {len(pool)}")

    print("分配行业分类...")
    risk = assign_industries(risk, pool)
    industry_counts = risk[risk["industry"] != ""]["industry"].value_counts()
    print(f"  有行业数据: {risk[risk['industry'] != ''].shape[0]}")
    print(f"  无行业数据: {risk[risk['industry'] == ''].shape[0]}")

    print("匹配对照公司...")
    controls = match_controls(risk, pool, risk_tickers)
    matched = controls[controls["status"] == "matched"]
    unmatched = controls[controls["status"] != "matched"]
    print(f"  成功匹配: {len(matched)}")
    print(f"  未匹配: {len(unmatched)}")

    # 构建统一输出
    risk_output = risk.copy()
    risk_output["group"] = "distress"
    risk_output["match_for"] = ""

    control_output = matched.copy()
    control_output["group"] = "control"
    control_output["event_type"] = "Normal"

    # 合并
    output = pd.concat([
        risk_output[["ticker", "name", "group", "event_type", "industry", "match_for"]],
        control_output[["ticker", "name", "group", "event_type", "industry", "match_for"]],
    ], ignore_index=True)

    output = output.sort_values(["group", "industry", "ticker"]).reset_index(drop=True)
    return output


def main():
    output = build_research_sample()
    output.to_csv(OUTPUT_FILE, index=False)
    print(f"\n=== 研究样本已生成 ===")
    print(f"输出: {OUTPUT_FILE}")
    print(f"总计: {len(output)} 条")
    print(f"  风险公司 (distress): {len(output[output['group']=='distress'])}")
    print(f"  对照公司 (control): {len(output[output['group']=='control'])}")
    print(f"\n=== 行业分布 ===")
    print(output[output["group"] == "distress"]["industry"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
