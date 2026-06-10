"""
screening/distress_screener.py — 暴雷公司筛选器

从 akshare 获取 A 股 ST/*ST 列表，结合已知案例，
生成结构化的暴雷候选池。

使用方式：
    python screening/distress_screener.py     # 输出候选列表
    python screening/distress_screener.py --save  # 保存到 JSON
"""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── 金融行业排除列表 ──────────────────────────────────────────
FINANCE_KEYWORDS = ["银行", "保险", "证券", "信托", "期货", "金融"]
FINANCE_TICKER_PREFIX = ("601", "600000", "6013")  # 多数银行/券商代码

# ── 已知暴雷案例（Phase 0 已有 10 家） ────────────────────────
EXISTING_DISTRESS = {
    "600518", "002450", "300104", "002069", "300267",
    "002323", "601519", "300216", "600485", "600074",
}


def fetch_st_list() -> list[dict]:
    """
    从 akshare 获取当前 A 股 ST/*ST 公司列表。

    Returns:
        [{"ticker": str, "name": str, "exchange": str}, ...]
    """
    import akshare as ak

    results = []

    for symbol in ["主板A股", "主板B股", "科创板"]:
        try:
            df = ak.stock_info_sh_name_code(symbol=symbol)
            for _, row in df.iterrows():
                name = str(row.get("证券简称", ""))
                if "ST" not in name:
                    continue
                ticker = str(row.get("证券代码", ""))
                if len(ticker) != 6:
                    continue
                # 排除金融行业
                full_name = str(row.get("公司全称", ""))
                if any(kw in full_name for kw in FINANCE_KEYWORDS):
                    continue
                results.append({
                    "ticker": ticker,
                    "name": name.replace("*ST", "").replace("ST", ""),
                    "st_label": name,
                    "full_name": full_name,
                    "exchange": symbol,
                })
        except Exception as e:
            print(f"  [Screener] 获取 {symbol} 失败: {e}")

    # 去重
    seen = set()
    unique = []
    for r in results:
        if r["ticker"] not in seen:
            seen.add(r["ticker"])
            unique.append(r)

    return unique


def fetch_sz_st_list() -> list[dict]:
    """获取深交所 ST 股票（akshare 的深市接口）"""
    import akshare as ak
    results = []

    try:
        df = ak.stock_info_sz_name_code(indicator="A股列表")
        for _, row in df.iterrows():
            name = str(row.get("公司简称", row.get("A股简称", "")))
            if "ST" not in name:
                continue
            ticker = str(row.get("A股代码", row.get("公司代码", "")))
            if len(ticker) != 6:
                continue
            full_name = str(row.get("公司全称", ""))
            if any(kw in full_name for kw in FINANCE_KEYWORDS):
                continue
            results.append({
                "ticker": ticker,
                "name": name.replace("*ST", "").replace("ST", ""),
                "st_label": name,
                "full_name": full_name,
                "exchange": "深市A股",
            })
    except Exception as e:
        print(f"  [Screener] 获取深市 ST 失败: {e}")

    return results


def get_all_st_candidates() -> list[dict]:
    """获取沪深两市所有 ST 候选"""
    sh = fetch_st_list()
    sz = fetch_sz_st_list()
    # 合并去重
    seen = {r["ticker"] for r in sh}
    for r in sz:
        if r["ticker"] not in seen:
            sh.append(r)
    return sh


def main():
    print("=" * 60)
    print("  暴雷公司筛选器 — 从 ST 列表生成候选池")
    print("=" * 60)

    print("\n[1] 获取 ST/*ST 公司列表...")
    candidates = get_all_st_candidates()
    print(f"  找到 {len(candidates)} 家 ST 公司（已排除金融行业）")

    print(f"\n[2] 排除已有 {len(EXISTING_DISTRESS)} 家...")
    new_candidates = [c for c in candidates if c["ticker"] not in EXISTING_DISTRESS]
    print(f"  新增候选: {len(new_candidates)} 家")

    # 按代码排序输出
    new_candidates.sort(key=lambda x: x["ticker"])

    print(f"\n[3] 候选列表（前 30 家）：")
    print(f"  {'代码':8s} {'ST标签':10s} {'简称':10s}")
    print("  " + "-" * 35)
    for c in new_candidates[:30]:
        print(f"  {c['ticker']:8s} {c['st_label']:10s} {c['name']:10s}")

    if len(new_candidates) > 30:
        print(f"  ... 还有 {len(new_candidates) - 30} 家")

    # 保存
    out_path = Path(__file__).parent.parent / "data" / "st_candidates.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(new_candidates, f, ensure_ascii=False, indent=2)
    print(f"\n[4] 完整候选已保存: {out_path}")

    # 统计
    print(f"\n  已有暴雷: {len(EXISTING_DISTRESS)} 家")
    print(f"  新增候选: {len(new_candidates)} 家")
    print(f"  总计可用: {len(EXISTING_DISTRESS) + len(new_candidates)} 家")
    print(f"  目标: 60 家暴雷 + 60 家对照")


if __name__ == "__main__":
    main()
