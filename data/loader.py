"""
data/loader.py — 财务数据加载器

优先级：
  1. 本地 CSV 缓存（data/cache/<ticker>_<report>.csv）
  2. akshare 实时拉取（需要网络访问中国数据源）

标准字段映射：将新浪/东方财富中文字段名统一转换为英文标准字段名
"""
from __future__ import annotations

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path

# 本地缓存目录
CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# ── 主加载函数 ─────────────────────────────────────────────────────────

def load_financial_data(ticker: str, year: int, *, fetch_market_cap: bool = True, cache_only: bool = False) -> dict:
    """
    加载指定股票指定年份的标准化财务数据。

    优先从本地缓存读取，缓存不存在时调用 akshare。
    返回包含当年和上年字段的扁平字典（prev_ 前缀为上年数据）。

    Args:
        ticker: 股票代码，如 "600518"
        year:   报告年份，如 2017
        fetch_market_cap: 是否尝试从网络获取真实市值（batch 模式建议 False）
        cache_only: 仅从缓存加载，无缓存则抛出异常（batch 模式建议 True 以加速）

    Returns:
        标准化财务数据字典
    """
    cache_file = CACHE_DIR / f"{ticker}_{year}.csv"

    if cache_file.exists():
        data = _load_from_cache(cache_file)
        data["_ticker"] = ticker
        data["_year"] = year
        # 尝试补全市值（仅单股分析时）
        if fetch_market_cap:
            _fill_market_cap(data)
        elif "market_cap" not in data:
            data["market_cap"] = data.get("total_equity", 0)
        return data

    if cache_only:
        raise FileNotFoundError(f"缓存不存在：{cache_file.name}（cache_only 模式跳过网络下载）")

    # 尝试 akshare 拉取
    try:
        return _load_from_akshare(ticker, year)
    except Exception as e:
        raise RuntimeError(
            f"无法加载 {ticker} {year} 年财务数据。\n"
            f"原因：{e}\n"
            f"请确保：\n"
            f"  1. 网络可访问新浪财经 / 东方财富\n"
            f"  2. 或将数据放置于 data/cache/{ticker}_{year}.csv"
        )


def load_multi_year(ticker: str, years: list[int]) -> dict[int, dict]:
    """加载多年数据，返回 {year: data_dict}"""
    result = {}
    for year in years:
        try:
            result[year] = load_financial_data(ticker, year)
        except Exception as e:
            print(f"[Loader] ⚠️  {ticker} {year} 年数据加载失败：{e}")
    return result


def _load_from_cache(cache_file: Path) -> dict:
    """从 CSV 缓存文件加载"""
    df = pd.read_csv(cache_file, index_col=0)
    return {row: float(df.loc[row, "value"]) for row in df.index
            if not pd.isna(df.loc[row, "value"])}


def _load_from_akshare(ticker: str, year: int) -> dict:
    """从 akshare 拉取三大报表并解析为标准字段字典"""
    import akshare as ak

    prefix = _ticker_prefix(ticker)
    full_code = f"{prefix}{ticker}"

    # 拉取三大报表
    bs = ak.stock_financial_report_sina(stock=full_code, symbol="资产负债表")
    inc = ak.stock_financial_report_sina(stock=full_code, symbol="利润表")
    cf = ak.stock_financial_report_sina(stock=full_code, symbol="现金流量表")

    # 新浪报表中文字段 → 标准英文字段名映射
    BALANCE_MAP = {
        "货币资金":                "cash",
        "应收账款":                "accounts_receivable",
        "其他应收款":              "other_receivables",
        "存货":                    "inventory",
        "流动资产合计":            "current_assets",
        "固定资产":                "ppe",
        "资产总计":                "total_assets",
        "短期借款":                "short_term_debt",
        "应付账款":                "accounts_payable",
        "流动负债合计":            "current_liabilities",
        "长期借款":                "long_term_debt",
        "负债合计":                "total_liabilities",
        "未分配利润":              "retained_earnings",
        "股东权益合计":            "total_equity",
        "实收资本（或股本）":      "shares_outstanding",
        "股本":                    "shares_outstanding",
    }
    INCOME_MAP = {
        "营业总收入":              "revenue",
        "营业收入":                "revenue",
        "营业总成本":              "total_operating_cost",
        "营业成本":                "cogs",
        "销售费用":                "selling_expense",
        "管理费用":                "admin_expense",
        "财务费用":                "finance_expense",
        "营业利润":                "operating_profit",
        "利润总额":                "pretax_income",
        "净利润":                  "net_income",
        "归属于母公司所有者的净利润": "net_income_parent",
        "研发费用":                "rd_expense",
        "研发支出":                "rd_expense",
    }
    CASHFLOW_MAP = {
        "经营活动产生的现金流量净额": "cfo",
        "投资活动产生的现金流量净额": "cfi",
        "筹资活动产生的现金流量净额": "cff",
        "固定资产折旧、油气资产折耗、生产性生物资产折旧": "depreciation",
        "资产减值损失":             "impairment",
        "购建固定资产、无形资产和其他长期资产支付的现金": "capex",
    }

    def _find_report_row(df, y):
        """在按 '报告日' 为索引的 DataFrame 中查找指定年份的年报行。

        现代版 akshare 返回的格式是行=报告期、列=财务字段。
        '报告日' 列包含 '2023-12-31'、'2023-06-30' 等。
        优先选择 12-31（年报），无年报时选最近的季报。
        """
        if "报告日" not in df.columns:
            return None
        best = None
        has_annual = False
        for idx, row in df.iterrows():
            date_str = str(row["报告日"])
            if date_str.startswith(str(y)):
                if "12-31" in date_str:
                    return idx  # 年报优先，直接返回
                if not has_annual:
                    best = idx
        return best

    def _find_prev_report_row(df, y):
        return _find_report_row(df, y - 1)

    def extract_fields_modern(df, field_map, year_row_idx, prev_row_idx=None):
        result = {}
        if df is None or year_row_idx is None:
            return result
        for cn, en in field_map.items():
            if cn in df.columns:
                val = df.loc[year_row_idx, cn]
                result[en] = _to_float(val)
                if prev_row_idx is not None and prev_row_idx in df.index:
                    result[f"{en}_prev"] = _to_float(df.loc[prev_row_idx, cn])
        return result

    year_row_bs   = _find_report_row(bs, year)
    prev_row_bs   = _find_prev_report_row(bs, year)
    year_row_inc  = _find_report_row(inc, year)
    prev_row_inc  = _find_prev_report_row(inc, year)
    year_row_cf   = _find_report_row(cf, year)

    data = {}
    data.update(extract_fields_modern(bs,  BALANCE_MAP,  year_row_bs,  prev_row_bs))
    data.update(extract_fields_modern(inc, INCOME_MAP,   year_row_inc, prev_row_inc))
    data.update(extract_fields_modern(cf,  CASHFLOW_MAP, year_row_cf))

    # 存储股票标识，供 _derive_fields 中获取市值使用
    data["_ticker"] = ticker
    data["_year"] = year

    # 派生字段
    _derive_fields(data)

    # 保存缓存
    _save_cache(ticker, year, data)
    return data


def _derive_fields(data: dict) -> None:
    """根据基础字段派生复合字段"""
    # EBIT = 利润总额（税前利润）+ 财务费用（含利息支出）
    # 这是中国会计准则下常见的 EBIT 近似计算方式
    if "ebit" not in data:
        pi = data.get("pretax_income", 0)
        fe = data.get("finance_expense", 0)
        # 财务费用为负数时（如利息收入大于利息支出），仅当正数时才加回
        data["ebit"] = pi + max(fe, 0) if fe != 0 else pi

    # SGA = 销售费用 + 管理费用
    if "sga_expense" not in data:
        data["sga_expense"] = (
            data.get("selling_expense", 0) + data.get("admin_expense", 0)
        )
    if "sga_expense_prev" not in data:
        data["sga_expense_prev"] = (
            data.get("selling_expense_prev", 0) + data.get("admin_expense_prev", 0)
        )

    # 市值：优先从 akshare 实时行情获取，失败则用账面权益代替
    if "market_cap" not in data:
        data["market_cap"] = _fetch_market_cap(data.get("_ticker", "")) or data.get("total_equity", 0)

    # CapEx：未直接获取时从投资现金流派生（capex = -CFI，取正数）
    if "capex" not in data or data.get("capex", 0) == 0:
        cfi = data.get("cfi", 0)
        data["capex"] = abs(min(cfi, 0))
    if "capex_prev" not in data or data.get("capex_prev", 0) == 0:
        cfi_prev = data.get("cfi_prev", 0)
        data["capex_prev"] = abs(min(cfi_prev, 0))


def _fetch_market_cap(ticker: str) -> float | None:
    """从 akshare 获取股票真实总市值（单位：元）。

    优先使用个股信息接口，失败则从实时行情批量获取。
    返回 None 时调用方应 fallback 到账面权益。
    """
    if not ticker:
        return None

    # 本地缓存，避免重复调用
    cache_file = CACHE_DIR / "_market_cap_cache.json"
    try:
        if cache_file.exists():
            with open(cache_file) as f:
                cache = json.load(f)
            if ticker in cache:
                return cache[ticker]
    except Exception:
        pass

    try:
        import akshare as ak

        # 方法1：个股信息查询接口
        try:
            info = ak.stock_individual_info_orth(symbol=ticker)
            if info is not None and not info.empty:
                for _, row in info.iterrows():
                    item = str(row.iloc[0])
                    if "总市值" in item:
                        raw = str(row.iloc[1]).replace(",", "").strip()
                        val = float(raw)
                        # akshare 返回的单位是亿元（≈1e8），转为元
                        if val < 1e6:
                            val = val * 1e8
                        _save_market_cap_cache(ticker, val)
                        return val
        except Exception:
            pass

        # 方法2：批量实时行情接口（兜底）
        try:
            df = ak.stock_zh_a_spot()
            # 查找代码列（akshare 可能用 "代码" 或 "symbol"）
            code_col = "代码" if "代码" in df.columns else df.columns[0]
            if "总市值" in df.columns:
                row = df[df[code_col] == ticker]
                if not row.empty:
                    val = float(row["总市值"].values[0])
                    # 实时行情总市值单位可能是万元或亿元
                    if val < 1e7:
                        val = val * 1e4
                    _save_market_cap_cache(ticker, val)
                    return val
        except Exception:
            pass
    except Exception:
        pass

    return None


def _save_market_cap_cache(ticker: str, value: float) -> None:
    """保存市值缓存"""
    cache_file = CACHE_DIR / "_market_cap_cache.json"
    try:
        cache = {}
        if cache_file.exists():
            with open(cache_file) as f:
                cache = json.load(f)
        cache[ticker] = value
        with open(cache_file, "w") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _fill_market_cap(data: dict) -> None:
    """补全市值字段（针对缓存数据）"""
    if "market_cap" not in data or data.get("market_cap", 0) == data.get("total_equity", 0):
        ticker = data.get("_ticker", "")
        mc = _fetch_market_cap(ticker)
        if mc is not None:
            data["market_cap"] = mc


def _ticker_prefix(ticker: str) -> str:
    """根据股票代码返回 akshare 前缀（sh/sz/bj）。

    规则：
      - 6xxxxx / 688xxx → sh（主板/科创板）
      - 000xxx / 002xxx / 003xxx / 300xxx → sz（主板/中小板/创业板）
      - 8xxxxx / 4xxxxx → bj（北交所/老三板）
    """
    if ticker.startswith(("6", "688")):
        return "sh"
    elif ticker.startswith(("0", "002", "003", "300")):
        return "sz"
    else:
        # 北交所、老三板等
        return "bj"


def _to_float(val) -> float:
    """安全转换为 float，失败返回 0"""
    try:
        return float(str(val).replace(",", "").replace("--", "0"))
    except Exception:
        return 0.0


def _save_cache(ticker: str, year: int, data: dict) -> None:
    """将数据字典保存为 CSV 缓存（排除元数据字段）"""
    metadata_keys = {"_ticker", "_year"}
    filtered = {k: v for k, v in data.items() if k not in metadata_keys}
    df = pd.DataFrame(list(filtered.items()), columns=["field", "value"])
    df.set_index("field").to_csv(CACHE_DIR / f"{ticker}_{year}.csv")
