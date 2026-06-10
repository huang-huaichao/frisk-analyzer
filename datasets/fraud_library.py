"""
datasets/fraud_library.py — A股财务造假处罚库（CSRC 官方数据）

数据来源：证监会行政处罚决定书 + 证监会官网典型案例通报
event_date 字段：待补充（需逐条从处罚决定书原文获取）
最后更新：2026-06-10
"""
from __future__ import annotations

# event_date 说明：
#   当前所有 fraud 案例的 event_date 均为空字符串，待人工核验补充。
#   获取方式：逐条查询证监会行政处罚决定书原文，提取处罚日期。
#   数据源：
#     - 证监会官网：http://www.csrc.gov.cn/csrc/c100033/common_list.shtml（行政处罚）
#     - 巨潮资讯网：http://www.cninfo.com.cn（搜索处罚决定书编号）

FRAUD_EVENTS = [
    # ═══════════════════════════════════════════════════════════
    # 2020年 证监会典型违法案例（已确认，日期待补）
    # ═══════════════════════════════════════════════════════════
    {"ticker": "002450", "company": "康得新", "industry": "光学薄膜",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "2015-2018虚增利润115亿，证监会行政处罚决定书"},
    {"ticker": "600518", "company": "康美药业", "industry": "医药制造",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "2016-2018虚增货币资金887亿，证监会行政处罚决定书"},
    {"ticker": "002069", "company": "獐子岛", "industry": "水产养殖",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "2016-2017利润造假，证监会行政处罚决定书"},

    # ═══════════════════════════════════════════════════════════
    # 2021年 证监会处罚案例（已确认，日期待补）
    # ═══════════════════════════════════════════════════════════
    {"ticker": "002680", "company": "长生生物", "industry": "生物疫苗",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "疫苗造假事件，证监会行政处罚决定书"},
    {"ticker": "300104", "company": "乐视网", "industry": "互联网",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "2007-2016财务造假，证监会行政处罚决定书"},
    {"ticker": "000760", "company": "斯太退", "industry": "汽车制造",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "000839", "company": "中信国安", "industry": "综合",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "002181", "company": "粤传媒", "industry": "传媒",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "002370", "company": "亚太药业", "industry": "医药制造",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "002247", "company": "聚力文化", "industry": "新材料",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "002005", "company": "德豪润达", "industry": "LED芯片",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "000663", "company": "永安林业", "industry": "林业",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "002770", "company": "科迪乳业", "industry": "乳制品",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "000523", "company": "广州浪奇", "industry": "日化",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "002052", "company": "同洲电子", "industry": "电子制造",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "002235", "company": "安妮股份", "industry": "互联网",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "603111", "company": "康尼机电", "industry": "轨道交通",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "600978", "company": "宜华生活", "industry": "家居",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "600532", "company": "未名医药", "industry": "医药制造",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "600634", "company": "富控互动", "industry": "游戏",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},

    # ═══════════════════════════════════════════════════════════
    # 2022年 证监会典型违法案例（已确认，日期待补）
    # ═══════════════════════════════════════════════════════════
    {"ticker": "600090", "company": "同济堂", "industry": "医药流通",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "2016-2019虚增收入211亿，证监会行政处罚决定书"},
    {"ticker": "300028", "company": "豫金刚石", "industry": "金刚石工具",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "2016-2019虚增利润1.5亿，证监会行政处罚决定书"},
    {"ticker": "002470", "company": "金正大", "industry": "化肥",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "2015-2018虚增收入230亿，证监会行政处罚决定书"},
    {"ticker": "002426", "company": "胜利精密", "industry": "精密制造",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "2016-2018虚增利润6.54亿，证监会行政处罚决定书"},

    # ═══════════════════════════════════════════════════════════
    # 其他已确认案例（日期待补）
    # ═══════════════════════════════════════════════════════════
    {"ticker": "000971", "company": "高升控股", "industry": "通信服务",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "关联方资金占用+财务造假，证监会行政处罚决定书"},
    {"ticker": "600175", "company": "美都能源", "industry": "能源",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "虚增收入+信息披露违规，证监会行政处罚决定书"},
    {"ticker": "600355", "company": "精伦电子", "industry": "电子制造",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假，证监会行政处罚决定书"},
    {"ticker": "002071", "company": "长城影视", "industry": "影视传媒",
     "event_type": "Fraud", "event_date": "", "source": "CSRC",
     "notes": "财务造假+信息披露违规，证监会行政处罚决定书"},
]


def get_fraud_by_ticker(ticker: str) -> dict | None:
    """按股票代码查询"""
    for e in FRAUD_EVENTS:
        if e["ticker"] == ticker:
            return e
    return None


def get_fraud_stats() -> dict:
    """统计"""
    return {
        "total": len(FRAUD_EVENTS),
        "date_filled": sum(1 for e in FRAUD_EVENTS if e["event_date"]),
        "date_pending": sum(1 for e in FRAUD_EVENTS if not e["event_date"]),
    }
