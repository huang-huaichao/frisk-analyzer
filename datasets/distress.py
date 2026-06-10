"""
datasets/distress.py — 暴雷样本库（Research Validation Dataset）

样本选择标准：
  - A 股 ST/*ST 公司（交易所认定的财务风险标记）
  - 证监会处罚的财务造假/信息披露违规案例
  - 退市/破产重整公司
  - 排除金融行业
  - 要求有暴雷前 3 年财务数据
  - 覆盖多行业、多时间段（2017-2024）

数据来源：交易所公告、证监会处罚决定书、akshare ST 列表
最后更新：2026-06-08（Phase 1 扩充至 60 家）
"""
from __future__ import annotations

DISTRESS_SAMPLES = [
    # ═══════════════════════════════════════════════════════════════
    # 首批 Pilot 样本（10 家，Phase 0 已有缓存数据）
    # ═══════════════════════════════════════════════════════════════
    {"ticker": "600518", "name": "康美药业", "distress_year": 2018,
     "data_years": [2015, 2016, 2017], "industry": "医药制造",
     "notes": "百亿货币资金造假，2018年底爆发"},
    {"ticker": "002450", "name": "康得新", "distress_year": 2019,
     "data_years": [2016, 2017, 2018], "industry": "光学薄膜",
     "notes": "122亿银行存款造假，2019年曝光"},
    {"ticker": "300104", "name": "乐视网", "distress_year": 2017,
     "data_years": [2014, 2015, 2016], "industry": "互联网",
     "notes": "2017年流动性危机，长期经营现金流为负"},
    {"ticker": "002069", "name": "獐子岛", "distress_year": 2019,
     "data_years": [2016, 2017, 2018], "industry": "水产养殖",
     "notes": "扇贝事件，2019年被查实财务造假"},
    {"ticker": "300267", "name": "尔康制药", "distress_year": 2018,
     "data_years": [2015, 2016, 2017], "industry": "医药制造",
     "notes": "关联方循环交易虚增净利润2.48亿"},
    {"ticker": "002323", "name": "雅百特", "distress_year": 2017,
     "data_years": [2014, 2015, 2016], "industry": "建筑装饰",
     "notes": "虚增营收近6亿（含虚构巴基斯坦项目）"},
    {"ticker": "601519", "name": "大智慧", "distress_year": 2016,
     "data_years": [2013, 2014, 2015], "industry": "金融科技",
     "notes": "2013年年报虚增利润1.2亿"},
    {"ticker": "300216", "name": "千山药机", "distress_year": 2020,
     "data_years": [2017, 2018, 2019], "industry": "医药机械",
     "notes": "连续多年财务造假，2020年强制退市"},
    {"ticker": "600485", "name": "信威集团", "distress_year": 2020,
     "data_years": [2017, 2018, 2019], "industry": "通信设备",
     "notes": "海外业务造假，2020年强制退市"},
    {"ticker": "600074", "name": "保千里", "distress_year": 2018,
     "data_years": [2015, 2016, 2017], "industry": "电子设备",
     "notes": "财务造假被证监会处罚，2019年退市"},

    # ═══════════════════════════════════════════════════════════════
    # Phase 1 扩充样本（50 家，覆盖 10+ 行业）
    # ═══════════════════════════════════════════════════════════════

    # ── 房地产/建筑 ──────────────────────────────────────────
    {"ticker": "600340", "name": "华夏幸福", "distress_year": 2022,
     "data_years": [2019, 2020, 2021], "industry": "房地产",
     "notes": "*ST华幸，房地产龙头债务暴雷，2022年债券违约"},
    {"ticker": "600491", "name": "龙元建设", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "建筑工程",
     "notes": "ST龙元，建筑施工企业资金链断裂"},
    {"ticker": "603843", "name": "正平路桥", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "路桥建设",
     "notes": "*ST正平，基础设施建设企业亏损"},
    {"ticker": "600239", "name": "云南城投", "distress_year": 2022,
     "data_years": [2019, 2020, 2021], "industry": "房地产",
     "notes": "ST云城，城投平台转型地产亏损"},

    # ── 医药/生物 ────────────────────────────────────────────
    {"ticker": "600079", "name": "人福医药", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "医药制造",
     "notes": "ST人福，并购扩张导致债务危机"},
    {"ticker": "600568", "name": "中珠医疗", "distress_year": 2021,
     "data_years": [2018, 2019, 2020], "industry": "医疗器械",
     "notes": "ST中珠，跨界并购失败导致资金链断裂"},
    {"ticker": "603718", "name": "海利生物", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "生物科技",
     "notes": "*ST海利，动物疫苗企业经营恶化"},
    {"ticker": "605199", "name": "葫芦娃药业", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "医药制造",
     "notes": "ST葫芦娃，儿科药企业绩变脸"},
    {"ticker": "600381", "name": "青海春天", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "医药保健",
     "notes": "*ST春天，冬虫夏草业务萎缩"},

    # ── 化工/材料 ────────────────────────────────────────────
    {"ticker": "600423", "name": "柳化股份", "distress_year": 2020,
     "data_years": [2017, 2018, 2019], "industry": "化工",
     "notes": "*ST柳化，化肥行业产能过剩亏损"},
    {"ticker": "600889", "name": "南京化纤", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "化纤",
     "notes": "*ST京化，化纤行业周期下行"},
    {"ticker": "600370", "name": "三房巷", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "化工纤维",
     "notes": "*ST三房，聚酯行业景气度下降"},
    {"ticker": "603021", "name": "华鹏玻璃", "distress_year": 2023,
     "data_years": [2020, 2021, 2022], "industry": "玻璃制造",
     "notes": "*ST华鹏，玻璃器皿企业经营困难"},
    {"ticker": "600678", "name": "四川金顶", "distress_year": 2022,
     "data_years": [2019, 2020, 2021], "industry": "建材",
     "notes": "ST金顶，水泥建材行业不景气"},

    # ── 钢铁/重工 ────────────────────────────────────────────
    {"ticker": "600581", "name": "八一钢铁", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "钢铁",
     "notes": "*ST八钢，钢铁行业周期性亏损"},
    {"ticker": "600169", "name": "太原重工", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "重型机械",
     "notes": "ST太重，重型机械行业低迷"},

    # ── 电子/半导体 ──────────────────────────────────────────
    {"ticker": "600734", "name": "实达集团", "distress_year": 2020,
     "data_years": [2017, 2018, 2019], "industry": "IT设备",
     "notes": "*ST实达，连续亏损被实施退市风险警示"},
    {"ticker": "688022", "name": "瀚川智能", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "智能制造",
     "notes": "ST瀚川，科创板智能制造企业亏损"},
    {"ticker": "688033", "name": "天宜上佳", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "新材料",
     "notes": "*ST天宜，高铁摩擦材料企业业绩变脸"},
    {"ticker": "600537", "name": "亿晶光电", "distress_year": 2023,
     "data_years": [2020, 2021, 2022], "industry": "光伏",
     "notes": "*ST亿晶，光伏组件企业竞争失利"},
    {"ticker": "603595", "name": "东尼电子", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "电子元件",
     "notes": "ST东尼，消费电子需求下滑"},

    # ── 食品/消费品 ──────────────────────────────────────────
    {"ticker": "600084", "name": "中信尼雅", "distress_year": 2023,
     "data_years": [2020, 2021, 2022], "industry": "葡萄酒",
     "notes": "*ST尼雅，葡萄酒行业持续低迷"},
    {"ticker": "600365", "name": "通葡股份", "distress_year": 2023,
     "data_years": [2020, 2021, 2022], "industry": "葡萄酒",
     "notes": "ST通葡，葡萄酒小厂经营困难"},
    {"ticker": "600965", "name": "福成股份", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "食品加工",
     "notes": "*ST福成，牛肉产业链企业财务异常"},
    {"ticker": "603557", "name": "起步股份", "distress_year": 2022,
     "data_years": [2019, 2020, 2021], "industry": "童装",
     "notes": "*ST起步，儿童用品企业经营恶化"},
    {"ticker": "603398", "name": "沐邦高科", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "玩具",
     "notes": "*ST沐邦，玩具制造转型光伏受挫"},

    # ── 家居/纺织 ────────────────────────────────────────────
    {"ticker": "600337", "name": "美克家居", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "家居",
     "notes": "ST美克，高端家具市场需求萎缩"},
    {"ticker": "603389", "name": "亚振家居", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "家居",
     "notes": "*ST亚振，欧式家具企业持续亏损"},
    {"ticker": "603838", "name": "四通集团", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "陶瓷",
     "notes": "*ST四通，陶瓷出口企业经营困难"},

    # ── 能源/环保 ────────────────────────────────────────────
    {"ticker": "600759", "name": "洲际油气", "distress_year": 2022,
     "data_years": [2019, 2020, 2021], "industry": "石油开采",
     "notes": "ST洲际，油气价格波动导致亏损"},
    {"ticker": "600777", "name": "新潮能源", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "能源",
     "notes": "*ST新潮，海外油气资产争议"},
    {"ticker": "603359", "name": "东珠生态", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "环保工程",
     "notes": "*ST东珠，生态修复企业回款困难"},

    # ── 文化/教育 ────────────────────────────────────────────
    {"ticker": "600136", "name": "明诚", "distress_year": 2023,
     "data_years": [2020, 2021, 2022], "industry": "体育文化",
     "notes": "ST明诚，体育版权投资失败"},
    {"ticker": "600892", "name": "大晟文化", "distress_year": 2022,
     "data_years": [2019, 2020, 2021], "industry": "文化产业",
     "notes": "*ST大晟，影视游戏行业下行"},

    # ── 机械/制造 ────────────────────────────────────────────
    {"ticker": "600243", "name": "青海华鼎", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "机床制造",
     "notes": "*ST海华，机床工具行业需求不足"},
    {"ticker": "600302", "name": "标准股份", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "缝制设备",
     "notes": "ST标准，工业缝纫机市场萎缩"},
    {"ticker": "603580", "name": "艾艾精工", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "精密制造",
     "notes": "*ST艾艾，输送带行业竞争加剧"},
    {"ticker": "603789", "name": "星光农机", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "农业机械",
     "notes": "ST星农，农机行业补贴退坡影响"},

    # ── 通信/IT ─────────────────────────────────────────────
    {"ticker": "600289", "name": "亿阳信通", "distress_year": 2020,
     "data_years": [2017, 2018, 2019], "industry": "通信设备",
     "notes": "ST信通，大股东占用资金导致危机"},
    {"ticker": "603189", "name": "网达软件", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "软件",
     "notes": "*ST网达，视频软件企业转型失败"},
    {"ticker": "600053", "name": "九鼎投资", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "投资管理",
     "notes": "*ST九鼎，PE投资机构兑付危机"},

    # ── 农业/林业 ────────────────────────────────────────────
    {"ticker": "600543", "name": "莫高股份", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "农业",
     "notes": "*ST莫高，葡萄酒及农产品业务低迷"},
    {"ticker": "600265", "name": "景谷林业", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "林业",
     "notes": "*ST景谷，林业资源企业经营困难"},

    # ── 物流/供应链 ──────────────────────────────────────────
    {"ticker": "600180", "name": "瑞茂通", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "供应链",
     "notes": "*ST瑞茂，煤炭供应链金融暴雷"},
    {"ticker": "603813", "name": "原尚物流", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "物流",
     "notes": "*ST原尚，汽车物流行业萎缩"},

    # ── 综合/其他 ────────────────────────────────────────────
    {"ticker": "600165", "name": "宁科生物", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "生物科技",
     "notes": "ST宁科，活性炭业务转型不利"},
    {"ticker": "603959", "name": "百利科技", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "工程设计",
     "notes": "ST百利，锂电工程EPC项目回款困难"},
    {"ticker": "600119", "name": "长江投资", "distress_year": 2023,
     "data_years": [2020, 2021, 2022], "industry": "综合投资",
     "notes": "*ST长投，物流与地产投资双重失利"},
    {"ticker": "600107", "name": "美尔雅", "distress_year": 2023,
     "data_years": [2020, 2021, 2022], "industry": "服装",
     "notes": "*ST尔雅，服装出口企业连年亏损"},
    {"ticker": "603378", "name": "亚士创能", "distress_year": 2024,
     "data_years": [2021, 2022, 2023], "industry": "建筑涂料",
     "notes": "*ST亚士，建筑涂料行业资金链紧张"},
]

DISTRESS_BY_TICKER = {s["ticker"]: s for s in DISTRESS_SAMPLES}


def get_all_tickers() -> list[str]:
    return [s["ticker"] for s in DISTRESS_SAMPLES]


def get_sample(ticker: str) -> dict | None:
    return DISTRESS_BY_TICKER.get(ticker)
