"""
preload_cache.py — 批量预下载样本数据到本地缓存

用法：
  python3 preload_cache.py              # 下载全部样本
  python3 preload_cache.py --distress   # 只下载暴雷样本
  python3 preload_cache.py --control    # 只下载对照样本
  python3 preload_cache.py --missing    # 只下载缺失的缓存文件（默认行为）
"""
from __future__ import annotations

import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))

from datasets.distress import DISTRESS_SAMPLES
from datasets.control import CONTROL_SAMPLES
from data.loader import CACHE_DIR


def get_missing_samples(samples):
    """返回缓存不完整的样本"""
    missing = []
    for s in samples:
        ticker = s["ticker"]
        for year in s["data_years"]:
            cache_file = CACHE_DIR / f"{ticker}_{year}.csv"
            if not cache_file.exists():
                missing.append((ticker, year, s.get("name", "")))
    return missing


def download_samples(samples_to_download):
    """逐个下载并缓存"""
    success = 0
    failed = 0
    for ticker, year, name in samples_to_download:
        print(f"  下载 {name}({ticker}) {year} ... ", end="", flush=True)
        try:
            from data.loader import _load_from_akshare
            data = _load_from_akshare(ticker, year)
            print(f"✅ ({len(data)} 字段)")
            success += 1
            time.sleep(1)  # 避免请求过快
        except Exception as e:
            print(f"❌ {e}")
            failed += 1
    return success, failed


def main():
    import argparse
    parser = argparse.ArgumentParser(description="预下载样本财务数据到缓存")
    parser.add_argument("--distress", action="store_true", help="只下载暴雷样本")
    parser.add_argument("--control",  action="store_true", help="只下载对照样本")
    parser.add_argument("--all",      action="store_true", help="下载全部（包括已有缓存的）")
    args = parser.parse_args()

    samples = []
    if args.distress:
        samples = DISTRESS_SAMPLES
    elif args.control:
        samples = CONTROL_SAMPLES
    else:
        samples = DISTRESS_SAMPLES + CONTROL_SAMPLES

    print(f"样本总数：{len(samples)} 只股票 × 3 年 = {sum(len(s['data_years']) for s in samples)} 个数据点")

    if args.all:
        to_download = [(s["ticker"], y, s.get("name", ""))
                       for s in samples for y in s["data_years"]]
    else:
        to_download = get_missing_samples(samples)

    print(f"需要下载：{len(to_download)} 个文件\n")

    if not to_download:
        print("所有缓存已完整，无需下载。")
        return

    success, failed = download_samples(to_download)

    print(f"\n完成：✅ {success} 成功 / ❌ {failed} 失败 / 共 {success + failed} 个")


if __name__ == "__main__":
    main()
