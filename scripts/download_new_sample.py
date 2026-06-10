"""
scripts/download_new_sample.py — 下载新样本（158对）的财报数据

基于 research_sample_v2.csv，批量下载 316 家公司 × 3 年 = 948 条财报缓存。
支持断点续传、限速、进度显示。

运行：python scripts/download_new_sample.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from data.loader import CACHE_DIR, _load_from_akshare

SAMPLE_FILE = Path(__file__).parent.parent / "datasets" / "research_sample_v2.csv"
DELAY_SECONDS = 2.5
MAX_RETRIES = 2


def main():
    print("=" * 60)
    print("  新样本批量财报下载")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    sample = pd.read_csv(SAMPLE_FILE)
    sample['ticker_str'] = sample['ticker'].astype(str).str.zfill(6)

    # 构建下载任务
    tasks = []
    for _, row in sample.iterrows():
        ticker = row['ticker_str']
        name = row['name']
        group = row['group']
        years = row['data_years']
        # data_years 可能是字符串 "[2021, 2022, 2023]"
        if isinstance(years, str):
            years = eval(years)
        for year in years:
            tasks.append((ticker, name, group, int(year)))

    # 断点续传
    existing = set()
    for f in CACHE_DIR.glob("*_????.csv"):
        parts = f.stem.split('_')
        if len(parts) == 2:
            existing.add(f"{parts[0]}_{parts[1]}")

    total = len(tasks)
    skipped = sum(1 for t in tasks if f"{t[0]}_{t[3]}" in existing)
    to_download = total - skipped

    print(f"\n  总任务: {total}")
    print(f"  已有缓存跳过: {skipped}")
    print(f"  需下载: {to_download}")
    print(f"  预计时间: {to_download * DELAY_SECONDS / 60:.0f} 分钟")

    success = 0
    failed = []

    for i, (ticker, name, group, year) in enumerate(tasks):
        cache_key = f"{ticker}_{year}"
        if cache_key in existing:
            continue

        ok = False
        for attempt in range(MAX_RETRIES):
            try:
                data = _load_from_akshare(ticker, year)
                if data and len(data) > 5:
                    ok = True
                    break
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(DELAY_SECONDS * 2)
                else:
                    failed.append({'ticker': ticker, 'name': name, 'year': year, 'error': str(e)[:80]})

        done = skipped + success + (1 if ok else 0)
        if ok:
            success += 1
            print(f"  [{done}/{total}] ✓ {name}({ticker}) {year}")
        else:
            print(f"  [{done}/{total}] ✗ {name}({ticker}) {year}")

        time.sleep(DELAY_SECONDS)

    print(f"\n{'='*60}")
    print(f"  下载完成")
    print(f"  新下载: {success}")
    print(f"  失败: {len(failed)}")
    print(f"  缓存总数: {len(list(CACHE_DIR.glob('*_????.csv')))}")
    if failed:
        print(f"\n  失败详情:")
        for f in failed[:20]:
            print(f"    {f['name']}({f['ticker']}) {f['year']}: {f['error'][:50]}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
