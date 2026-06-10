"""
scripts/download_data.py — 批量下载财报缓存

遍历所有暴雷/对照样本，用 akshare 下载财报数据到 data/cache/。
支持断点续传（已有缓存跳过）和指数退避。

运行：python scripts/download_data.py
"""
from __future__ import annotations

import sys
import os
import time
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.distress import DISTRESS_SAMPLES
from datasets.control import CONTROL_SAMPLES
from data.loader import CACHE_DIR, _load_from_akshare

# ── 配置 ──────────────────────────────────────────────────────
DELAY_SECONDS = 2.5       # 每次请求间隔（秒），避免被限速
MAX_RETRIES = 2            # 单条记录最大重试次数
REPORT_FILE = CACHE_DIR / "download_report.json"


def main():
    print("=" * 60)
    print("  FRIS-AShare 批量财报下载")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    # 合并所有样本
    all_samples = []
    for s in DISTRESS_SAMPLES:
        all_samples.append({**s, "group": "distress"})
    for s in CONTROL_SAMPLES:
        all_samples.append({**s, "group": "control"})

    # 统计
    total = sum(len(s["data_years"]) for s in all_samples)
    print(f"\n  暴雷: {len(DISTRESS_SAMPLES)} 家 × 3年 = {len(DISTRESS_SAMPLES)*3} 条")
    print(f"  对照: {len(CONTROL_SAMPLES)} 家 × ~3年 = {len(CONTROL_SAMPLES)*3} 条")
    print(f"  预计总量: {total} 条")
    print(f"  缓存目录: {CACHE_DIR}")

    # 检查已有缓存
    existing = list(CACHE_DIR.glob("*_????.csv"))
    print(f"  已有缓存: {len(existing)} 个文件")

    # 下载
    success = 0
    skipped = 0
    failed = []

    for si, sample in enumerate(all_samples):
        ticker = sample["ticker"]
        name = sample["name"]
        group = sample["group"]

        for year in sample["data_years"]:
            cache_file = CACHE_DIR / f"{ticker}_{year}.csv"

            # 断点续传：已有缓存跳过
            if cache_file.exists():
                skipped += 1
                continue

            # 下载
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
                        failed.append({
                            "ticker": ticker, "name": name,
                            "year": year, "error": str(e)[:100],
                        })

            if ok:
                success += 1
                progress = success + skipped
                print(f"  [{progress}/{total}] ✓ {name}({ticker}) {year}")
            else:
                print(f"  [{success+skipped}/{total}] ✗ {name}({ticker}) {year}")

            # 限速
            time.sleep(DELAY_SECONDS)

    # 报告
    print(f"\n{'='*60}")
    print(f"  下载完成")
    print(f"  新下载: {success}")
    print(f"  已有缓存跳过: {skipped}")
    print(f"  失败: {len(failed)}")
    print(f"  缓存文件总数: {len(list(CACHE_DIR.glob('*_????.csv')))}")
    print(f"{'='*60}")

    if failed:
        print("\n  失败详情：")
        for f in failed:
            print(f"    {f['name']}({f['ticker']}) {f['year']}: {f['error'][:60]}")

    # 保存下载报告
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_tasks": total,
        "new_downloaded": success,
        "skipped_cached": skipped,
        "failed": len(failed),
        "failed_details": failed,
        "cache_files": len(list(CACHE_DIR.glob("*_????.csv"))),
        "distress_count": len(DISTRESS_SAMPLES),
        "control_count": len(CONTROL_SAMPLES),
    }
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  报告已保存: {REPORT_FILE}")


if __name__ == "__main__":
    main()
