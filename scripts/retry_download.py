import sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from data.loader import CACHE_DIR, _load_from_akshare

SAMPLE_FILE = PROJECT_ROOT / 'datasets' / 'research_sample_v2.csv'
DELAY_SECONDS = 6

sample = pd.read_csv(SAMPLE_FILE)
sample['ticker_str'] = sample['ticker'].astype(str).str.zfill(6)

existing = set()
for f in CACHE_DIR.glob('*_????.csv'):
    parts = f.stem.split('_')
    if len(parts) == 2:
        existing.add(f"{parts[0]}_{parts[1]}")

tasks = []
for _, row in sample.iterrows():
    t = row['ticker_str']
    years = row['data_years']
    if isinstance(years, str):
        years = eval(years)
    for year in years:
        key = f"{t}_{year}"
        if key not in existing:
            tasks.append((t, row['name'], int(year)))

print(f"重试任务: {len(tasks)} 条", flush=True)
print(f"间隔: {DELAY_SECONDS} 秒", flush=True)

success = 0
failed = 0
for i, (ticker, name, year) in enumerate(tasks):
    try:
        data = _load_from_akshare(ticker, year)
        if data and len(data) > 5:
            success += 1
        else:
            failed += 1
    except:
        failed += 1
    time.sleep(DELAY_SECONDS)
    if (i + 1) % 50 == 0:
        print(f"  [{i+1}/{len(tasks)}] 成功 {success} 失败 {failed}", flush=True)

print(f"\n完成: 成功 {success}, 失败 {failed}", flush=True)
print(f"缓存总数: {len(list(CACHE_DIR.glob('*_????.csv')))}", flush=True)
