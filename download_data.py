"""Olist 데이터셋 다운로드 → data/"""
import shutil
from pathlib import Path

import kagglehub

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

src = Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce"))

for csv in sorted(src.glob("*.csv")):
    shutil.copy2(csv, DATA_DIR / csv.name)
    print(f"✓ {csv.name}  ({csv.stat().st_size / 1e6:.1f} MB)")

print(f"\n→ {DATA_DIR}")