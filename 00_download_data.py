"""Step 1: Download the raw data files into data/raw/ (skips files that already exist).

Usage: python 00_download_data.py [output_folder]
"""
import os
import sys
import time

import requests

OUT = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "F-F_Research_Data_5_Factors_2x3_CSV.zip": FRENCH + "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "49_Industry_Portfolios_CSV.zip": FRENCH + "49_Industry_Portfolios_CSV.zip",
    # Official 3-factor file, used only as a robustness check in 05_factor_models.py
    "F-F_Research_Data_Factors_CSV.zip": FRENCH + "F-F_Research_Data_Factors_CSV.zip",
    "USREC.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC",
}

os.makedirs(OUT, exist_ok=True)
for name, url in FILES.items():
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        print(f"exists, skipped: {path}")
        continue
    for attempt in range(1, 4):                 # FRED sometimes drops the first request
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            print(f"attempt {attempt} failed for {url}: {e}")
            if attempt == 3:
                sys.exit(f"Download failed: {url}")
            time.sleep(5)
    with open(path, "wb") as f:
        f.write(r.content)
    print(f"downloaded: {path} ({len(r.content):,} bytes)")
