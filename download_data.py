import gzip
import os
import shutil
import urllib.request

out = "data/raw"
os.makedirs(out, exist_ok=True)

dft = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-{}-{}.csv"

for table in ["collision", "vehicle", "casualty"]:
    for year in range(2021, 2026):
        path = f"{out}/{table}-{year}.csv.gz"
        if os.path.exists(path):
            print("already downloaded:", path)
            continue
        print("downloading", table, year)
        with urllib.request.urlopen(dft.format(table, year)) as response, gzip.open(path, "wb") as f:
            shutil.copyfileobj(response, f)

urllib.request.urlretrieve("https://www.gov.uk/bank-holidays.json", f"{out}/bank-holidays.json")

for name in sorted(os.listdir(out)):
    print(name, round(os.path.getsize(f"{out}/{name}") / 1024 / 1024, 1), "MB")
