# Road safety in Great Britain: a Spark pipeline on Databricks

Data Integration individual project. A small ETL pipeline in PySpark / Spark SQL that loads five years of the
Department for Transport road safety data (STATS19, 2021 to 2025), joins it with the GOV.UK bank holidays JSON,
cleans it, saves it as Parquet and then answers a few questions with Spark SQL:

- is the share of fatal or serious crashes going down?
- when do crashes happen, and are night crashes worse?
- which roads and conditions make a crash more likely to be fatal?
- which road users get hurt worst, and how do young drivers compare?
- are bank holidays more dangerous than normal days?
- which months and which days of the week are worst?
- are wet or icy roads worse, and which types of road are the most dangerous?
- are crashes with one vehicle worse than crashes between vehicles?
- do older cars end up in worse crashes?
- are e-scooter casualties going up?
- do male and female drivers crash differently, and which ages get hurt worst?
- is Scotland different from England and Wales?

The report (PDF) and the video demo link are submitted on Canvas.

## Data

| File | Source | Rows (2021-2025) |
|---|---|---|
| collisions, 5 yearly csv files | https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2021.csv (change the year) | 513,801 |
| vehicles, 5 yearly csv files | https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-vehicle-2021.csv | 937,265 |
| casualties, 5 yearly csv files | https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-casualty-2021.csv | 652,821 |
| bank holidays (JSON) | https://www.gov.uk/bank-holidays.json | |

Dataset page: https://www.data.gov.uk/dataset/cb7ae6f0-4be6-4935-9277-47e5ce24a11f/road-accidents-safety-data
(it now points to https://www.gov.uk/government/statistical-data-sets/road-safety-open-data).
The code meanings (1 = Fatal etc.) come from the DfT open data guide (2025 version) on that page.

The data isn't in this repo because it's about 255 MB. `download_data.py` gets it.

## How to run it

I used Databricks Free Edition (serverless compute, Spark 4).

1. On your own computer: `python download_data.py`. This saves the 15 csv files (gzipped) and the JSON into `data/raw`.
   Databricks Free Edition can't download from gov.uk itself, that's why this step is outside Databricks.
2. In Databricks create a schema and a volume (I used catalog `b142`, schema `project`, volume `datasets`):
   ```sql
   CREATE SCHEMA IF NOT EXISTS b142.project;
   CREATE VOLUME IF NOT EXISTS b142.project.datasets;
   ```
3. Catalog > b142 > project > datasets, make a folder `raw` and upload the 16 files from `data/raw` into it.
4. Import `B142- Project.dbc` into your workspace (Workspace > Import). It has all three notebooks, with the outputs from my last run already saved in them. The same notebooks are in `notebooks/` as .py files so they can be read on GitHub. Run them in order:

| Notebook | What it does | Output |
|---|---|---|
| `01_load_raw_data` | reads the 15 csv.gz files with wildcards and the nested bank holiday JSON | bronze parquet |
| `02_clean_and_integrate` | -1 / 99 codes to null, labels for codes, bank holiday join, vehicles and casualties joined to their collision | silver parquet |
| `03_analysis` | Spark SQL questions, `CREATE OR REPLACE TABLE` for the answers, charts | 16 gold tables in `b142.project`, charts in `datasets/charts` |

If you use a different catalog or volume, change `base` at the top of each notebook.

## Folder layout

```
B142- Project.dbc   Databricks archive of the three notebooks, with outputs
notebooks/          the three Databricks notebooks as .py source files (same code as the .dbc)
report/figures/     the charts made by 03_analysis
download_data.py    downloads the raw files
```

## Main results

- Collisions are flat at about 101k-106k a year, but the share that are fatal or serious went from 22.5% (2021) to 26.2% (2025).
  Part of that is a change in how police record injuries, but the DfT's adjusted figures still go up (23.9% to 26.8%).
- A crash at 4am is about 5 times as likely to be fatal as one at 8am (41 vs 8 per 1,000).
- Rural 60 mph roads have the highest fatal rate (39 per 1,000 collisions), urban 20 mph roads the lowest (4 per 1,000).
- 34% of injured motorcyclists and 31% of injured pedestrians are killed or seriously injured, against 15% of people in cars.
- 20% of crashes with a 16-20 year old driver are between 22:00 and 05:00, against 2% for drivers over 75.
- Bank holidays have fewer crashes per day than normal weekdays (187 vs 287), but they are as severe as weekend crashes.
- Sunday has the fewest crashes but the worst ones (19.5 fatal per 1,000 against 12.5 on a Tuesday).
- Single-vehicle crashes are a lot worse than two-vehicle ones (31.9% vs 20.4% KSI), and the age of the car hardly matters.

## Limitations

STATS19 only has injury collisions that the police were told about, and there is no traffic volume in it,
so everything here is "per collision", not "per mile driven".
