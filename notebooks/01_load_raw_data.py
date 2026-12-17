# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Load the raw data (bronze)
# MAGIC
# MAGIC Data: Department for Transport road safety data (STATS19) for 2021 to 2025, and the GOV.UK bank holidays JSON.
# MAGIC
# MAGIC Databricks Free Edition can't connect to gov.uk, so I downloaded the files on my laptop and uploaded them into the
# MAGIC `b142.project.datasets` volume (same way as the week 6 labs). The csv files are gzipped because it made the upload a lot smaller (255 MB down to 54 MB).
# MAGIC
# MAGIC This notebook reads everything as it is and saves a parquet copy, so the later notebooks don't need to read the csv files again.

# COMMAND ----------

from pyspark.sql import functions as F
import time

base = "/Volumes/b142/project/datasets"
raw = base + "/raw"

display(dbutils.fs.ls(raw))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Collisions, vehicles and casualties
# MAGIC There is one file per year for each table (5 years x 3 tables = 15 files). A wildcard path reads all 5 years of a table in one go,
# MAGIC and Spark can read .gz files directly. I also keep the file name each row came from, which is useful for checking the load.

# COMMAND ----------

def read_table(name):
    df = spark.read.format("csv") \
        .option("header", "true") \
        .option("inferSchema", "true") \
        .load(f"{raw}/{name}-*.csv.gz")
    return df.withColumn("source_file", F.col("_metadata.file_name")) \
             .withColumn("loaded_at", F.current_timestamp())

collisions_raw = read_table("collision")
vehicles_raw = read_table("vehicle")
casualties_raw = read_table("casualty")

for name, df in [("collisions", collisions_raw), ("vehicles", vehicles_raw), ("casualties", casualties_raw)]:
    print(name, "- rows:", df.count(), "columns:", len(df.columns))

# COMMAND ----------

display(collisions_raw.groupBy("source_file").count().orderBy("source_file"))

# COMMAND ----------

collisions_raw.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Bank holidays (JSON)
# MAGIC This file is semi-structured. Each country is a field, and inside it there is a list of events (title, date, notes, bunting).
# MAGIC `multiLine` is needed because the whole file is one JSON object, not one object per line.

# COMMAND ----------

bh_raw = spark.read.option("multiLine", "true").json(f"{raw}/bank-holidays.json")
bh_raw.printSchema()

# COMMAND ----------

bank_holidays = None
for country in bh_raw.columns:
    part = bh_raw.select(F.lit(country).alias("division"),
                         F.explode(F.col(f"`{country}`.events")).alias("event"))
    bank_holidays = part if bank_holidays is None else bank_holidays.unionByName(part)

bank_holidays = bank_holidays.select(
    "division",
    F.to_date("event.date").alias("date"),
    F.col("event.title").alias("holiday"))

print("Bank holidays:", bank_holidays.count())
display(bank_holidays.orderBy("date"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Save as parquet (bronze layer)

# COMMAND ----------

start = time.time()
collisions_raw.write.mode("overwrite").parquet(f"{base}/bronze/collisions")
vehicles_raw.write.mode("overwrite").parquet(f"{base}/bronze/vehicles")
casualties_raw.write.mode("overwrite").parquet(f"{base}/bronze/casualties")
bank_holidays.write.mode("overwrite").parquet(f"{base}/bronze/bank_holidays")
print("bronze saved in", round(time.time() - start, 1), "seconds")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quick check: csv vs parquet
# MAGIC Same query on both formats (count collisions per year) and the size of the files.

# COMMAND ----------

def size_mb(path, starts_with=""):
    return round(sum(f.size for f in dbutils.fs.ls(path) if f.name.startswith(starts_with)) / 1024 / 1024, 1)

t = time.time()
spark.read.format("csv").option("header", "true").load(f"{raw}/collision-*.csv.gz") \
    .groupBy("collision_year").count().collect()
csv_time = time.time() - t

t = time.time()
spark.read.parquet(f"{base}/bronze/collisions").groupBy("collision_year").count().collect()
parquet_time = time.time() - t

print("csv.gz :", round(csv_time, 2), "s,", size_mb(raw, "collision"), "MB")
print("parquet:", round(parquet_time, 2), "s,", size_mb(f"{base}/bronze/collisions"), "MB")
