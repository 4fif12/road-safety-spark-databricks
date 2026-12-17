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

from pyspark.sql.functions import col, explode, lit, to_date
import time

base = "/Volumes/b142/project/datasets"
raw = base + "/raw"

display(dbutils.fs.ls(raw))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Collisions, vehicles and casualties
# MAGIC There is one file per year for each table (5 years x 3 tables = 15 files). Like the `*.json` example in the labs, a wildcard path
# MAGIC reads all 5 years of a table in one go, and Spark can read the .gz files directly.

# COMMAND ----------

collisions_raw = spark.read.format("csv") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load(raw + "/collision-*.csv.gz")

vehicles_raw = spark.read.format("csv") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load(raw + "/vehicle-*.csv.gz")

casualties_raw = spark.read.format("csv") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load(raw + "/casualty-*.csv.gz")

print("collisions:", collisions_raw.count(), "rows,", len(collisions_raw.columns), "columns")
print("vehicles:", vehicles_raw.count(), "rows,", len(vehicles_raw.columns), "columns")
print("casualties:", casualties_raw.count(), "rows,", len(casualties_raw.columns), "columns")

# COMMAND ----------

display(collisions_raw.groupBy("collision_year").count().orderBy("collision_year"))

# COMMAND ----------

collisions_raw.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Bank holidays (JSON)
# MAGIC This file is semi-structured. Each country is a field, and inside it there is a list of events (title, date, notes, bunting).
# MAGIC `multiLine` is needed because the whole file is one JSON object, not one object per line.

# COMMAND ----------

bh_raw = spark.read.format("json") \
    .option("multiLine", "true") \
    .load(raw + "/bank-holidays.json")

bh_raw.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC `explode` turns each list of events into one row per bank holiday (same as the word count example in Mod 01).
# MAGIC England and Wales share one list and Scotland has its own. Northern Ireland isn't needed because the road data only covers Great Britain.
# MAGIC The two lists have the same columns, so `unionByName` stacks them. `england-and-wales` has dashes in it, so it needs backticks.

# COMMAND ----------

england_wales = bh_raw.select(explode(col("`england-and-wales`.events")).alias("event")) \
    .withColumn("division", lit("england-and-wales"))

scotland = bh_raw.select(explode(col("scotland.events")).alias("event")) \
    .withColumn("division", lit("scotland"))

bank_holidays = england_wales.unionByName(scotland).select(
    "division",
    to_date(col("event.date")).alias("date"),
    col("event.title").alias("holiday"))

print("bank holidays:", bank_holidays.count())
display(bank_holidays.orderBy("date"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Save as parquet (bronze layer)

# COMMAND ----------

start = time.time()
collisions_raw.write.mode("overwrite").parquet(base + "/bronze/collisions")
vehicles_raw.write.mode("overwrite").parquet(base + "/bronze/vehicles")
casualties_raw.write.mode("overwrite").parquet(base + "/bronze/casualties")
bank_holidays.write.mode("overwrite").parquet(base + "/bronze/bank_holidays")
print("bronze saved in", round(time.time() - start, 1), "seconds")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quick check: csv vs parquet
# MAGIC The same query (collisions per year) on both formats, and how big the files are.

# COMMAND ----------

start = time.time()
spark.read.format("csv").option("header", "true").load(raw + "/collision-*.csv.gz") \
    .groupBy("collision_year").count().collect()
print("csv:", round(time.time() - start, 2), "seconds")

start = time.time()
spark.read.parquet(base + "/bronze/collisions").groupBy("collision_year").count().collect()
print("parquet:", round(time.time() - start, 2), "seconds")

csv_mb = sum(f.size for f in dbutils.fs.ls(raw) if f.name.startswith("collision")) / 1024 / 1024
parquet_mb = sum(f.size for f in dbutils.fs.ls(base + "/bronze/collisions")) / 1024 / 1024
print("csv.gz:", round(csv_mb, 1), "MB  parquet:", round(parquet_mb, 1), "MB")
