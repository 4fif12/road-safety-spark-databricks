# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Analysis and charts (gold)
# MAGIC
# MAGIC The questions I want to answer for the company (a UK motor insurer):
# MAGIC 1. Is the number of serious crashes going down over the years?
# MAGIC 2. When do crashes happen, and are night crashes worse?
# MAGIC 3. Which roads and conditions make a crash more likely to be fatal?
# MAGIC 4. Who gets hurt worst (which road users), and what about young drivers?
# MAGIC 5. Are bank holidays more dangerous than normal days?
# MAGIC
# MAGIC KSI = killed or seriously injured, the measure the DfT uses itself. The answers are saved as tables in `b142.project`
# MAGIC with `CREATE OR REPLACE TABLE`, like in the week 6 lab.

# COMMAND ----------

import matplotlib.pyplot as plt

base = "/Volumes/b142/project/datasets"
charts = base + "/charts"
dbutils.fs.mkdirs(charts)

spark.read.parquet(base + "/silver/collisions").createOrReplaceTempView("collisions")
spark.read.parquet(base + "/silver/vehicles").createOrReplaceTempView("vehicles")
spark.read.parquet(base + "/silver/casualties").createOrReplaceTempView("casualties")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Trend per year

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.yearly_summary AS
# MAGIC SELECT collision_year AS year,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        SUM(number_of_casualties) AS casualties,
# MAGIC        SUM(fatal) AS fatal_collisions,
# MAGIC        SUM(ksi) AS ksi_collisions,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM collisions
# MAGIC GROUP BY collision_year

# COMMAND ----------

yearly = spark.sql("SELECT * FROM b142.project.yearly_summary ORDER BY year")
display(yearly)

pdf = yearly.toPandas()
plt.figure(figsize=(7, 4))
plt.bar(pdf["year"].astype(str), pdf["ksi_pct"], color="#c0392b")
plt.title("Share of collisions that were fatal or serious")
plt.xlabel("year")
plt.ylabel("% fatal or serious (KSI)")
plt.tight_layout()
plt.savefig(charts + "/1_yearly.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The number of collisions is flat (about 101k to 106k a year) but the share that are fatal or serious goes up every year.
# MAGIC Before believing that, there's a catch in the data: police forces have been moving to an injury-based reporting system (CRASH),
# MAGIC which puts more injuries into "serious". The DfT adds a column with an adjusted probability of each collision being serious, to correct for this.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT collision_year AS year,
# MAGIC        ROUND(100 * AVG(collision_injury_based), 1) AS pct_injury_based_reporting,
# MAGIC        SUM(ksi) - SUM(fatal) AS serious_recorded,
# MAGIC        ROUND(SUM(collision_adjusted_severity_serious), 0) AS serious_adjusted,
# MAGIC        ROUND(100 * (SUM(fatal) + SUM(collision_adjusted_severity_serious)) / COUNT(*), 1) AS ksi_pct_adjusted
# MAGIC FROM collisions
# MAGIC GROUP BY collision_year
# MAGIC ORDER BY year

# COMMAND ----------

# MAGIC %md
# MAGIC Injury-based reporting went from about half of collisions in 2021 to most of them in 2025, so part of the rise is just how it's recorded.
# MAGIC But the adjusted KSI share still goes up (23.9% to 26.8%), so it isn't only the reporting change.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. When do crashes happen?

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.risk_by_hour AS
# MAGIC SELECT hour,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        ROUND(1000 * AVG(fatal), 1) AS fatal_per_1000
# MAGIC FROM collisions
# MAGIC WHERE hour IS NOT NULL
# MAGIC GROUP BY hour

# COMMAND ----------

by_hour = spark.sql("SELECT * FROM b142.project.risk_by_hour ORDER BY hour")
display(by_hour)

pdf = by_hour.toPandas()
plt.figure(figsize=(8, 4))
plt.bar(pdf["hour"], pdf["collisions"], color="#9db4c0")
plt.title("Collisions by hour of the day, 2021-2025")
plt.xlabel("hour of day")
plt.ylabel("collisions")
plt.tight_layout()
plt.savefig(charts + "/2_collisions_by_hour.png", dpi=150)
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(pdf["hour"], pdf["fatal_per_1000"], color="#c0392b", marker="o")
plt.title("Fatal collisions per 1,000 by hour of the day")
plt.xlabel("hour of day")
plt.ylabel("fatal per 1,000 collisions")
plt.tight_layout()
plt.savefig(charts + "/3_fatal_rate_by_hour.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The busiest hour is 17:00 (school run and commute), but a crash at 4am is about 5 times more likely to be fatal than one at 8am
# MAGIC (41 vs 8 per 1,000). Less traffic at night means higher speeds, plus tiredness and drink driving.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Road type and conditions
# MAGIC Groups with fewer than 500 collisions are taken out after the query, because a rate from a few crashes isn't reliable.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.risk_by_speed_limit AS
# MAGIC SELECT speed_limit, area,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        ROUND(1000 * AVG(fatal), 1) AS fatal_per_1000,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM collisions
# MAGIC WHERE speed_limit IS NOT NULL AND area IS NOT NULL
# MAGIC GROUP BY speed_limit, area

# COMMAND ----------

by_speed = spark.sql("SELECT * FROM b142.project.risk_by_speed_limit ORDER BY speed_limit, area").filter("collisions > 500")
display(by_speed)

pdf = by_speed.toPandas()
labels = pdf["speed_limit"].astype(str) + " " + pdf["area"]
plt.figure(figsize=(9, 4))
plt.bar(labels, pdf["fatal_per_1000"], color="#c0392b")
plt.title("Fatal collisions per 1,000 by speed limit (mph) and area")
plt.ylabel("fatal per 1,000 collisions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(charts + "/4_speed_limit.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.risk_by_light AS
# MAGIC SELECT light,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        ROUND(1000 * AVG(fatal), 1) AS fatal_per_1000,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM collisions
# MAGIC WHERE light IS NOT NULL
# MAGIC GROUP BY light

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.risk_by_light ORDER BY fatal_per_1000 DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT weather,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        ROUND(1000 * AVG(fatal), 1) AS fatal_per_1000
# MAGIC FROM collisions
# MAGIC WHERE weather IS NOT NULL
# MAGIC GROUP BY weather
# MAGIC ORDER BY collisions DESC

# COMMAND ----------

# MAGIC %md
# MAGIC Rural 60 mph roads are the worst: 39 fatal crashes per 1,000 against 4 per 1,000 on urban 20 mph roads.
# MAGIC Unlit roads at night are 4 times worse than daylight (48 vs 12 per 1,000). Rain is about the same as fine weather, probably because people slow down,
# MAGIC but fog and high winds are a lot worse.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Road users and young drivers

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.risk_by_road_user AS
# MAGIC SELECT road_user,
# MAGIC        COUNT(*) AS casualties,
# MAGIC        SUM(killed) AS killed,
# MAGIC        ROUND(100 * AVG(casualty_ksi), 1) AS ksi_pct
# MAGIC FROM casualties
# MAGIC GROUP BY road_user

# COMMAND ----------

by_road_user = spark.sql("SELECT * FROM b142.project.risk_by_road_user ORDER BY ksi_pct").filter("casualties > 1000")
display(by_road_user)

pdf = by_road_user.toPandas()
plt.figure(figsize=(8, 4))
plt.barh(pdf["road_user"], pdf["ksi_pct"], color="#c0392b")
plt.title("How badly each type of road user gets hurt")
plt.xlabel("% of casualties killed or seriously injured")
plt.tight_layout()
plt.savefig(charts + "/5_road_users.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC About a third of injured motorcyclists (34%) and pedestrians (31%) are killed or seriously injured, compared with 15% of people in cars.
# MAGIC E-scooter riders (31%) are already close to motorcyclists.

# COMMAND ----------

# MAGIC %md
# MAGIC For the drivers I use `age_band_of_driver` from the data. Bands 1 to 3 are children (0 to 15), so the query starts at band 4 (16-20).

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.night_driving_by_age AS
# MAGIC SELECT age_band_of_driver,
# MAGIC        COUNT(*) AS drivers_in_collisions,
# MAGIC        ROUND(100 * AVG(night), 1) AS night_pct,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM vehicles
# MAGIC WHERE vehicle_group IN ('Car', 'Van', 'Taxi') AND age_band_of_driver >= 4
# MAGIC GROUP BY age_band_of_driver

# COMMAND ----------

night_drivers = spark.sql("SELECT * FROM b142.project.night_driving_by_age ORDER BY age_band_of_driver")
display(night_drivers)

pdf = night_drivers.toPandas()
age_labels = ["16-20", "21-25", "26-35", "36-45", "46-55", "56-65", "66-75", "75+"]
plt.figure(figsize=(8, 4))
plt.bar(age_labels, pdf["night_pct"], color="#c0392b")
plt.title("Young drivers crash at night a lot more")
plt.xlabel("car / van / taxi driver age")
plt.ylabel("% of their collisions between 22:00 and 05:00")
plt.tight_layout()
plt.savefig(charts + "/6_night_by_age.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC 20% of crashes involving a 16-20 year old driver happen between 22:00 and 05:00, compared with 2% for drivers over 75.
# MAGIC Older drivers have the opposite problem: fewer night crashes but a higher KSI share (30% for 75+), probably because they're more fragile.
# MAGIC This only shows when and how badly each age group crashes. It isn't a crash rate per driver, because I don't have how many people of each age drive or how far.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5. Bank holidays vs normal days
# MAGIC First I count the collisions on each day and save that as a view, then I average the days. Only England and Wales, so all the days
# MAGIC use the same holiday list. Bank holidays are compared with weekends too, since a bank holiday is more like a weekend than a work day.

# COMMAND ----------

spark.sql("""
    SELECT date, day_type, COUNT(*) AS collisions, SUM(ksi) AS ksi
    FROM collisions
    WHERE division = 'england-and-wales'
    GROUP BY date, day_type
""").createOrReplaceTempView("per_day")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.bank_holiday_effect AS
# MAGIC SELECT day_type,
# MAGIC        COUNT(*) AS days,
# MAGIC        ROUND(AVG(collisions), 1) AS avg_collisions_per_day,
# MAGIC        ROUND(100 * SUM(ksi) / SUM(collisions), 1) AS ksi_pct
# MAGIC FROM per_day
# MAGIC GROUP BY day_type

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.bank_holiday_effect ORDER BY avg_collisions_per_day DESC

# COMMAND ----------

# MAGIC %md
# MAGIC Bank holidays have fewer crashes per day than both weekdays and weekends (187 vs 287 and 236), but when they happen they're as bad
# MAGIC as weekend crashes (25.5% KSI vs 22.6% on weekdays). So bank holidays behave like a quiet Sunday, not like the "dangerous" days people talk about.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6. Collisions over time

# COMMAND ----------

monthly = spark.sql("""
    SELECT collision_year, month, COUNT(*) AS collisions
    FROM collisions
    GROUP BY collision_year, month
    ORDER BY collision_year, month
""")

pdf = monthly.toPandas()
plt.figure(figsize=(10, 4))
plt.plot(range(len(pdf)), pdf["collisions"], color="#c0392b", marker="o")
plt.xticks(range(0, len(pdf), 12), ["2021", "2022", "2023", "2024", "2025"])
plt.title("Collisions per month, 2021-2025")
plt.ylabel("collisions")
plt.tight_layout()
plt.savefig(charts + "/7_monthly_trend.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT month, ROUND(COUNT(*) / COUNT(DISTINCT date), 1) AS collisions_per_day
# MAGIC FROM collisions
# MAGIC GROUP BY month
# MAGIC ORDER BY month

# COMMAND ----------

# MAGIC %md
# MAGIC The start of 2021 is much lower because of the third national lockdown, which lasted until March 2021. After that the lowest month
# MAGIC every year is February, but February is also the shortest month, so the table divides by the number of days. Per day, November has the most
# MAGIC collisions (about 312), right after the clocks go back and the evening rush hour is in the dark. January and February are still the quietest (about 250 to 257 a day).

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN b142.project
