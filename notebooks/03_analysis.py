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
# MAGIC KSI = killed or seriously injured, the measure the DfT uses itself.

# COMMAND ----------

import matplotlib.pyplot as plt

base = "/Volumes/b142/project/datasets"
charts = base + "/charts"
dbutils.fs.mkdirs(charts)

spark.read.parquet(f"{base}/silver/collisions").createOrReplaceTempView("collisions")
spark.read.parquet(f"{base}/silver/vehicles").createOrReplaceTempView("vehicles")
spark.read.parquet(f"{base}/silver/casualties").createOrReplaceTempView("casualties")

def save_table(df, name):
    df.write.mode("overwrite").saveAsTable(f"b142.project.{name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Trend per year

# COMMAND ----------

yearly = spark.sql("""
    SELECT collision_year AS year,
           COUNT(*) AS collisions,
           SUM(number_of_casualties) AS casualties,
           SUM(CASE WHEN severity = 'Fatal' THEN 1 ELSE 0 END) AS fatal_collisions,
           SUM(CASE WHEN severity IN ('Fatal', 'Serious') THEN 1 ELSE 0 END) AS ksi_collisions,
           ROUND(100 * AVG(CASE WHEN severity IN ('Fatal', 'Serious') THEN 1 ELSE 0 END), 1) AS ksi_pct
    FROM collisions
    GROUP BY collision_year
    ORDER BY year
""")
display(yearly)
save_table(yearly, "yearly_summary")

# COMMAND ----------

pdf = yearly.toPandas()
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(pdf["year"].astype(str), pdf["collisions"], color="#9db4c0", label="all collisions")
ax.bar(pdf["year"].astype(str), pdf["ksi_collisions"], color="#c0392b", label="fatal or serious")
for i, row in pdf.iterrows():
    ax.text(i, row["ksi_collisions"] + 1500, f"{row['ksi_pct']}%", ha="center", fontsize=9)
ax.set_title("Reported collisions per year (GB)")
ax.set_ylabel("collisions")
ax.legend()
plt.tight_layout()
plt.savefig(f"{charts}/1_yearly.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The number of collisions is flat (about 101k to 106k a year) but the share that are fatal or serious goes up every year.
# MAGIC Before believing that, there's a catch in the data: police forces have been moving to an injury-based reporting system (CRASH),
# MAGIC which puts more injuries into "serious". The DfT adds a column with an adjusted probability of each collision being serious, to correct for this.

# COMMAND ----------

display(spark.sql("""
    SELECT collision_year AS year,
           ROUND(100 * AVG(collision_injury_based), 1) AS pct_injury_based_reporting,
           SUM(CASE WHEN severity = 'Serious' THEN 1 ELSE 0 END) AS serious_recorded,
           ROUND(SUM(collision_adjusted_severity_serious), 0) AS serious_adjusted,
           ROUND(100 * (SUM(CASE WHEN severity = 'Fatal' THEN 1 ELSE 0 END)
                        + SUM(collision_adjusted_severity_serious)) / COUNT(*), 1) AS ksi_pct_adjusted
    FROM collisions
    GROUP BY collision_year
    ORDER BY year
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC Injury-based reporting went from about half of collisions in 2021 to most of them in 2025, so part of the rise is just how it's recorded.
# MAGIC But the adjusted KSI share still goes up (23.9% to 26.8%), so it isn't only the reporting change.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. When do crashes happen?

# COMMAND ----------

by_hour_day = spark.sql("""
    SELECT day_of_week, day_name, hour, COUNT(*) AS collisions
    FROM collisions
    WHERE hour IS NOT NULL
    GROUP BY day_of_week, day_name, hour
""")

heat = by_hour_day.toPandas().pivot(index="day_name", columns="hour", values="collisions")
heat = heat.reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])

fig, ax = plt.subplots(figsize=(11, 3.8))
im = ax.imshow(heat, aspect="auto", cmap="Reds")
ax.set_yticks(range(7))
ax.set_yticklabels(heat.index)
ax.set_xticks(range(24))
ax.set_xlabel("hour of day")
ax.set_title("Collisions by hour and day of week, 2021-2025")
plt.colorbar(im, ax=ax, label="collisions")
plt.tight_layout()
plt.savefig(f"{charts}/2_hour_day_heatmap.png", dpi=150)
plt.show()

# COMMAND ----------

by_hour = spark.sql("""
    SELECT hour,
           COUNT(*) AS collisions,
           ROUND(1000 * AVG(CASE WHEN severity = 'Fatal' THEN 1 ELSE 0 END), 1) AS fatal_per_1000
    FROM collisions
    WHERE hour IS NOT NULL
    GROUP BY hour
    ORDER BY hour
""")
display(by_hour)
save_table(by_hour, "risk_by_hour")

pdf = by_hour.toPandas()
fig, ax1 = plt.subplots(figsize=(9, 4))
ax1.bar(pdf["hour"], pdf["collisions"], color="#9db4c0")
ax1.set_xlabel("hour of day")
ax1.set_ylabel("collisions (bars)")
ax2 = ax1.twinx()
ax2.plot(pdf["hour"], pdf["fatal_per_1000"], color="#c0392b", marker="o")
ax2.set_ylabel("fatal collisions per 1,000 (line)")
ax1.set_title("Night crashes are rarer but far more likely to be fatal")
plt.tight_layout()
plt.savefig(f"{charts}/3_fatal_rate_by_hour.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The busiest hour is 17:00 (school run and commute), but a crash at 4am is about 5 times more likely to be fatal than one at 8am
# MAGIC (41 vs 8 per 1,000). Less traffic at night means higher speeds, plus tiredness and drink driving.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Road type and conditions

# COMMAND ----------

by_speed = spark.sql("""
    SELECT speed_limit, area,
           COUNT(*) AS collisions,
           ROUND(1000 * AVG(CASE WHEN severity = 'Fatal' THEN 1 ELSE 0 END), 1) AS fatal_per_1000,
           ROUND(100 * AVG(CASE WHEN severity IN ('Fatal', 'Serious') THEN 1 ELSE 0 END), 1) AS ksi_pct
    FROM collisions
    WHERE speed_limit IS NOT NULL AND area IN ('Urban', 'Rural')
    GROUP BY speed_limit, area
    HAVING COUNT(*) > 500
    ORDER BY speed_limit, area
""")
display(by_speed)
save_table(by_speed, "risk_by_speed_limit")

pdf = by_speed.toPandas().pivot(index="speed_limit", columns="area", values="fatal_per_1000")
pdf.plot(kind="bar", figsize=(8, 4), color={"Urban": "#9db4c0", "Rural": "#c0392b"}, rot=0)
plt.title("Fatal collisions per 1,000 by speed limit")
plt.xlabel("speed limit (mph)")
plt.ylabel("fatal per 1,000 collisions")
plt.tight_layout()
plt.savefig(f"{charts}/4_speed_limit.png", dpi=150)
plt.show()

# COMMAND ----------

by_light = spark.sql("""
    SELECT light,
           COUNT(*) AS collisions,
           ROUND(1000 * AVG(CASE WHEN severity = 'Fatal' THEN 1 ELSE 0 END), 1) AS fatal_per_1000,
           ROUND(100 * AVG(CASE WHEN severity IN ('Fatal', 'Serious') THEN 1 ELSE 0 END), 1) AS ksi_pct
    FROM collisions
    WHERE light IS NOT NULL
    GROUP BY light
    ORDER BY fatal_per_1000 DESC
""")
display(by_light)
save_table(by_light, "risk_by_light")

# COMMAND ----------

# MAGIC %md
# MAGIC Rural 60 mph roads are the worst: 39 fatal crashes per 1,000 against 4 per 1,000 on urban 20 mph roads.
# MAGIC Unlit roads at night are 4 times worse than daylight (48 vs 12 per 1,000).

# COMMAND ----------

by_surface = spark.sql("""
    SELECT road_surface,
           COUNT(*) AS collisions,
           ROUND(1000 * AVG(CASE WHEN severity = 'Fatal' THEN 1 ELSE 0 END), 1) AS fatal_per_1000
    FROM collisions
    WHERE road_surface IS NOT NULL
    GROUP BY road_surface
    ORDER BY collisions DESC
""")
display(by_surface)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Road users and young drivers

# COMMAND ----------

by_road_user = spark.sql("""
    SELECT CASE WHEN casualty_class = 3 THEN 'Pedestrian' ELSE vehicle_group END AS road_user,
           COUNT(*) AS casualties,
           SUM(CASE WHEN casualty_severity = 1 THEN 1 ELSE 0 END) AS killed,
           ROUND(100 * AVG(CASE WHEN casualty_severity IN (1, 2) THEN 1 ELSE 0 END), 1) AS ksi_pct
    FROM casualties
    GROUP BY 1
    HAVING COUNT(*) > 1000
    ORDER BY ksi_pct DESC
""")
display(by_road_user)
save_table(by_road_user, "risk_by_road_user")

pdf = by_road_user.toPandas().sort_values("ksi_pct")
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(pdf["road_user"], pdf["ksi_pct"], color="#c0392b")
ax.set_xlabel("% of casualties killed or seriously injured")
ax.set_title("How badly each type of road user gets hurt")
plt.tight_layout()
plt.savefig(f"{charts}/5_road_users.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC About a third of injured motorcyclists (34%) and pedestrians (31%) are killed or seriously injured, compared with 15% of people in cars.
# MAGIC E-scooter riders (31%) are already close to motorcyclists.

# COMMAND ----------

night_drivers = spark.sql("""
    SELECT driver_age_band,
           COUNT(*) AS drivers_in_collisions,
           ROUND(100 * AVG(CASE WHEN hour >= 22 OR hour < 5 THEN 1 ELSE 0 END), 1) AS night_pct,
           ROUND(100 * AVG(CASE WHEN severity IN ('Fatal', 'Serious') THEN 1 ELSE 0 END), 1) AS ksi_pct
    FROM vehicles
    WHERE vehicle_group IN ('Car', 'Van', 'Taxi') AND driver_age_band IS NOT NULL
          AND driver_age_band NOT IN ('0-5', '6-10', '11-15')
    GROUP BY driver_age_band
""").toPandas()

order = ["16-20", "21-25", "26-35", "36-45", "46-55", "56-65", "66-75", "75+"]
night_drivers = night_drivers.set_index("driver_age_band").reindex(order).reset_index()
display(night_drivers)
save_table(spark.createDataFrame(night_drivers), "night_driving_by_age")

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(night_drivers["driver_age_band"], night_drivers["night_pct"], color="#c0392b")
ax.set_xlabel("car / van / taxi driver age")
ax.set_ylabel("% of their collisions between 22:00 and 05:00")
ax.set_title("Young drivers crash at night a lot more")
plt.tight_layout()
plt.savefig(f"{charts}/6_night_by_age.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC 20% of crashes involving a 16-20 year old driver happen between 22:00 and 05:00, compared with 2% for drivers over 75.
# MAGIC Older drivers have the opposite problem: fewer night crashes but a higher KSI share (30% for 75+), probably because they're more fragile.
# MAGIC This only shows when and how badly each age group crashes. It isn't a crash rate per driver, because I don't have how many people of each age drive or how far.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5. Bank holidays vs normal days
# MAGIC Counting per day first, then averaging. Only England and Wales so all the days use the same holiday list.
# MAGIC Bank holidays are compared with weekends too, since a bank holiday is more like a weekend than a work day.

# COMMAND ----------

day_types = spark.sql("""
    WITH per_day AS (
        SELECT date,
               CASE WHEN is_bank_holiday THEN 'Bank holiday'
                    WHEN day_name IN ('Sat', 'Sun') THEN 'Weekend'
                    ELSE 'Normal weekday' END AS day_type,
               COUNT(*) AS collisions,
               SUM(CASE WHEN severity IN ('Fatal', 'Serious') THEN 1 ELSE 0 END) AS ksi
        FROM collisions
        WHERE division = 'england-and-wales'
        GROUP BY 1, 2
    )
    SELECT day_type,
           COUNT(*) AS days,
           ROUND(AVG(collisions), 1) AS avg_collisions_per_day,
           ROUND(100 * SUM(ksi) / SUM(collisions), 1) AS ksi_pct
    FROM per_day
    GROUP BY day_type
    ORDER BY avg_collisions_per_day DESC
""")
display(day_types)
save_table(day_types, "bank_holiday_effect")

# COMMAND ----------

# MAGIC %md
# MAGIC Bank holidays have fewer crashes per day than both weekdays and weekends (187 vs 287 and 236), but when they happen they're as bad
# MAGIC as weekend crashes (25.5% KSI vs 22.6% on weekdays). So bank holidays behave like a quiet Sunday, not like the "dangerous" days people talk about.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6. Collisions over time (28 day rolling average)
# MAGIC A 28 day rolling average of the daily counts smooths out the weekday / weekend pattern so the seasons show.

# COMMAND ----------

daily = spark.sql("SELECT date, COUNT(*) AS collisions FROM collisions GROUP BY date ORDER BY date").toPandas()
daily["rolling_28d"] = daily["collisions"].rolling(28).mean()

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(daily["date"], daily["collisions"], color="#d5dde2", linewidth=0.6, label="daily")
ax.plot(daily["date"], daily["rolling_28d"], color="#c0392b", linewidth=2, label="28 day average")
ax.set_ylabel("collisions per day")
ax.set_title("Daily collisions, 2021-2025")
ax.legend()
plt.tight_layout()
plt.savefig(f"{charts}/7_daily_trend.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The start of 2021 is much lower (under 200 a day) because of the third national lockdown, which lasted until March 2021.
# MAGIC After that the average goes up and down with the seasons: it drops every Christmas and New Year, and the busy periods are summer and October/November.

# COMMAND ----------

display(spark.sql("""
    SELECT month, ROUND(COUNT(*) / COUNT(DISTINCT date), 1) AS collisions_per_day
    FROM collisions GROUP BY month ORDER BY month
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC November has the most collisions per day (about 312), right after the clocks go back and the evening rush hour is in the dark.
# MAGIC January and February are the quietest (about 250 to 257 a day).

# COMMAND ----------

# MAGIC %md
# MAGIC ### Partition check
# MAGIC Because silver is partitioned by year, filtering on one year should only read one folder.

# COMMAND ----------

import time
t = time.time()
spark.read.parquet(f"{base}/silver/collisions").filter("collision_year = 2025").count()
one_year = time.time() - t

t = time.time()
spark.read.parquet(f"{base}/silver/collisions").filter("hour = 17").count()
all_years = time.time() - t
print("filter on partition column:", round(one_year, 2), "s | filter on normal column:", round(all_years, 2), "s")

# COMMAND ----------

spark.read.parquet(f"{base}/silver/collisions").filter("collision_year = 2025").explain()

# COMMAND ----------

# MAGIC %md
# MAGIC The times are almost the same (about 1.2 to 1.3 s each time I ran it). The table is small (the bronze parquet was 29 MB and silver
# MAGIC has fewer columns), so most of the time is Spark starting the job, not reading files. The plan does show `PartitionFilters: [collision_year = 2025]`,
# MAGIC so it only opens the 2025 folder. With 20+ years of data this would start to matter.

# COMMAND ----------

spark.sql("SHOW TABLES IN b142.project").show()
