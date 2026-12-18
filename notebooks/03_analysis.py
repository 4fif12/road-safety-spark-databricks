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
# MAGIC 6. Which months have the most crashes?
# MAGIC 7. Which day of the week is the worst?
# MAGIC 8. Are wet or icy roads worse?
# MAGIC 9. Which types of road are the most dangerous?
# MAGIC 10. Are crashes with one vehicle worse than crashes between vehicles?
# MAGIC 11. Do older cars end up in worse crashes?
# MAGIC 12. Are e-scooter casualties going up?
# MAGIC 13. Do male and female drivers crash differently?
# MAGIC 14. Which ages get hurt worst?
# MAGIC 15. Is Scotland different from England and Wales?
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
# MAGIC ### 6. Months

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

# MAGIC %md
# MAGIC ### 7. Day of the week
# MAGIC `day_of_week` goes from 1 = Sunday to 7 = Saturday.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.risk_by_weekday AS
# MAGIC SELECT day_of_week,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        ROUND(1000 * AVG(fatal), 1) AS fatal_per_1000,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM collisions
# MAGIC GROUP BY day_of_week

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.risk_by_weekday ORDER BY day_of_week

# COMMAND ----------

# MAGIC %md
# MAGIC Friday has the most crashes (85,311) and Sunday the fewest (57,781), but Sunday crashes are the worst: 19.5 fatal per 1,000 and 27.1% KSI,
# MAGIC against 12.5 and 22.9% on a Tuesday. Saturday is second worst. Probably the same thing as in question 2, less traffic and faster driving at the weekend.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 8. Road surface
# MAGIC The surface codes come from the DfT data guide (1 dry, 2 wet, 3 snow, 4 frost or ice, 5 flood).

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.risk_by_road_surface AS
# MAGIC SELECT CASE road_surface_conditions
# MAGIC             WHEN 1 THEN 'Dry'
# MAGIC             WHEN 2 THEN 'Wet or damp'
# MAGIC             WHEN 3 THEN 'Snow'
# MAGIC             WHEN 4 THEN 'Frost or ice'
# MAGIC             WHEN 5 THEN 'Flood'
# MAGIC             ELSE 'Other or unknown' END AS surface,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        ROUND(1000 * AVG(fatal), 1) AS fatal_per_1000,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM collisions
# MAGIC WHERE road_surface_conditions IS NOT NULL
# MAGIC GROUP BY 1

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.risk_by_road_surface ORDER BY collisions DESC

# COMMAND ----------

# MAGIC %md
# MAGIC Most crashes are on dry roads (374,268). Wet roads are a bit worse (17.5 fatal per 1,000 against 14.2 on dry). Ice and snow are actually less deadly
# MAGIC than dry roads (11.8 and 11.1), probably because people drive slowly on them, which fits the rain result in question 3. Flooded roads look worst (27.9) but that's only 788 crashes.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 9. Type of road

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.risk_by_road_type AS
# MAGIC SELECT CASE road_type
# MAGIC             WHEN 1 THEN 'Roundabout'
# MAGIC             WHEN 2 THEN 'One way street'
# MAGIC             WHEN 3 THEN 'Dual carriageway'
# MAGIC             WHEN 6 THEN 'Single carriageway'
# MAGIC             WHEN 7 THEN 'Slip road'
# MAGIC             ELSE 'Other or unknown' END AS road,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        ROUND(1000 * AVG(fatal), 1) AS fatal_per_1000,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM collisions
# MAGIC WHERE road_type IS NOT NULL
# MAGIC GROUP BY 1

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.risk_by_road_type ORDER BY fatal_per_1000 DESC

# COMMAND ----------

# MAGIC %md
# MAGIC Dual carriageways have the highest fatal rate (20.3 per 1,000) because of the speed. Single carriageways have by far the most crashes (373,065) and the
# MAGIC highest KSI share (25.9%). Roundabouts are the safest (5.1 per 1,000), since everyone slows down for them.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 10. One vehicle or more?

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.risk_by_vehicle_count AS
# MAGIC SELECT CASE WHEN number_of_vehicles = 1 THEN '1 vehicle'
# MAGIC             WHEN number_of_vehicles = 2 THEN '2 vehicles'
# MAGIC             ELSE '3 or more' END AS vehicles_involved,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        ROUND(1000 * AVG(fatal), 1) AS fatal_per_1000,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM collisions
# MAGIC GROUP BY 1

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.risk_by_vehicle_count ORDER BY vehicles_involved

# COMMAND ----------

# MAGIC %md
# MAGIC A pedestrian doesn't count as a vehicle in STATS19, so "1 vehicle" also includes a car hitting someone on foot. These crashes are a lot worse: 31.9% KSI
# MAGIC and 22.4 fatal per 1,000, against 20.4% and 9.6 for two vehicles. Crashes with 3 or more vehicles have the highest fatal rate (24.9).

# COMMAND ----------

# MAGIC %md
# MAGIC ### 11. Age of the car
# MAGIC Only cars, and only the ones where `age_of_vehicle` is filled in.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.risk_by_car_age AS
# MAGIC SELECT CASE WHEN age_of_vehicle <= 2 THEN '0-2'
# MAGIC             WHEN age_of_vehicle <= 5 THEN '3-5'
# MAGIC             WHEN age_of_vehicle <= 10 THEN '6-10'
# MAGIC             WHEN age_of_vehicle <= 15 THEN '11-15'
# MAGIC             ELSE '16+' END AS car_age,
# MAGIC        MIN(age_of_vehicle) AS from_age,
# MAGIC        COUNT(*) AS cars_in_collisions,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM vehicles
# MAGIC WHERE vehicle_group = 'Car' AND age_of_vehicle IS NOT NULL
# MAGIC GROUP BY 1

# COMMAND ----------

car_age = spark.sql("SELECT * FROM b142.project.risk_by_car_age ORDER BY from_age")
display(car_age)

pdf = car_age.toPandas()
plt.figure(figsize=(7, 4))
plt.bar(pdf["car_age"], pdf["ksi_pct"], color="#c0392b")
plt.title("Collisions involving cars of each age")
plt.xlabel("age of the car (years)")
plt.ylabel("% fatal or serious (KSI)")
plt.tight_layout()
plt.savefig(charts + "/8_car_age.png", dpi=150)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The age of the car hardly matters. Cars up to 15 years old are all between 21.1% and 21.7% KSI, and only cars over 16 go up a bit (22.6%).
# MAGIC For an insurer the driver and the road say a lot more than the car.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 12. E-scooters over the years
# MAGIC E-scooter riders are their own road user group in the casualties table (vehicle type 33).

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.escooter_casualties AS
# MAGIC SELECT collision_year AS year,
# MAGIC        COUNT(*) AS casualties,
# MAGIC        SUM(killed) AS killed,
# MAGIC        ROUND(100 * AVG(casualty_ksi), 1) AS ksi_pct
# MAGIC FROM casualties
# MAGIC WHERE road_user = 'E-scooter / other PPT'
# MAGIC GROUP BY collision_year

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.escooter_casualties ORDER BY year

# COMMAND ----------

# MAGIC %md
# MAGIC The number of hurt e-scooter riders stays at about 1,100 to 1,230 a year, but the share killed or seriously injured goes from 28.4% in 2021 to 36.0% in 2025.
# MAGIC Part of that could be the reporting change from question 1. 42 riders were killed in the five years.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 13. Male and female drivers
# MAGIC Car, van and taxi drivers only, like for the ages in question 4.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.drivers_by_sex AS
# MAGIC SELECT CASE sex_of_driver WHEN 1 THEN 'Male' WHEN 2 THEN 'Female' ELSE 'Not known' END AS driver_sex,
# MAGIC        COUNT(*) AS drivers_in_collisions,
# MAGIC        ROUND(100 * AVG(night), 1) AS night_pct,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM vehicles
# MAGIC WHERE vehicle_group IN ('Car', 'Van', 'Taxi')
# MAGIC GROUP BY 1

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.drivers_by_sex ORDER BY drivers_in_collisions DESC

# COMMAND ----------

# MAGIC %md
# MAGIC Male drivers are in 394,310 of these collisions and female drivers in 213,416, so almost twice as many. Men also crash at night twice as often
# MAGIC (11.1% against 5.4%) and have a slightly higher KSI share (23.3% against 20.0%). UK insurers aren't allowed to price by gender, so this is more useful for safety campaigns.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 14. Age of the people hurt

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.casualties_by_age AS
# MAGIC SELECT CASE WHEN age_of_casualty < 16 THEN '0-15'
# MAGIC             WHEN age_of_casualty < 25 THEN '16-24'
# MAGIC             WHEN age_of_casualty < 40 THEN '25-39'
# MAGIC             WHEN age_of_casualty < 60 THEN '40-59'
# MAGIC             WHEN age_of_casualty < 75 THEN '60-74'
# MAGIC             ELSE '75+' END AS age_group,
# MAGIC        MIN(age_of_casualty) AS from_age,
# MAGIC        COUNT(*) AS casualties,
# MAGIC        SUM(killed) AS killed,
# MAGIC        ROUND(100 * AVG(casualty_ksi), 1) AS ksi_pct
# MAGIC FROM casualties
# MAGIC WHERE age_of_casualty IS NOT NULL
# MAGIC GROUP BY 1

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.casualties_by_age ORDER BY from_age

# COMMAND ----------

# MAGIC %md
# MAGIC People over 75 get hurt worst: a third of them (33.4%) are killed or seriously injured, and 1,356 were killed. That's about the same as the 16-24 group (1,346),
# MAGIC which has almost four times as many casualties. 25-39 year olds have the lowest share (18.2%).

# COMMAND ----------

# MAGIC %md
# MAGIC ### 15. Scotland compared with England and Wales
# MAGIC `division` is the column I made for the bank holiday join, so I can reuse it here.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE b142.project.scotland_vs_england_wales AS
# MAGIC SELECT division,
# MAGIC        COUNT(*) AS collisions,
# MAGIC        ROUND(1000 * AVG(fatal), 1) AS fatal_per_1000,
# MAGIC        ROUND(100 * AVG(ksi), 1) AS ksi_pct
# MAGIC FROM collisions
# MAGIC GROUP BY division

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM b142.project.scotland_vs_england_wales ORDER BY division

# COMMAND ----------

# MAGIC %md
# MAGIC Scotland's crashes look much worse: 42.5% KSI and 34.9 fatal per 1,000, against 23.4% and 13.9 in England and Wales. But Scotland only has 20,530 crashes
# MAGIC in the data (4%). My guess is more rural roads and fewer slight crashes being reported there, but I didn't check either, so I wouldn't trust this comparison much.

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN b142.project
