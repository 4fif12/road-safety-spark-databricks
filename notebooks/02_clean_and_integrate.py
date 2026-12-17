# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Clean and integrate (silver)
# MAGIC
# MAGIC Steps:
# MAGIC 1. keep the columns I need, check for duplicates and fix missing values (STATS19 uses -1 for "missing")
# MAGIC 2. get the hour and month from the date and time
# MAGIC 3. add readable labels for the codes (1 = Fatal etc.) and 0/1 columns to count with
# MAGIC 4. join the bank holidays onto collisions
# MAGIC 5. join vehicles and casualties to their collision
# MAGIC 6. save the cleaned tables as parquet

# COMMAND ----------

from pyspark.sql.functions import col, when, hour, month, dayofweek

base = "/Volumes/b142/project/datasets"

collisions = spark.read.parquet(base + "/bronze/collisions")
vehicles = spark.read.parquet(base + "/bronze/vehicles")
casualties = spark.read.parquet(base + "/bronze/casualties")
bank_holidays = spark.read.parquet(base + "/bronze/bank_holidays")

print("collisions:", collisions.count(), "vehicles:", vehicles.count(), "casualties:", casualties.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Select columns, duplicates and missing values

# COMMAND ----------

collisions = collisions.select(
    "collision_index", "collision_year", "date", "day_of_week", "time",
    "collision_severity", "number_of_vehicles", "number_of_casualties",
    "longitude", "latitude", "local_authority_ons_district",
    "road_type", "speed_limit", "light_conditions", "weather_conditions",
    "road_surface_conditions", "urban_or_rural_area",
    "collision_injury_based", "collision_adjusted_severity_serious")

vehicles = vehicles.select(
    "collision_index", "vehicle_reference", "vehicle_type",
    "sex_of_driver", "age_of_driver", "age_band_of_driver", "age_of_vehicle")

casualties = casualties.select(
    "collision_index", "vehicle_reference", "casualty_reference", "casualty_class",
    "sex_of_casualty", "age_of_casualty", "casualty_severity")

print("duplicate collisions:", collisions.count() - collisions.dropDuplicates(["collision_index"]).count())
print("duplicate vehicles:", vehicles.count() - vehicles.dropDuplicates(["collision_index", "vehicle_reference"]).count())
collisions = collisions.dropDuplicates(["collision_index"])

# COMMAND ----------

# MAGIC %md
# MAGIC In STATS19 a -1 means "missing or out of range", and a speed limit of 99 means unknown. Spark would treat them as normal numbers
# MAGIC (a driver age of -1 would pull the average age down), so `replace` turns them into null.

# COMMAND ----------

collisions = collisions.replace(-1, None, subset=["road_type", "speed_limit", "light_conditions", "weather_conditions",
                                                  "road_surface_conditions", "urban_or_rural_area"])
collisions = collisions.replace(99, None, subset=["speed_limit"])
vehicles = vehicles.replace(-1, None, subset=["vehicle_type", "sex_of_driver", "age_of_driver", "age_band_of_driver", "age_of_vehicle"])
casualties = casualties.replace(-1, None, subset=["sex_of_casualty", "age_of_casualty"])

# COMMAND ----------

for c in ["time", "speed_limit", "light_conditions", "weather_conditions", "road_surface_conditions"]:
    print(c, "nulls:", collisions.filter(col(c).isNull()).count())

for c in ["vehicle_type", "age_of_driver", "sex_of_driver"]:
    print(c, "nulls:", vehicles.filter(col(c).isNull()).count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Dates and times
# MAGIC In the csv `date` is text like 03/10/2024 and `time` is text like 16:06. I was going to parse them myself, but inferSchema
# MAGIC (Spark 4.2 on serverless) already read them as a date and a time. UK dates are day/month so I wanted to be sure it didn't read
# MAGIC them the American way: the weekday of `date` should always match the `day_of_week` column (1 = Sunday, same as Spark's dayofweek).

# COMMAND ----------

print("rows where weekday doesn't match:", collisions.filter(dayofweek("date") != col("day_of_week")).count())

collisions = collisions.withColumn("hour", hour("time")).withColumn("month", month("date"))

display(collisions.select("collision_index", "date", "time", "hour", "month").limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Labels and 0/1 columns
# MAGIC Codes are from the DfT open data guide (2025 version). I only label the columns I use in the analysis.
# MAGIC The 0/1 columns make the analysis easier: the average of `ksi` is the share of crashes where someone was killed or seriously injured.

# COMMAND ----------

collisions = collisions \
    .withColumn("severity", when(col("collision_severity") == 1, "Fatal")
                .when(col("collision_severity") == 2, "Serious")
                .otherwise("Slight")) \
    .withColumn("fatal", when(col("collision_severity") == 1, 1).otherwise(0)) \
    .withColumn("ksi", when(col("collision_severity") <= 2, 1).otherwise(0)) \
    .withColumn("night", when((col("hour") >= 22) | (col("hour") < 5), 1).otherwise(0))

collisions = collisions \
    .withColumn("area", when(col("urban_or_rural_area") == 1, "Urban")
                .when(col("urban_or_rural_area") == 2, "Rural")) \
    .withColumn("light", when(col("light_conditions") == 1, "Daylight")
                .when(col("light_conditions") == 4, "Dark - lights lit")
                .when(col("light_conditions") == 5, "Dark - lights unlit")
                .when(col("light_conditions") == 6, "Dark - no lighting")
                .when(col("light_conditions") == 7, "Dark - unknown")) \
    .withColumn("weather", when(col("weather_conditions") == 1, "Fine")
                .when(col("weather_conditions") == 2, "Rain")
                .when(col("weather_conditions") == 3, "Snow")
                .when(col("weather_conditions") == 4, "Fine + high winds")
                .when(col("weather_conditions") == 5, "Rain + high winds")
                .when(col("weather_conditions") == 6, "Snow + high winds")
                .when(col("weather_conditions") == 7, "Fog or mist")
                .when(col("weather_conditions") == 8, "Other")
                .when(col("weather_conditions") == 9, "Unknown"))

vehicles = vehicles.withColumn(
    "vehicle_group",
    when(col("vehicle_type") == 1, "Pedal cycle")
    .when(col("vehicle_type").isin(2, 3, 4, 5, 23, 97), "Motorcycle")
    .when(col("vehicle_type") == 8, "Taxi")
    .when(col("vehicle_type") == 9, "Car")
    .when(col("vehicle_type").isin(10, 11), "Bus or minibus")
    .when(col("vehicle_type") == 19, "Van")
    .when(col("vehicle_type").isin(20, 21, 98), "Goods vehicle")
    .when(col("vehicle_type") == 22, "Mobility scooter")
    .when(col("vehicle_type") == 33, "E-scooter / other PPT")
    .otherwise("Other"))

display(collisions.groupBy("severity").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Bank holidays
# MAGIC England and Wales share one list of bank holidays and Scotland has its own, so each collision needs to know which list to use.
# MAGIC The ONS district code starts with E (England), W (Wales) or S (Scotland).

# COMMAND ----------

collisions = collisions.withColumn(
    "division",
    when(col("local_authority_ons_district").startswith("S"), "scotland").otherwise("england-and-wales"))

before = collisions.count()
collisions = collisions.join(bank_holidays, ["division", "date"], "left")
collisions = collisions.withColumn("is_bank_holiday", col("holiday").isNotNull())
print("rows before:", before, "after:", collisions.count())

collisions = collisions.withColumn(
    "day_type",
    when(col("is_bank_holiday"), "Bank holiday")
    .when(col("day_of_week").isin(1, 7), "Weekend")
    .otherwise("Normal weekday"))

display(collisions.filter("is_bank_holiday").groupBy("holiday").count().orderBy("count", ascending=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5. Join vehicles and casualties to collisions
# MAGIC First a check that every vehicle and casualty has a matching collision (a left anti join returns the ones that don't, like in Mod 02).

# COMMAND ----------

print("vehicles with no collision:", vehicles.join(collisions, "collision_index", "left_anti").count())
print("casualties with no collision:", casualties.join(collisions, "collision_index", "left_anti").count())

# COMMAND ----------

collision_info = collisions.select("collision_index", "collision_year", "hour", "night", "severity", "ksi")

vehicles_full = vehicles.join(collision_info, "collision_index", "inner")

casualties_full = casualties \
    .join(vehicles.select("collision_index", "vehicle_reference", "vehicle_group"),
          ["collision_index", "vehicle_reference"], "left") \
    .join(collision_info, "collision_index", "inner")

casualties_full = casualties_full \
    .withColumn("road_user", when(col("casualty_class") == 3, "Pedestrian").otherwise(col("vehicle_group"))) \
    .withColumn("killed", when(col("casualty_severity") == 1, 1).otherwise(0)) \
    .withColumn("casualty_ksi", when(col("casualty_severity") <= 2, 1).otherwise(0))

print("collisions:", collisions.count(), "vehicles:", vehicles_full.count(), "casualties:", casualties_full.count())

# COMMAND ----------

display(casualties_full.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6. Save the silver tables

# COMMAND ----------

collisions.write.mode("overwrite").parquet(base + "/silver/collisions")
vehicles_full.write.mode("overwrite").parquet(base + "/silver/vehicles")
casualties_full.write.mode("overwrite").parquet(base + "/silver/casualties")

display(dbutils.fs.ls(base + "/silver"))
