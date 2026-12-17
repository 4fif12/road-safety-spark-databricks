# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Clean and integrate (silver)
# MAGIC
# MAGIC Steps:
# MAGIC 1. keep the columns I need and fix missing values (STATS19 uses -1 for "missing")
# MAGIC 2. turn the date and time text into proper date / hour columns
# MAGIC 3. add readable labels for the codes (1 = Fatal etc.)
# MAGIC 4. join the bank holidays onto collisions
# MAGIC 5. join vehicles and casualties to their collision
# MAGIC 6. save the cleaned tables as parquet, partitioned by year

# COMMAND ----------

from pyspark.sql import functions as F

base = "/Volumes/b142/project/datasets"

collisions = spark.read.parquet(f"{base}/bronze/collisions")
vehicles = spark.read.parquet(f"{base}/bronze/vehicles")
casualties = spark.read.parquet(f"{base}/bronze/casualties")
bank_holidays = spark.read.parquet(f"{base}/bronze/bank_holidays")

rows_before = {"collisions": collisions.count(), "vehicles": vehicles.count(), "casualties": casualties.count()}
print(rows_before)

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

def minus_one_to_null(df, cols):
    for c in cols:
        df = df.withColumn(c, F.when(F.col(c) == -1, None).otherwise(F.col(c)))
    return df

collisions = minus_one_to_null(collisions, ["road_type", "speed_limit", "light_conditions", "weather_conditions",
                                            "road_surface_conditions", "urban_or_rural_area"])
vehicles = minus_one_to_null(vehicles, ["vehicle_type", "sex_of_driver", "age_of_driver", "age_band_of_driver", "age_of_vehicle"])
casualties = minus_one_to_null(casualties, ["sex_of_casualty", "age_of_casualty"])

collisions = collisions.withColumn("speed_limit", F.when(F.col("speed_limit") == 99, None).otherwise(F.col("speed_limit")))

# COMMAND ----------

def null_counts(df, cols):
    return df.select([F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in cols])

display(null_counts(collisions, ["time", "longitude", "speed_limit", "light_conditions", "weather_conditions", "road_surface_conditions"]))
display(null_counts(vehicles, ["vehicle_type", "age_of_driver", "sex_of_driver"]))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Dates and times
# MAGIC In the csv `date` is text like 03/10/2024 and `time` is text like 16:06. I was going to parse them myself, but inferSchema
# MAGIC (Spark 4.2 on serverless) already read them as a date and a time. UK dates are day/month so I wanted to be sure it didn't read
# MAGIC them the American way: the weekday of `date` should always match the `day_of_week` column (1 = Sunday, same as Spark's dayofweek).

# COMMAND ----------

print("rows where weekday doesn't match:", collisions.filter(F.dayofweek("date") != F.col("day_of_week")).count())

collisions = collisions \
    .withColumn("hour", F.hour("time")) \
    .withColumn("month", F.month("date"))

display(collisions.select("collision_index", "date", "time", "hour", "month").limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Labels for the codes
# MAGIC Codes taken from the DfT open data guide (2025 version). I only label the columns I use in the analysis.

# COMMAND ----------

severity = {1: "Fatal", 2: "Serious", 3: "Slight"}
days = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}
light = {1: "Daylight", 4: "Dark - lights lit", 5: "Dark - lights unlit", 6: "Dark - no lighting", 7: "Dark - unknown"}
weather = {1: "Fine", 2: "Rain", 3: "Snow", 4: "Fine + high winds", 5: "Rain + high winds",
           6: "Snow + high winds", 7: "Fog or mist", 8: "Other", 9: "Unknown"}
surface = {1: "Dry", 2: "Wet or damp", 3: "Snow", 4: "Frost or ice", 5: "Flood", 6: "Oil or diesel", 7: "Mud", 9: "Unknown"}
area = {1: "Urban", 2: "Rural", 3: "Unallocated"}
age_band = {1: "0-5", 2: "6-10", 3: "11-15", 4: "16-20", 5: "21-25", 6: "26-35", 7: "36-45",
            8: "46-55", 9: "56-65", 10: "66-75", 11: "75+"}
casualty_class = {1: "Driver or rider", 2: "Passenger", 3: "Pedestrian"}

vehicle_group = {1: "Pedal cycle", 2: "Motorcycle", 3: "Motorcycle", 4: "Motorcycle", 5: "Motorcycle",
                 23: "Motorcycle", 97: "Motorcycle", 8: "Taxi", 9: "Car", 10: "Bus or minibus",
                 11: "Bus or minibus", 19: "Van", 20: "Goods vehicle", 21: "Goods vehicle",
                 98: "Goods vehicle", 22: "Mobility scooter", 33: "E-scooter / other PPT"}

def add_label(df, code_col, mapping, new_col, default=None):
    lookup = spark.createDataFrame(list(mapping.items()), [code_col, new_col])
    df = df.join(lookup, code_col, "left")
    if default:
        df = df.fillna(default, subset=[new_col])
    return df

collisions = add_label(collisions, "collision_severity", severity, "severity")
collisions = add_label(collisions, "day_of_week", days, "day_name")
collisions = add_label(collisions, "light_conditions", light, "light")
collisions = add_label(collisions, "weather_conditions", weather, "weather")
collisions = add_label(collisions, "road_surface_conditions", surface, "road_surface")
collisions = add_label(collisions, "urban_or_rural_area", area, "area")

vehicles = add_label(vehicles, "vehicle_type", vehicle_group, "vehicle_group", default="Other")
vehicles = add_label(vehicles, "age_band_of_driver", age_band, "driver_age_band")

casualties = add_label(casualties, "casualty_severity", severity, "casualty_severity_label")
casualties = add_label(casualties, "casualty_class", casualty_class, "casualty_class_label")

display(collisions.groupBy("severity").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Bank holidays
# MAGIC England and Wales share one list of bank holidays and Scotland has its own, so each collision needs to know which list to use.
# MAGIC The ONS district code starts with E (England), W (Wales) or S (Scotland).

# COMMAND ----------

collisions = collisions.withColumn(
    "division",
    F.when(F.col("local_authority_ons_district").startswith("S"), "scotland").otherwise("england-and-wales"))

before = collisions.count()
collisions = collisions.join(bank_holidays, on=["division", "date"], how="left") \
    .withColumn("is_bank_holiday", F.col("holiday").isNotNull())

print("rows before:", before, "after:", collisions.count())
display(collisions.filter("is_bank_holiday").groupBy("holiday").count().orderBy(F.desc("count")))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5. Join vehicles and casualties to collisions
# MAGIC First a check that every vehicle and casualty has a matching collision (a left anti join returns the ones that don't).

# COMMAND ----------

print("vehicles with no collision:", vehicles.join(collisions, "collision_index", "left_anti").count())
print("casualties with no collision:", casualties.join(collisions, "collision_index", "left_anti").count())

# COMMAND ----------

vehicle_facts = vehicles.groupBy("collision_index").agg(
    F.max(F.when(F.col("vehicle_group") == "Motorcycle", 1).otherwise(0)).alias("motorcycle_involved"),
    F.max(F.when(F.col("vehicle_group") == "Pedal cycle", 1).otherwise(0)).alias("cycle_involved"),
    F.max(F.when(F.col("age_of_driver").between(17, 24), 1).otherwise(0)).alias("young_driver_involved"))

casualty_facts = casualties.groupBy("collision_index").agg(
    F.sum(F.when(F.col("casualty_class") == 3, 1).otherwise(0)).alias("pedestrian_casualties"))

collisions_full = collisions \
    .join(vehicle_facts, "collision_index", "left") \
    .join(casualty_facts, "collision_index", "left") \
    .fillna(0, subset=["motorcycle_involved", "cycle_involved", "young_driver_involved", "pedestrian_casualties"])

context = collisions.select("collision_index", "collision_year", "date", "hour", "day_name",
                            "severity", "speed_limit", "light", "area", "is_bank_holiday")

vehicles_full = vehicles.join(context, "collision_index", "inner")

casualties_full = casualties \
    .join(vehicles.select("collision_index", "vehicle_reference", "vehicle_group"),
          ["collision_index", "vehicle_reference"], "left") \
    .join(context, "collision_index", "inner")

print("collisions:", collisions_full.count(), "vehicles:", vehicles_full.count(), "casualties:", casualties_full.count())

# COMMAND ----------

display(casualties_full.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6. Save the silver tables
# MAGIC Partitioned by year, so a query for one year only reads that year's folder.

# COMMAND ----------

collisions_full.write.mode("overwrite").partitionBy("collision_year").parquet(f"{base}/silver/collisions")
vehicles_full.write.mode("overwrite").partitionBy("collision_year").parquet(f"{base}/silver/vehicles")
casualties_full.write.mode("overwrite").partitionBy("collision_year").parquet(f"{base}/silver/casualties")

display(dbutils.fs.ls(f"{base}/silver/collisions"))
