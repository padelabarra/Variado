# Databricks notebook source
# MAGIC %md
# MAGIC # Analisis de Retornos Semanales

# COMMAND ----------

instrumentos = """
SELECT * FROM DL_BP_BPriv.P_AI_RENTABILIDAD_INST_HIST
"""

rentabilidad = """
SELECT * FROM DL_BP_BPriv.P_AI_RENTABILIDAD_HIST
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", instrumentos) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100') \
    .option("numPartitions", 4) \
    .load()

df_2 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", rentabilidad) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100') \
    .option("numPartitions", 4) \
    .load()

# COMMAND ----------

df_1.createOrReplaceTempView("t_pdlb_rentabilidad_inst")
df_2.createOrReplaceTempView("t_pdlb_rentabilidad")

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace table analytics_inversiones.t_pdlb_rentabilidad_cab as (select * from t_pdlb_rentabilidad)

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, expr, sum, when, log, lit, window
from pyspark.sql import *

df = spark.sql("""select * from analytics_inversiones.t_pdlb_rentabilidad_cab""")
fechas = ["2023-09-30", "2023-09-29", "2023-09-28", "2023-08-01"]  # reemplaza con tus fechas
result_df = None

for fecha in fechas:

    # Creación de una función reutilizable para evitar duplicación de código
    def calculate_return(df, fecha, window_in_days):
        from pyspark.sql import functions as F
        window_in_secs = window_in_days*24*60*60  # los intervalos en PySpark están en segundos

        # Generamos un nuevo dataframe con las fechas e intervalos a considerar
        return df.filter( (F.unix_timestamp(df.Tf_fecha_fin) <= F.unix_timestamp(F.lit(fecha))) & 
                        (F.unix_timestamp(df.Tf_fecha_fin) >= F.unix_timestamp(F.lit(fecha)) - window_in_secs) ) \
        .withColumn("td_retorno_agg", when(col("td_retorno_agg").isNull() |
                                           (col("td_retorno_agg") < -100),
                                           log(lit(1 - 0.99999999)))
                    .otherwise(log(1 + col("td_retorno_agg") / 100))) \
        .groupBy("td_rut_cabecera") \
        .agg(sum("td_retorno_agg").alias("sum_td_retorno_agg")) \
        .withColumn("rentabilidad", (expr("EXP(sum_td_retorno_agg)") - 1) * 100) \
        .drop("sum_td_retorno_agg") \
        .withColumn("fecha",lit(fecha))  # agrega la fecha de cálculo a los resultados

    windows_in_days = [30, 90, 180, 360]   # corresponde a 1, 3, 6, 12 meses respectivamente

    # Calcula las rentabilidades para cada ventana temporal
    for window_in_days in windows_in_days:
        temp_df = calculate_return(df, fecha, window_in_days)
        temp_df = temp_df.withColumnRenamed("rentabilidad", f"rentabilidad_{window_in_days}d")

        if result_df is None:
            result_df = temp_df
        else:
            result_df = result_df.join(temp_df, ["td_rut_cabecera","fecha"], 'outer')

result_df.display()