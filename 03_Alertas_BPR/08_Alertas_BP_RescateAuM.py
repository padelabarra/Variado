# Databricks notebook source
# MAGIC %md
# MAGIC # I) Analisis de Caidas de AuM
# MAGIC Se analiza como se comporta las caidas en AuM, debiendosé a rescates o comportamientos de mercado. Luego se compara con el flujo neto del periodo

# COMMAND ----------

# MAGIC %md
# MAGIC ## A) Leyendo los datos

# COMMAND ----------

flujo_aum = """
SELECT * FROM DL_BP_BPriv.P_AI_CLIENTE_AUMFLUJO
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", flujo_aum) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos211') \
    .option("numPartitions", 4) \
    .load()

df_1.createOrReplaceTempView("t_pdlb_flujoaum")

cabeceras = """
SELECT * FROM DL_BP_BPriv.WM_CABECERAS_BPR_TEST
"""

df_2 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos211') \
    .option("numPartitions", 4) \
    .load()

df_2.createOrReplaceTempView("t_pdlb_cabeceras")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_flujo_aum as (select * from t_pdlb_flujoaum);
# MAGIC create or replace table t_pdlb_cabeceras as (select * from t_pdlb_cabeceras);

# COMMAND ----------

# MAGIC %sql
# MAGIC select count(*) from analytics_inversiones.t_pdlb_flujo_aum;

# COMMAND ----------

# MAGIC %md
# MAGIC ## B) Pre-procesando los datos

# COMMAND ----------

df = spark.sql("""
    SELECT
      aum.*,
      Te_aum_rolling - aum.Te_delta_aum_1m as Te_aum_rolling_1m,
      Te_aum_rolling - aum.Te_delta_aum_2m as Te_aum_rolling_2m,
      aum.Te_aum_rolling - aum.Te_delta_aum_3m as Te_aum_rolling_3m,
      aum.Te_aum_rolling - aum.Te_delta_aum_6m as Te_aum_rolling_6m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_1m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_1m AS FLOAT) / CAST(Te_delta_aum_1m AS FLOAT)
        ELSE CAST(Te_delta_flujo_1m AS FLOAT) / 1
      END, 2) as Td_porcentaje_1m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_2m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_2m AS FLOAT) / CAST(Te_delta_aum_2m AS FLOAT)
        ELSE CAST(Te_delta_flujo_2m AS FLOAT) / 1
      END, 2) as Td_porcentaje_2m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_3m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_3m AS FLOAT) / CAST(Te_delta_aum_3m AS FLOAT)
        ELSE CAST(Te_delta_flujo_3m AS FLOAT) / 1
      END, 2) as Td_porcentaje_3m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_6m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_6m AS FLOAT) / CAST(Te_delta_aum_6m AS FLOAT)
        ELSE CAST(Te_delta_flujo_6m AS FLOAT) / 1
      END, 2) as Td_porcentaje_6m
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
""").toPandas()

# COMMAND ----------

df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## C) Analisis: Rescate/DeltaAUM

# COMMAND ----------

# MAGIC %md
# MAGIC ####C.1 Histogramas 1M, 2M, 3M, 6M

# COMMAND ----------

# MAGIC %md
# MAGIC #####A. Sin Filtro

# COMMAND ----------

import pandas as pd
import teradatasql
import seaborn as sns
import datetime
import numpy as np
import matplotlib.pyplot as plt
from pyspark.sql.functions import col
from matplotlib import font_manager as fm

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())

# Lectura de datos desde SPARK sql
sdf = spark.sql("""
    SELECT
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_1m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_1m AS FLOAT) / CAST(Te_delta_aum_1m AS FLOAT)
        ELSE CAST(Te_delta_flujo_1m AS FLOAT) / 1
      END, 2) as Td_porcentaje_1m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_2m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_2m AS FLOAT) / CAST(Te_delta_aum_2m AS FLOAT)
        ELSE CAST(Te_delta_flujo_2m AS FLOAT) / 1
      END, 2) as Td_porcentaje_2m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_3m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_3m AS FLOAT) / CAST(Te_delta_aum_3m AS FLOAT)
        ELSE CAST(Te_delta_flujo_3m AS FLOAT) / 1
      END, 2) as Td_porcentaje_3m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_6m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_6m AS FLOAT) / CAST(Te_delta_aum_6m AS FLOAT)
        ELSE CAST(Te_delta_flujo_6m AS FLOAT) / 1
      END, 2) as Td_porcentaje_6m
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
""")

fig, ax = plt.subplots(figsize=(20, 12))
fig.patch.set_facecolor('white') # cambiar el color del fondo de la figura

for corte in ['1m', '2m', '3m', '6m']:
  df = sdf.filter((col(f"Td_porcentaje_{corte}") > -2) & (col(f"Td_porcentaje_{corte}") < 2)).toPandas()
  # Set figure size for the notebook
  plt.rcParams["figure.figsize"]=12,8

  # Create the histogram
  sns.set_style(rc = {'axes.facecolor': '#f5f5f5'})
  sns.histplot(data=df, x=f"Td_porcentaje_{corte}")
  plt.tick_params(axis='x', labelsize=20)
  plt.tick_params(axis='y', labelsize=20)
  plt.xlabel('Ratio: Delta Aporte-Rescate / Delta AUM', fontsize = 23)
  plt.title(f"Distribucion Ratio, corte {corte}", fontsize = 25)
  plt.xlim(-2,2)
  plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####B. Solo flujos negativos

# COMMAND ----------

sdf = spark.sql("""
    SELECT
      aum.*,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_1m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_1m AS FLOAT) / CAST(Te_delta_aum_1m AS FLOAT)
        ELSE CAST(Te_delta_flujo_1m AS FLOAT) / 1
      END, 2) as Td_porcentaje_1m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_2m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_2m AS FLOAT) / CAST(Te_delta_aum_2m AS FLOAT)
        ELSE CAST(Te_delta_flujo_2m AS FLOAT) / 1
      END, 2) as Td_porcentaje_2m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_3m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_3m AS FLOAT) / CAST(Te_delta_aum_3m AS FLOAT)
        ELSE CAST(Te_delta_flujo_3m AS FLOAT) / 1
      END, 2) as Td_porcentaje_3m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_6m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_6m AS FLOAT) / CAST(Te_delta_aum_6m AS FLOAT)
        ELSE CAST(Te_delta_flujo_6m AS FLOAT) / 1
      END, 2) as Td_porcentaje_6m
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
""")

for corte in ['1m', '2m', '3m', '6m']:
  sdf1 = sdf.filter((col(f"Te_delta_flujo_{corte}") < 0))
  df = sdf1.filter((col(f"Td_porcentaje_{corte}") > -2) & (col(f"Td_porcentaje_{corte}") < 2)).toPandas()
  # Set figure size for the notebook
  plt.rcParams["figure.figsize"]=12,8

  # Create the histogram
  sns.histplot(data=df, x=f"Td_porcentaje_{corte}")
  plt.title(f"Distribucion Porcentaje de Rescate sobre Delta AUM {corte}")
  plt.xlim(-2,2)
  plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ####C.2 Histogramas 3M y 6M

# COMMAND ----------

# MAGIC %md
# MAGIC #####A. Solo flujos negativos

# COMMAND ----------

sdf = spark.sql("""
    SELECT
      aum.*,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_1m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_1m AS FLOAT) / CAST(Te_delta_aum_1m AS FLOAT)
        ELSE CAST(Te_delta_flujo_1m AS FLOAT) / 1
      END, 2) as Td_porcentaje_1m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_2m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_2m AS FLOAT) / CAST(Te_delta_aum_2m AS FLOAT)
        ELSE CAST(Te_delta_flujo_2m AS FLOAT) / 1
      END, 2) as Td_porcentaje_2m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_3m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_3m AS FLOAT) / CAST(Te_delta_aum_3m AS FLOAT)
        ELSE CAST(Te_delta_flujo_3m AS FLOAT) / 1
      END, 2) as Td_porcentaje_3m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_6m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_6m AS FLOAT) / CAST(Te_delta_aum_6m AS FLOAT)
        ELSE CAST(Te_delta_flujo_6m AS FLOAT) / 1
      END, 2) as Td_porcentaje_6m
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
""")

for corte in ['3m']: # general publico
  sdf = sdf.filter((col(f"Te_delta_flujo_{corte}") < 0 ))
  df = sdf.filter((col(f"Td_porcentaje_{corte}") > -2) & (col(f"Td_porcentaje_{corte}") < 2)).toPandas()
  plt.rcParams["figure.figsize"]=12,8
  sns.histplot(data=df, x=f"Td_porcentaje_{corte}")
  plt.title(f"Distribucion Porcentaje de Rescate sobre Delta AUM {corte}")
  plt.tick_params(axis='x', labelsize=20)
  plt.tick_params(axis='y', labelsize=20)
  plt.xlabel('Ratio: Delta Aporte-Rescate / Delta AUM', fontsize = 23)
  plt.title(f"Distribucion Ratio, corte {corte}", fontsize = 25)
  plt.show()

for corte in ['3m']:
  sdf = sdf.filter((col(f"Te_delta_flujo_{corte}") < 0 ) & (col(f"Te_delta_aum_{corte}") < 0 ))
  df = sdf.filter((col(f"Td_porcentaje_{corte}") > 0) & (col(f"Td_porcentaje_{corte}") < 2)).toPandas()
  plt.rcParams["figure.figsize"]=12,8
  sns.histplot(data=df, x=f"Td_porcentaje_{corte}")
  plt.tick_params(axis='x', labelsize=20)
  plt.tick_params(axis='y', labelsize=20)
  plt.xlabel('Ratio: Delta Aporte-Rescate / Delta AUM', fontsize = 23)
  plt.title(f"Distribucion Ratio, corte {corte}, flujos de rescate", fontsize = 25)
  plt.show()


# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   count(*),
# MAGIC   sum(case when abs(Td_delta_porc_3m) <= 0.1 then 1 else 0 end),
# MAGIC    sum(case when abs(Td_delta_porc_3m) <= 0.1 then 1 else 0 end)/count(*)
# MAGIC FROM analytics_inversiones.t_pdlb_flujo_aum aum
# MAGIC where aum.Te_delta_flujo_3m < 0
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC **Que sea negativo implica dos cosas:**
# MAGIC 1. Flujo Negativo (Rescata mas de lo que aporta) y delta AuM es positivo (retorno por mercado) -> **Caso que si importa, pero en menor medida**
# MAGIC 2. AuM Negativo (Cae por mercado) y Flujo positivo (Aporta mas de lo que aporta) -> Caso que NO importa
# MAGIC
# MAGIC **Si es positivo:**
# MAGIC 1. Flujo Negativo y delta AuM negativo -> **Caso que si importa**
# MAGIC 2. Flujo Positivo (Aporta) y AuM es positivo -> Caso que NO importa

# COMMAND ----------

# MAGIC %md
# MAGIC ####C.3 Percentiles de cada Ventana

# COMMAND ----------

# MAGIC %md
# MAGIC #####A. Flujo Negativo + Caida en AUM

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit, approx_count_distinct, avg, col, collect_list, collect_set, corr, count, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

sdf = spark.sql("""
    SELECT
      aum.*,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_1m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_1m AS FLOAT) / CAST(Te_delta_aum_1m AS FLOAT)
        ELSE CAST(Te_delta_flujo_1m AS FLOAT) / 1
      END, 2) as Td_porcentaje_1m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_2m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_2m AS FLOAT) / CAST(Te_delta_aum_2m AS FLOAT)
        ELSE CAST(Te_delta_flujo_2m AS FLOAT) / 1
      END, 2) as Td_porcentaje_2m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_3m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_3m AS FLOAT) / CAST(Te_delta_aum_3m AS FLOAT)
        ELSE CAST(Te_delta_flujo_3m AS FLOAT) / 1
      END, 2) as Td_porcentaje_3m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_6m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_6m AS FLOAT) / CAST(Te_delta_aum_6m AS FLOAT)
        ELSE CAST(Te_delta_flujo_6m AS FLOAT) / 1
      END, 2) as Td_porcentaje_6m
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
""")

# Lista de cortes
cortes = ["1m", "2m", "3m", "6m"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  sdf1 = sdf.filter((col(f"Te_delta_flujo_{corte}") < 0))
  sdf2 = sdf1.filter((col(f"Te_delta_aum_{corte}") < 0))
  df = sdf2.filter((col(f"Td_porcentaje_{corte}") > -2) & (col(f"Td_porcentaje_{corte}") < 2))
  statistics_df = (
    df
    .agg(
        count(f"Td_porcentaje_{corte}").alias("cantidad"),
        avg(f"Td_porcentaje_{corte}").alias("mean"),
        expr(f"percentile_approx(Td_porcentaje_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.05, 0.95))").alias("percentiles"),
    )
    .withColumn("corte", lit(corte))
    .select(
        "corte",
        "cantidad",
        "mean",
        expr("percentiles[7]").alias("percentile_5"),
        expr("percentiles[0]").alias("percentile_10"),
        expr("percentiles[1]").alias("percentile_20"),
        expr("percentiles[2]").alias("percentile_25"),
        expr("percentiles[3]").alias("median"),
        expr("percentiles[4]").alias("percentile_75"),
        expr("percentiles[5]").alias("percentile_80"),
        expr("percentiles[6]").alias("percentile_90"),
        expr("percentiles[8]").alias("percentile_95"),
    )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC #####B. Flujo Negativo + Variacion AUM (Caida o Aumento)

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit, approx_count_distinct, avg, col, collect_list, collect_set, corr, count, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance, exp
from pyspark.sql import Window

sdf = spark.sql("""
    SELECT
      aum.*,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_1m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_1m AS FLOAT) / CAST(Te_delta_aum_1m AS FLOAT)
        ELSE CAST(Te_delta_flujo_1m AS FLOAT) / 1
      END, 2) as Td_porcentaje_1m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_2m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_2m AS FLOAT) / CAST(Te_delta_aum_2m AS FLOAT)
        ELSE CAST(Te_delta_flujo_2m AS FLOAT) / 1
      END, 2) as Td_porcentaje_2m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_3m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_3m AS FLOAT) / CAST(Te_delta_aum_3m AS FLOAT)
        ELSE CAST(Te_delta_flujo_3m AS FLOAT) / 1
      END, 2) as Td_porcentaje_3m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_6m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_6m AS FLOAT) / CAST(Te_delta_aum_6m AS FLOAT)
        ELSE CAST(Te_delta_flujo_6m AS FLOAT) / 1
      END, 2) as Td_porcentaje_6m
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
""")

# Lista de cortes
cortes = ["1m", "2m", "3m", "6m"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  sdf1 = sdf.filter((col(f"Te_delta_flujo_{corte}") < 0))
  df = sdf1.filter((col(f"Td_porcentaje_{corte}") > -2) & (col(f"Td_porcentaje_{corte}") < 2))
  statistics_df = (
    df
    .agg(
        count(f"Td_porcentaje_{corte}").alias("cantidad"),
        avg(f"Td_porcentaje_{corte}").alias("mean"),
        expr(f"percentile_approx(Td_porcentaje_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.05, 0.95))").alias("percentiles"),
    )
    .withColumn("corte", lit(corte))
    .select(
        "corte",
        "cantidad",
        "mean",
        expr("percentiles[7]").alias("percentile_5"),
        expr("percentiles[0]").alias("percentile_10"),
        expr("percentiles[1]").alias("percentile_20"),
        expr("percentiles[2]").alias("percentile_25"),
        expr("percentiles[3]").alias("median"),
        expr("percentiles[4]").alias("percentile_75"),
        expr("percentiles[5]").alias("percentile_80"),
        expr("percentiles[6]").alias("percentile_90"),
        expr("percentiles[8]").alias("percentile_95"),
    )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ##D) Analisis: Monto Rescatado

# COMMAND ----------

# MAGIC %md
# MAGIC #####A. General

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit, approx_count_distinct, avg, col, collect_list, collect_set, corr, count, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance, exp
from pyspark.sql import Window

sdf = spark.sql("""
    SELECT
      aum.*,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_1m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_1m AS FLOAT) / CAST(Te_delta_aum_1m AS FLOAT)
        ELSE CAST(Te_delta_flujo_1m AS FLOAT) / 1
      END, 2) as Td_porcentaje_1m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_2m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_2m AS FLOAT) / CAST(Te_delta_aum_2m AS FLOAT)
        ELSE CAST(Te_delta_flujo_2m AS FLOAT) / 1
      END, 2) as Td_porcentaje_2m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_3m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_3m AS FLOAT) / CAST(Te_delta_aum_3m AS FLOAT)
        ELSE CAST(Te_delta_flujo_3m AS FLOAT) / 1
      END, 2) as Td_porcentaje_3m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_6m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_6m AS FLOAT) / CAST(Te_delta_aum_6m AS FLOAT)
        ELSE CAST(Te_delta_flujo_6m AS FLOAT) / 1
      END, 2) as Td_porcentaje_6m,
      cab.segmento
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
    left join analytics_inversiones.t_pdlb_cabeceras cab
      on cab.rut = aum.Td_rut 
""")

# Lista de cortes
cortes = ["3m", "6m"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  df = sdf.filter((col(f"Te_delta_flujo_{corte}") < 0))
  statistics_df = (
    df
    .groupBy("segmento")
    .agg(
        count(f"Te_delta_flujo_{corte}").alias("cantidad"),
        avg(f"Te_delta_flujo_{corte}").alias("mean"),
        expr(f"percentile_approx(Te_delta_flujo_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.05, 0.95))").alias("percentiles"),
    )
    .withColumn("corte", lit(corte))
    .select(
        "segmento",
        "corte",
        "cantidad",
        "mean",
        expr("percentiles[7]").alias("percentile_5"),
        expr("percentiles[0]").alias("percentile_10"),
        expr("percentiles[1]").alias("percentile_20"),
        expr("percentiles[2]").alias("percentile_25"),
        expr("percentiles[3]").alias("median"),
        expr("percentiles[4]").alias("percentile_75"),
        expr("percentiles[5]").alias("percentile_80"),
        expr("percentiles[6]").alias("percentile_90"),
        expr("percentiles[8]").alias("percentile_95"),
    )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC #####B. Por Segmento

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit, approx_count_distinct, avg, col, collect_list, collect_set, corr, count, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance, exp
from pyspark.sql import Window

sdf = spark.sql("""
    SELECT
      aum.*,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_1m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_1m AS FLOAT) / CAST(Te_delta_aum_1m AS FLOAT)
        ELSE CAST(Te_delta_flujo_1m AS FLOAT) / 1
      END, 2) as Td_porcentaje_1m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_2m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_2m AS FLOAT) / CAST(Te_delta_aum_2m AS FLOAT)
        ELSE CAST(Te_delta_flujo_2m AS FLOAT) / 1
      END, 2) as Td_porcentaje_2m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_3m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_3m AS FLOAT) / CAST(Te_delta_aum_3m AS FLOAT)
        ELSE CAST(Te_delta_flujo_3m AS FLOAT) / 1
      END, 2) as Td_porcentaje_3m,
      ROUND(CASE 
        WHEN CAST(Te_delta_aum_6m AS FLOAT) <> 0 THEN CAST(Te_delta_flujo_6m AS FLOAT) / CAST(Te_delta_aum_6m AS FLOAT)
        ELSE CAST(Te_delta_flujo_6m AS FLOAT) / 1
      END, 2) as Td_porcentaje_6m,
      cab.segmento
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
    left join analytics_inversiones.t_pdlb_cabeceras cab
      on cab.rut = aum.Td_rut 
""")

# Lista de cortes
cortes = ["3m", "6m"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  df = sdf.filter((col(f"Te_delta_flujo_{corte}") < 0))
  statistics_df = (
    df
    .groupBy("segmento")
    .agg(
        count(f"Te_delta_flujo_{corte}").alias("cantidad"),
        avg(f"Te_delta_flujo_{corte}").alias("mean"),
        expr(f"percentile_approx(Te_delta_flujo_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.05, 0.95))").alias("percentiles"),
    )
    .withColumn("corte", lit(corte))
    .select(
        "segmento",
        "corte",
        "cantidad",
        "mean",
        expr("percentiles[7]").alias("percentile_5"),
        expr("percentiles[0]").alias("percentile_10"),
        expr("percentiles[1]").alias("percentile_20"),
        expr("percentiles[2]").alias("percentile_25"),
        expr("percentiles[3]").alias("median"),
        expr("percentiles[4]").alias("percentile_75"),
        expr("percentiles[5]").alias("percentile_80"),
        expr("percentiles[6]").alias("percentile_90"),
        expr("percentiles[8]").alias("percentile_95"),
    )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

# MAGIC %sql
# MAGIC     SELECT
# MAGIC       cab.segmento,
# MAGIC       log10(Te_delta_flujo_3m+1) as Flujo_3m,
# MAGIC       log10(Te_delta_flujo_6m+1) as Flujo_6m
# MAGIC     FROM analytics_inversiones.t_pdlb_flujo_aum aum
# MAGIC     left join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC       on cab.rut = aum.Td_rut 

# COMMAND ----------

# MAGIC %md
# MAGIC #####C. Grafico de Distribucion por Segmento

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit, approx_count_distinct, avg, col, collect_list, collect_set, corr, count, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance, exp
from pyspark.sql import Window

sdf_3m = spark.sql("""
    SELECT
      cab.segmento,
      log10(-1*Te_delta_flujo_3m+1) as Flujo_3m,
      log10(-1*Te_delta_flujo_6m+1) as Flujo_6m
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
    left join analytics_inversiones.t_pdlb_cabeceras cab
      on cab.rut = aum.Td_rut
    where Te_delta_flujo_3m < 0
""")

sdf_6m = spark.sql("""
    SELECT
      cab.segmento,
      log10(-1*Te_delta_flujo_3m+1) as Flujo_3m,
      log10(-1*Te_delta_flujo_6m+1) as Flujo_6m
    FROM analytics_inversiones.t_pdlb_flujo_aum aum
    left join analytics_inversiones.t_pdlb_cabeceras cab
      on cab.rut = aum.Td_rut
    where Te_delta_flujo_6m < 0
""")

for corte in ["3m"]:
  sdf = sdf_3m.filter((col(f"Flujo_{corte}").isNotNull()))
  df = sdf.toPandas()
  plt.rcParams["figure.figsize"]=12,8
  # Create the histogram
  sns.set_style(rc = {'axes.facecolor': '#f5f5f5'})
  sns.kdeplot(data=df, x=f"Flujo_{corte}", hue='segmento')
  plt.tick_params(axis='x', labelsize=20)
  plt.tick_params(axis='y', labelsize=20)
  plt.xlabel('Monto Rescatado por Segmento', fontsize = 23)
  plt.title(f"Monto Rescatado por Segmento, corte {corte}", fontsize = 25)
  plt.show()

for corte in ["6m"]:
  sdf = sdf_6m.filter((col(f"Flujo_{corte}").isNotNull()))
  df = sdf.toPandas()
  plt.rcParams["figure.figsize"]=12,8
  # Create the histogram
  sns.set_style(rc = {'axes.facecolor': '#f5f5f5'})
  sns.kdeplot(data=df, x=f"Flujo_{corte}", hue='segmento')
  plt.tick_params(axis='x', labelsize=20)
  plt.tick_params(axis='y', labelsize=20)
  plt.xlabel('Monto Rescatado por Segmento', fontsize = 23)
  plt.title(f"Monto Rescatado por Segmento, corte {corte}", fontsize = 25)
  plt.show()