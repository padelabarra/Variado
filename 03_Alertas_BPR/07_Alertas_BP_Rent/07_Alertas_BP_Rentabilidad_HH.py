# Databricks notebook source
# MAGIC %md
# MAGIC # I) Analisis de Rentabilidades

# COMMAND ----------

# MAGIC %md
# MAGIC ## A) Leyendo los datos

# COMMAND ----------

!pip install --upgrade matplotlib

# COMMAND ----------

rent_hh = """
SELECT * FROM DL_BP_BPriv.P_AI_RENT_HOUSEHOLD_YTD
"""

rent_cli = """
SELECT * FROM DL_BP_BPriv.P_AI_RENTABILIDAD_CLIENTE_YTD
"""

rent_hh_sem = """
SELECT * FROM DL_BP_BPriv.P_AI_RENT_HOUSEHOLD_HIST
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", rent_hh) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 4) \
    .load()

df_1.createOrReplaceTempView("t_pdlb_rent_hh")

df_2 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", rent_cli) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 4) \
    .load()

df_2.createOrReplaceTempView("t_pdlb_rent_cli")

df_3 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", rent_hh_sem) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 4) \
    .load()

df_3.createOrReplaceTempView("t_pdlb_rent_hh_sem")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_rentabilidades_hh as (select * from t_pdlb_rent_hh);
# MAGIC create or replace table t_pdlb_rentabilidad_clientes as (select * from t_pdlb_rent_cli);

# COMMAND ----------

# MAGIC %md
# MAGIC ## B) Analisis

# COMMAND ----------

# MAGIC %md
# MAGIC #### B.1 Distribuciones

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_rentabilidades_hh
# MAGIC --where abs(Td_rentabilidad1m) < 1 

# COMMAND ----------

# MAGIC %md
# MAGIC #### B.2 Entendiendo los retornos

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df_aux = spark.sql("""
                select 
                  rent.*,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_rentabilidades_hh rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Pd_rut_cabecera
                  and cab.RUT = cab.RUT_CABECERA
                """)

# Lista de cortes
cortes = ["YTD", "1M", "3M", "6M", "12M"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  df = df_aux
  statistics_df = (
      df
      .agg(
          count(f"Pd_{corte}").alias("cantidad"),
          sum(when(col(f"Pd_{corte}").isNull(), 1)).alias("null_count"),  # Contar los NULL
          avg(f"Pd_{corte}").alias("mean"),
          expr(f"percentile_approx(Pd_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.05, 0.95))").alias("percentiles"),
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "cantidad",
          "null_count",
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

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df_aux = spark.sql("""
                select 
                  rent.*,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_rentabilidad_clientes rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Td_rut
                """)

# Lista de cortes
cortes = ["1m", "2m", "3m", "6m", "12m"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  df = df_aux
  statistics_df = (
      df
      .agg(
          count(f"Td_rentabilidad{corte}").alias("cantidad"),
          sum(when(col(f"Td_rentabilidad{corte}").isNull(), 1)).alias("null_count"),  # Contar los NULL
          avg(f"Td_rentabilidad{corte}").alias("mean"),
          expr(f"percentile_approx(Td_rentabilidad{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.05, 0.95))").alias("percentiles"),
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "cantidad",
          "null_count",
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