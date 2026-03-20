# Databricks notebook source
# MAGIC %md
# MAGIC # I) Analisis de Rentabilidades

# COMMAND ----------

# MAGIC %md
# MAGIC ## A) Leyendo los datos

# COMMAND ----------

!pip install --upgrade matplotlib

# COMMAND ----------

rent_inst = """
SELECT * FROM DL_BP_BPriv.P_AI_RENTABILIDAD_CLIENTE_INST_HIST
"""

rent_semanal = """
SELECT * FROM DL_BP_BPriv.P_AI_RENTABILIDAD_CLIENTE_YTD_v2
"""

rent_cab = """
SELECT * FROM DL_BP_BPriv.P_AI_RENTABILIDAD_CLIENTE_YTD
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", rent_inst) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100') \
    .option("numPartitions", 4) \
    .load()

df_1.createOrReplaceTempView("t_pdlb_rentabilidad_ins")

df_2 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", rent_semanal) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100') \
    .option("numPartitions", 4) \
    .load()

df_2.createOrReplaceTempView("t_pdlb_retornos_semanal")

df_3 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", rent_cab) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100') \
    .option("numPartitions", 4) \
    .load()

df_3.createOrReplaceTempView("t_pdlb_rentabilidades")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_rentabilidades as (select * from t_pdlb_rentabilidades);
# MAGIC create or replace table t_pdlb_retornos_semanal as (select * from t_pdlb_retornos_semanal);
# MAGIC create or replace table t_pdlb_rentabilidad_ins as (select * from t_pdlb_rentabilidad_ins);

# COMMAND ----------

# MAGIC %md
# MAGIC ## B) Analisis

# COMMAND ----------

# MAGIC %md
# MAGIC #### B.1 Distribuciones

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_retornos_semanal

# COMMAND ----------

import pandas as pd
import teradatasql
import seaborn as sns
import datetime
import numpy as np
import matplotlib.pyplot as plt

df = spark.sql("""
                select 
                  ln(rent.Td_rentabilidad1m + 1) as LN_TD,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_retornos_semanal rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Td_rut
                """).toPandas()

# Set figure size for the notebook
plt.rcParams["figure.figsize"]=12,8

# Create the histogram
sns.histplot(data=df, x="LN_TD")

plt.title("Distribucion Rentabilidades")
plt.xlim(-0.5,0.5)
plt.ylim(0,10000)
plt.show()

# COMMAND ----------

import pandas as pd
import teradatasql
import seaborn as sns
import datetime
import numpy as np
import matplotlib.pyplot as plt

df = spark.sql("""
                select 
                  rent.*,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_retornos_semanal rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Td_rut
                """).toPandas()

# Set figure size for the notebook
plt.rcParams["figure.figsize"]=12,8

# Create the histogram
sns.histplot(data=df, x="Td_rentabilidad1m", hue="SEGMENTO", multiple="layer", binwidth=0.2, edgecolor=".3", linewidth=.5, alpha=0.5)

plt.title("Distribucion Rentabilidades")
plt.xlim(-2,2)
plt.show()

# COMMAND ----------

import pandas as pd
import teradatasql
import seaborn as sns
import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())

fm.fontManager.ttflist.append(new_font)
sns.set(font=prop.get_name())

df_aux = spark.sql("""
                select 
                  rent.*,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_retornos_semanal rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Td_rut
                """).toPandas()
sns.set_style(rc = {'axes.facecolor': '#f5f5f5'})

df_aux.sort_values('SEGMENTO', inplace=True)

palette = {
    'DIRECTO CORE': "#7fb8e6", 
    'DIRECTO UPPER': "#016fb9",
    'AFLUENTE': "#ffbb00", 
    'SFO': "#00bb5e",
    'MFO': "#ff9800"
}

# Lista de cortes
cortes = ["1m", "2m", "3m", "6m", "12m"]
for corte in cortes:
  df = df_aux.copy()
  df[f"Td_rentabilidad{corte}"] = df_aux[f"Td_rentabilidad{corte}"] * 100
  plt.figure(figsize=(20,8))
  plt.xlabel('Segmento Midas', fontsize=16)
  plt.ylabel('Boxplot de Rentabilidades acorde al Segmento', fontsize=16)
  plt.xticks(fontsize=16) # Asigna tamaño del texto para x-ticks
  plt.yticks(fontsize=16) # Asigna tamaño del texto para y-ticks
  plt.ylim(-10, 10)
  sns.boxplot(data = df, x= "SEGMENTO", y=f"Td_rentabilidad{corte}", palette=palette)
  plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC #### B.2 Percentiles

# COMMAND ----------

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count, log1p, expr, lit, exp, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance

sdf = spark.sql("""
                  select 
                  rent.*,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_retornos_semanal rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Td_rut
                    """)
# Lista de cortes
cortes = ["1m", "2m", "3m", "6m", "12m"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  statistics_df = (
      sdf
      .agg(
          count(f"Td_rentabilidad{corte}").alias("cantidad"),
          avg(f"Td_rentabilidad{corte}").alias("mean"),
          expr(f"percentile_approx(Td_rentabilidad{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.05, 0.95, 0.01))").alias("percentiles"),
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "cantidad",
          "mean",
          expr("percentiles[9]").alias("percentile_1"),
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

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count, log1p, expr, lit, exp, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance

sdf = spark.sql("""
                select 
                  rent.*,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_retornos_semanal rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Td_rut
                    """)
# Lista de cortes
cortes = ["1m", "2m", "3m", "6m", "12m"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  df = sdf.filter((col(f"Td_rentabilidad{corte}") < 0))
  statistics_df = (
      df
      .agg(
          count(f"Td_rentabilidad{corte}").alias("cantidad"),
          avg(f"Td_rentabilidad{corte}").alias("mean"),
          expr(f"percentile_approx(Td_rentabilidad{corte}, array(0.05,0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.95))").alias("percentiles"),
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "cantidad",
          "mean",
          expr("percentiles[0]").alias("percentile_5"),
          expr("percentiles[1]").alias("percentile_10"),
          expr("percentiles[2]").alias("percentile_20"),
          expr("percentiles[2]").alias("percentile_25"),
          expr("percentiles[3]").alias("median"),
          expr("percentiles[4]").alias("percentile_75"),
          expr("percentiles[5]").alias("percentile_80"),
          expr("percentiles[6]").alias("percentile_90"),
          expr("percentiles[7]").alias("percentile_95"),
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
# MAGIC #### B.3 Percentiles de la Transformada

# COMMAND ----------

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count, log1p, expr, lit, exp, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance

sdf = spark.sql("""
                select 
                  rent.*,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_retornos_semanal rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Td_rut
                """)

# Lista de cortes
cortes = ["1m", "2m", "3m", "6m", "12m"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  statistics_df = (
      sdf
      .withColumn(f"ln_rentabilidad{corte}", expr(f"ln(Td_rentabilidad{corte} + 1)"))
      .agg(
          count(f"ln_rentabilidad{corte}").alias("cantidad"),
          avg(f"ln_rentabilidad{corte}").alias("mean"),
          expr(f"percentile_approx(ln_rentabilidad{corte}, array(0.05,0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.95))").alias("percentiles"),
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "cantidad",
          "mean",
          (exp(expr("percentiles[0]")) - 1).alias("percentile_5"),
          (exp(expr("percentiles[1]")) - 1).alias("percentile_10"),
          (exp(expr("percentiles[2]")) - 1).alias("percentile_20"),
          (exp(expr("percentiles[3]")) - 1).alias("percentile_25"),
          (exp(expr("percentiles[4]")) - 1).alias("median"),
          (exp(expr("percentiles[5]")) - 1).alias("percentile_75"),
          (exp(expr("percentiles[6]")) - 1).alias("percentile_80"),
          (exp(expr("percentiles[7]")) - 1).alias("percentile_90"),
          (exp(expr("percentiles[8]")) - 1).alias("percentile_95"),
      )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count, log1p, expr, lit, exp, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance

df = spark.sql("""
                select 
                  rent.*,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_retornos_semanal rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Td_rut
                """)

# Lista de cortes
cortes = ["1m", "2m", "3m", "6m", "12m"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  sdf = df.filter((col(f"Td_rentabilidad{corte}") < 0))
  statistics_df = (
      sdf
      .withColumn(f"ln_rentabilidad{corte}", expr(f"ln(Td_rentabilidad{corte} + 1)"))
      .agg(
          count(f"ln_rentabilidad{corte}").alias("cantidad"),
          avg(f"ln_rentabilidad{corte}").alias("mean"),
          expr(f"percentile_approx(ln_rentabilidad{corte}, array(0.05,0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9, 0.95))").alias("percentiles"),
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "cantidad",
          "mean",
          (exp(expr("percentiles[0]")) - 1).alias("percentile_5"),
          (exp(expr("percentiles[1]")) - 1).alias("percentile_10"),
          (exp(expr("percentiles[2]")) - 1).alias("percentile_20"),
          (exp(expr("percentiles[3]")) - 1).alias("percentile_25"),
          (exp(expr("percentiles[4]")) - 1).alias("median"),
          (exp(expr("percentiles[5]")) - 1).alias("percentile_75"),
          (exp(expr("percentiles[6]")) - 1).alias("percentile_80"),
          (exp(expr("percentiles[7]")) - 1).alias("percentile_90"),
          (exp(expr("percentiles[8]")) - 1).alias("percentile_95"),
      )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

import pandas as pd
import numpy as np
import seaborn as sns
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.distributions.empirical_distribution import ECDF
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count, log1p, expr, lit, exp, first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp, sum, sumDistinct, var_pop, var_samp, variance

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())

fm.fontManager.ttflist.append(new_font)
sns.set(font=prop.get_name())

df_aux = spark.sql("""
                      select 
                        rent.*,
                        cab.SEGMENTO,
                        cab.BANQUERO
                      from analytics_inversiones.t_pdlb_retornos_semanal rent
                      left join analytics_inversiones.t_pdlb_cabeceras cab
                        on cab.RUT = rent.Td_rut
                      """)
cortes = ["1m", "2m"]
ecdfs = {}


for corte in cortes:
    df = df_aux.filter((col(f"Td_rentabilidad{corte}") > -1) & (col(f"Td_rentabilidad{corte}") <= 0)).toPandas()
    df[f"Td_rentabilidad{corte}"] = df[f"Td_rentabilidad{corte}"] * 100
    data = df["Td_rentabilidad{}".format(corte)]
    if not data.empty:  
        ecdfs[corte] = sm.distributions.ECDF(data) 
        plt.figure(figsize=(7, 7))  # Crea una nueva figura
        ecdf = sm.distributions.ECDF(data)
        plt.plot(ecdf.y, ecdf.x, label="Rentabilidades Negativas {}".format(corte))
        plt.ylabel('Rentabilidad')  # Intercambia las etiquetas del eje
        plt.xlabel('Probabilidad Acumulada')
        plt.legend(loc='lower right')  # Cambia la ubicación de la leyenda para que se ajuste a los nuevos ejes
        plt.show()

# COMMAND ----------

value = -21
acum_prob = {}

for corte, ecdf in ecdfs.items():
    acum_prob[corte] = ecdf(value)
    print(f'La probabilidad acumulada para el valor {value} en el periodo {corte} es: {acum_prob[corte]}')

# COMMAND ----------

# MAGIC %md
# MAGIC ##C) Simulacion

# COMMAND ----------

from pyspark.sql.window import Window
from pyspark.sql.functions import col, when, lag, count, sum, datediff, lit, last, asc, min, max, expr
from pyspark.sql import functions as F
from functools import reduce

df_aux = spark.sql("""
                select 
                  rent.*,
                  cab.SEGMENTO,
                  cab.BANQUERO
                from analytics_inversiones.t_pdlb_rentabilidades rent
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT = rent.Td_rut
                """)

df_alerta = spark.createDataFrame([], 'i INT, ventana INT, Te_rut INT, Caida FLOAT, Fecha_Alerta DATE, Oportunidad FLOAT')

windowSpec = Window.partitionBy("Td_rut").orderBy("Tf_fecha")
alertas_list = list()
cortes = ["1m", "2m"]

for corte in cortes:
    data_corte = df_aux[(df_aux["Td_rentabilidad{}".format(corte)] < 0)]

for ventana in cortes:
  df_estables = df_aux[(df_aux["Td_rentabilidad{}".format(corte)] < 0)]
  df_aux1 = df_estables.withColumn(f"Percentage_{ventana}_nozero", when(col(f"Td_rentabilidad{ventana}") != 0, col(f"Td_rentabilidad{ventana}")).otherwise(float('nan')))
  df_aux1 = df_aux1.withColumn(f"AUM_{ventana}d", col("Td_aum_rolling") / (col(f"Td_variacion_{ventana}d") + 1))

  for i in range(-30, -15):
    # logica de oye compadre porque me haz sacado tanta plata
    df_aux2 = df_aux1.withColumn("alerta", when(col(f"Td_variacion_{ventana}d") <= i / 100, lit(1)).otherwise(0))
    df_aux2 = df_aux2.withColumn(f"Fecha_Alerta_{ventana}_{i}", when(col("alerta") == 1, col("tf_fecha")))
    df_aux2 = df_aux2.filter(col("alerta") == 1)
    df_aux4 = df_aux2.select(lit(i).alias("i"), 
                            lit(ventana).alias("ventana"), 
                            "Td_rut", 
                            col(f"Td_variacion_{ventana}d").alias("Caida"),
                            col(f"Fecha_Alerta_{ventana}_{i}").alias("Fecha_Alerta"),
                            col(f"AUM_{ventana}d").alias("AUM_prev"),
                            col(f"Td_aum").alias("AUM"),
                            (col(f"AUM_{ventana}d") - col("Td_aum")).alias("suma_oportunidad"))  
    alertas_list.append(df_aux4)

df_alerta = reduce(lambda a,b: a.union(b), alertas_list)
df_alerta.createOrReplaceTempView('df_alerta')