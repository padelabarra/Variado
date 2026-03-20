# Databricks notebook source
# MAGIC %md
# MAGIC #I) Tablon de cabeceras estables

# COMMAND ----------

# MAGIC %md
# MAGIC ## A) Lectura

# COMMAND ----------

q_cabeceras = """
  select 
    *
  FROM DL_BP_BPriv.T_AI_Cabeceras capra
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", 'data3094') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_cabeceras")

# COMMAND ----------

fuga = """
    select 
      *
    FROM DL_BP_BPriv.T_AI_DELTA_AUM_CAB
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,COLUMN_NAME=ON,LOGMECH=LDAP") \
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", fuga) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_fuga")

# COMMAND ----------

# MAGIC %sql 
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_fuga_simulation as (select * from t_pdlb_fuga);

# COMMAND ----------

# MAGIC %md
# MAGIC ## B) Simulacion

# COMMAND ----------

# MAGIC %md
# MAGIC ### B.1 Analisis

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df_estables = spark.sql("""select * from analytics_inversiones.t_pdlb_fuga_simulation""")

# Lista de cortes
cortes = ["60d", "90d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
    statistics_df = (
        df_estables
        .agg(
            avg(f"Td_variacion_{corte}").alias("mean"),
            count(f"Td_variacion_{corte}").alias("count"),
            expr(f"percentile_approx(Td_variacion_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.80, 0.9, 0.05))").alias("percentiles"),
        )
        .withColumn("corte", lit(corte))
        .select(
            "corte",
            "count",
            expr("percentiles[6]").alias("percentile_5"),
            expr("percentiles[0]").alias("percentile_10"),
            expr("percentiles[1]").alias("percentile_20"),
            expr("percentiles[2]").alias("percentile_25"),
            expr("percentiles[3]").alias("median"),
            expr("percentiles[4]").alias("percentile_80"),
            expr("percentiles[5]").alias("percentile_90"),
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
# MAGIC ###B.3 Simulacion

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_fuga_simulation limit 10;

# COMMAND ----------

from pyspark.sql.window import Window
from pyspark.sql.functions import col, when, lag, count, sum, datediff, lit, last, asc, min, max, expr
from pyspark.sql import functions as F
from functools import reduce

df_estables = spark.sql("""select * from analytics_inversiones.t_pdlb_fuga_simulation""")
df_alerta = spark.createDataFrame([], 'i INT, ventana INT, te_rut_cabecera INT, Caida FLOAT, Fecha_Alerta DATE, Oportunidad FLOAT')

windowSpec = Window.partitionBy("te_rut_cabecera").orderBy("tf_fecha")
alertas_list = list()

df_estables = df_estables.filter(col("Tf_fecha") >= '2022-08-31')
cortes = ["60d", "90d"]

for corte in cortes:
    data_corte = df_estables[(df_estables["Td_variacion_{}".format(corte)] < 0)]

for ventana in [60, 90]:
  df_estables = df_estables[(df_estables["Td_variacion_{}".format(corte)] < 0)]
  df_aux1 = df_estables.withColumn(f"Percentage_{ventana}d_nozero", when(col(f"Td_variacion_{ventana}d") != 0, col(f"Td_variacion_{ventana}d")).otherwise(float('nan')))
  df_aux1 = df_aux1.withColumn(f"AUM_{ventana}d", col("Td_aum_rolling") / (col(f"Td_variacion_{ventana}d") + 1))

  for i in range(-30, -15):
    # logica de oye compadre porque me haz sacado tanta plata
    df_aux2 = df_aux1.withColumn("alerta", when(col(f"Td_variacion_{ventana}d") <= i / 100, lit(1)).otherwise(0))
    df_aux2 = df_aux2.withColumn(f"Fecha_Alerta_{ventana}_{i}", when(col("alerta") == 1, col("tf_fecha")))
    df_aux2 = df_aux2.filter(col("alerta") == 1)
    df_aux4 = df_aux2.select(lit(i).alias("i"), 
                            lit(ventana).alias("ventana"), 
                            "te_rut_cabecera", 
                            col(f"Td_variacion_{ventana}d").alias("Caida"),
                            col(f"Fecha_Alerta_{ventana}_{i}").alias("Fecha_Alerta"),
                            col(f"AUM_{ventana}d").alias("AUM_prev"),
                            col(f"Td_aum").alias("AUM"),
                            (col(f"AUM_{ventana}d") - col("Td_aum")).alias("suma_oportunidad"))  
    alertas_list.append(df_aux4)

df_alerta = reduce(lambda a,b: a.union(b), alertas_list)
df_alerta.createOrReplaceTempView('df_alerta')

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from functools import reduce

# Ordenamos por te_rut_cabecera, ventana, i y Fecha_Alerta
windowSpec = Window.partitionBy("te_rut_cabecera", "ventana", "i").orderBy("Fecha_Alerta")

# Creamos el DataFrame con la primera Fecha_Alerta
data_first = df_alerta.withColumn("First_Fecha_Alerta", F.first("Fecha_Alerta").over(windowSpec))

# Creamos una columna que indique si la Fecha_Alerta actual es igual a la inicial o si mas tiempo
data_first = data_first.withColumn("Condicion", ((F.col("Fecha_Alerta") == F.col("First_Fecha_Alerta")) | (F.datediff(F.col("Fecha_Alerta"), F.lag("Fecha_Alerta").over(windowSpec)) >= 360)))

# Filter rows that meet conditions and update "First_Fecha_Alerta" column
data_final = data_first.filter(F.col("Condicion") == True).withColumn("First_Fecha_Alerta", F.col("Fecha_Alerta"))
data_final = data_final.dropDuplicates()
data_final.createOrReplaceTempView('data_final')
data_final.display()

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from data_final where te_rut_cabecera = 2034544 order by ventana, i

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   ventana,
# MAGIC   i,
# MAGIC   count(*) N_Alertas,
# MAGIC   count(distinct te_rut_cabecera) N_cabeceras,
# MAGIC   sum(suma_oportunidad) / 1000000000 Oportunidad_MM
# MAGIC from  data_final 
# MAGIC   where  1=1
# MAGIC   and caida > -90
# MAGIC   and ventana = 90
# MAGIC group by ventana, i
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct 
# MAGIC   cab.Tc_banquero banquero,
# MAGIC   cab.Tc_segm_cabecera,
# MAGIC   fuga.i,
# MAGIC   fuga.ventana,
# MAGIC   fuga.te_rut_cabecera,
# MAGIC   fuga.fecha_alerta,
# MAGIC   fuga.suma_oportunidad / 1000000
# MAGIC from  data_final fuga
# MAGIC left join t_pdlb_cabeceras cab 
# MAGIC   on cab.Te_cabecera = fuga.te_rut_cabecera
# MAGIC     where  fuga.caida > -90
# MAGIC     and fuga.i =-25
# MAGIC     and fuga.ventana = 90
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ### B.2 Graficos

# COMMAND ----------

rolling_aum = """
    select
        *
    from DL_BP_BPriv.P_AI_SALDOS_INV_CONS_CAB_ROLLING fuga 
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,COLUMN_NAME=ON,LOGMECH=LDAP") \
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", rolling_aum) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_rolling")

# COMMAND ----------

cabeceras_seg = """
  select 
    *
  FROM DL_BP_BPriv.T_AI_Cabeceras
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cabeceras_seg) \
    .option("user", 'pdelabo') \
    .option("password", 'data3094') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_segm")

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   aum.Te_rut_cabecera,
# MAGIC   aum.Tf_fecha, 
# MAGIC   aum.Te_aum,
# MAGIC   aum.Td_delta_mensual,
# MAGIC   aum.Te_aum_rolling_prev,
# MAGIC   segm.Tc_segm_cabecera, 
# MAGIC   segm.Tc_banquero
# MAGIC from t_pdlb_rolling aum
# MAGIC left join t_pdlb_segm segm
# MAGIC   on aum.te_rut_cabecera = segm.Te_cabecera

# COMMAND ----------

!pip install --upgrade matplotlib

# COMMAND ----------

# MAGIC %md
# MAGIC #### i) Boxplot

# COMMAND ----------

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
fontManager.addfont(path)
prop = FontProperties(fname=path)
sns.set(font=prop.get_name())
sns.set_style(rc = {'axes.facecolor': '#f5f5f5'})

df = spark.sql("""
                select 
                  aum.Pe_rut_cabecera   as Rut_Cabecera,
                  aum.Pf_fecha          as Fecha, 
                  aum.Pd_aum_rolling    as AuM,
                  segm.Tc_segm_cabecera as Segmento, 
                  segm.Tc_banquero, 
                  (case 
                    when LAG(aum.Pd_aum, 30, 0) over (partition by aum.Pe_rut_cabecera order by aum.Pf_fecha desc) <> 0 then 
                    aum.Pd_aum / LAG(aum.Pd_aum, 30, 0) over (partition by aum.Pe_rut_cabecera order by aum.Pf_fecha desc) - 1
                    else 0
                  end)*100 as Monthly_change
                from t_pdlb_rolling aum
                left join t_pdlb_segm segm
                  on aum.pe_rut_cabecera = segm.Te_cabecera""")

# Filtramos el ultimo año 
pdf = df.filter(col("Fecha") >= '2022-08-31').toPandas()

# Get unique "segmento" categories, remove None values and sort them alphabetically
segmento_values = pdf["Segmento"].unique()
segmento_order = sorted(value for value in segmento_values if value is not None)

palette = {
    'DIRECTO CORE': "#7fb8e6", 
    'DIRECTO UPPER': "#016fb9",
    'AFLUENTE': "#ffbb00", 
    'SFO': "#00bb5e",
    'MFO': "#ff9800"
}

plt.figure(figsize=(20,8))
fig = sns.boxplot(data=pdf, y="Monthly_change", x="Segmento", palette=palette, order=segmento_order)

plt.xlabel('Segmento Midas')
plt.ylabel('Porcentaje de Variacion Mensual \n Ultimos 12m')
plt.ylim(-50, 50)

plt.show(fig)

# COMMAND ----------

# Lista de cortes
cortes = ["1d", "7d","30d", "60d", "90d", "180d", "360d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte y segmento
for segmento in df.select("segmento").distinct().rdd.flatMap(lambda x: x).collect():
    segmento_df = df.filter(df.segmento == segmento)  # Filtra el DataFrame por el segmento actual
    
    for corte in cortes:
        statistics_df = (
            segmento_df
            .agg(
                avg(f"Percentage_{corte}").alias("mean"),
                expr(f"percentile_approx(Percentage_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75, 0.9))").alias("percentiles"),
                expr(f"percentile_approx(Percentage_{corte}, 0.25) - 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("lower_fence"),
                expr(f"percentile_approx(Percentage_{corte}, 0.75) + 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("upper_fence")
            )
            .withColumn("corte", lit(corte))
            .withColumn("segmento", lit(segmento))
            .select(
                "segmento",
                "corte",
                "mean",
                expr("percentiles[0]").alias("percentile_10"),
                expr("percentiles[1]").alias("percentile_20"),
                expr("percentiles[2]").alias("percentile_25"),
                expr("percentiles[3]").alias("median"),
                expr("percentiles[4]").alias("percentile_75"),
                expr("percentiles[5]").alias("percentile_90"),
                "lower_fence",
                "upper_fence"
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
# MAGIC #### ii) Probabilidad Acumulada

# COMMAND ----------

delta = """
  select 
    *
  FROM DL_BP_BPriv.T_AI_DELTA_AUM_CAB
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", delta) \
    .option("user", 'pdelabo') \
    .option("password", 'data3094') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_delta")

# COMMAND ----------

import pandas as pd
import numpy as np
import seaborn as sns
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.distributions.empirical_distribution import ECDF

df_estables = spark.sql("""select
                          Te_rut_cabecera,
                          Tf_fecha,
                          Td_variacion_60d*100 as Td_variacion_60d,
                          Td_variacion_90d*100 as Td_variacion_90d
                        from t_pdlb_delta""")
df_estables = df_estables.filter(col("Tf_fecha") >= '2022-08-31').toPandas()

cortes = ["60d", "90d"]

for corte in cortes:
    data_corte = df_estables[(df_estables["Td_variacion_{}".format(corte)] < 0)]
    data = data_corte["Td_variacion_{}".format(corte)]
    if not data.empty:  
        plt.figure(figsize=(7, 7))  # Crea una nueva figura
        ecdf = sm.distributions.ECDF(data)
        plt.plot(ecdf.y, ecdf.x, label="Porcentaje {}".format(corte))  # Intercambia las variables x e y
        plt.ylabel('Porcentaje de Variación')  # Intercambia las etiquetas del eje
        plt.xlabel('Probabilidad Acumulada')
        plt.legend(loc='upper right')  # Cambia la ubicación de la leyenda para que se ajuste a los nuevos ejes
        plt.show()

# COMMAND ----------

df_estables = spark.sql("""select
                          Te_rut_cabecera,
                          Tf_fecha,
                          Td_variacion_60d*100 as Td_variacion_60d,
                          Td_variacion_90d*100 as Td_variacion_90d
                        from t_pdlb_delta""")
df_estables = df_estables.filter(col("Tf_fecha") >= '2022-08-31')

# Lista de cortes
cortes = ["60d", "90d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
    df_estables = df_estables.filter(col(f"Td_variacion_{corte}") < 0)
    statistics_df = (
        df_estables
        .agg(
            avg(f"Td_variacion_{corte}").alias("mean"),
            count(f"Td_variacion_{corte}").alias("count"),
            expr(f"percentile_approx(Td_variacion_{corte}, array(0.1, 0.20, 0.50, 0.80, 0.9, 0.05))").alias("percentiles"),
        )
        .withColumn("corte", lit(corte))
        .select(
            "corte",
            "count",
            expr("percentiles[0]").alias("percentile_10"),
            expr("percentiles[1]").alias("percentile_20"),
            expr("percentiles[2]").alias("median"),
            expr("percentiles[3]").alias("percentile_80"),
            expr("percentiles[4]").alias("percentile_90"),
            expr("percentiles[5]").alias("percentile_05"),
        )
    )
    statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

39263/279

# COMMAND ----------

26858/279

# COMMAND ----------

# MAGIC %md
# MAGIC ####iii) Histograma

# COMMAND ----------

delta_aum = """
  select 
    *
  FROM DL_BP_BPriv.T_AI_AUM_CAB_DELTA
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", delta_aum) \
    .option("user", 'pdelabo') \
    .option("password", 'data3094') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_auxiliar")

# COMMAND ----------

# filtrar los outliers con 2STD
df_estables = spark.sql("""select
                          Te_rut_cabecera,
                          Tf_fecha,
                          Td_delta_mensual
                        from t_pdlb_auxiliar""")

# Plotting the actual distribution of the data
plt.figure(figsize=(20,15))
plt.xticks(fontsize = 10)
plt.xticks(ticks=[-100, -80, -60, -40, -20, 0, 20, 40, 60, 80 , 100], fontsize = 10)

g1 = sns.histplot(data=df_estables["Td_delta_mensual"], kde=True, alpha=0.5, color = 'red', bins=50)
g1.set(yticklabels=[])
g1.set(ylabel=None)
g1.set(xlabel=None)
g1.tick_params(axis='both', labelsize=20)
plt.show()
print(list_filter)
print(list_gen) 