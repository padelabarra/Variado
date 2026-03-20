# Databricks notebook source
# MAGIC %md
# MAGIC #I) Inicializacion

# COMMAND ----------

import numpy as np
import matplotlib as plt
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import statsmodels.api as sm
import xgboost as xgb
import seaborn as sns
from matplotlib import font_manager as fm
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR

# COMMAND ----------

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

# COMMAND ----------

def createHistplot(df, var, font_size=25, percentil=[20, 40, 60, 80, 100], my_palette = ['#007ed2', '#009539', '#0360a0'], figsize=(20,15)):
  """
  Crear histograma con percentiles en la grafica marcados y los valores representativos de dichos valores
  """
  df[var] = df[var].astype(float)
  fig, axs = plt.subplots(1,1, figsize=figsize)

  axs = sns.histplot(data=df, x=var, kde=True, alpha=0.5, color = my_palette[0])
  percentiles = np.percentile(df[var], percentil)

  # Get y limit to place percentile values nicely
  y_max = axs.get_ylim()[1]

  for idx, p in enumerate(percentiles):
    axs.axvline(p, c = my_palette[2], linewidth = 2, linestyle = 'dashed')
    axs.text(p, y_max * 0.95, str(round(p, 2)), horizontalalignment='left',color='black', size = font_size)

  axs.set_ylabel("", fontsize = font_size)
  axs.set_xlabel("", fontsize = font_size)  
  axs.set_title(var, fontsize=font_size) 
  axs.tick_params(axis='y', labelsize=font_size)
  axs.tick_params(axis='x', labelsize=font_size)
  plt.show()

def upDataFromDatabricksv2(dataframe, table, user, password):
  """
  Data desde Databricks a teradata
  """
  try :
      dataframe.write.format("jdbc")\
      .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,COLUMN_NAME=ON")\
      .option("driver", "com.teradata.jdbc.TeraDriver") \
      .option("dbtable", table) \
      .option("user", user) \
      .option("password", password) \
      .option("numPartitions", 5) \
      .option("truncate", True) \
      .mode('overwrite')\
      .save()
      responseDatabricks = "Datos Cargados en Teradata, tabla : {}".format(table)
      return responseDatabricks
  except Exception as e:
      raise Exception(str(e))

def readDataFromTeradata(query, table, user, password):
  """
  Leer datos desde teradata a Databricks para su uso
  """
  sdf = spark.read \
      .format("jdbc") \
      .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
      .option("driver", "com.teradata.jdbc.TeraDriver") \
      .option("query", query) \
      .option("user", user) \
      .option("password", password) \
      .option("numPartitions", 8) \
      .load()
  sdf.write.format("delta").mode('overwrite').saveAsTable(table)
  return "Tabla creada"

def createHistplotbySegmento(df, segmento, var, font_size=25, percentil=[20, 40, 60, 80, 100], my_palette=['#007ed2', '#009539', '#0360a0'], figsize=(20,15), plots = (2,2)):
    fig, axs = plt.subplots(plots[0], plots[1], figsize=figsize)
    axs = axs.flatten() # Para facilitar la iteracion

    df[var] = df[var].astype(float)
    segmentos = df[segmento].unique()

    for ax, seg in zip(axs, segmentos):
        data_seg = df[df[segmento] == seg]
        sns.histplot(data=data_seg, x=var, kde=True, alpha=0.5, color=my_palette[0], ax=ax)
        percentiles = np.percentile(data_seg[var], percentil)

        y_max = ax.get_ylim()[1]
        for idx, p in enumerate(percentiles):
            ax.axvline(p, color=my_palette[2], linewidth=2, linestyle='dashed')
            ax.text(p, y_max * 0.95, str(round(p, 2)), horizontalalignment='left',color='black', size = font_size)


        ax.set_ylabel("")
        ax.set_xlabel("")  
        ax.set_title(f'{var} - {seg}', fontsize=font_size) 
        ax.tick_params(axis='y', labelsize=font_size)
        ax.tick_params(axis='x', labelsize=font_size)

    plt.tight_layout()
    plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC #II) Analisis

# COMMAND ----------

query = """
SELECT
	odp.If_fecha_ref,
   	odp.Ie_cabecera,
	wcbt.SEGMENTO as Ic_segmento,
	SUM(odp.Ie_monto_clp)		as Monto_CLP
FROM DL_BP_BPriv.I_AI_BPR_ODP_RECIBIDAS odp
INNER JOIN WM_CABECERAS_BPR_TEST wcbt 
	ON odp.Ie_rut = wcbt.RUT
WHERE 
	odp.If_fecha_Ref between cast('2023-03-31' as date) and cast('2024-03-31' as date)
 group by 1,2,3
"""
readDataFromTeradata(query, "t_pdlb_alertas_bp_odp_recibidas_v0", "pdelabo", "Bancobci")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC --  COALESCE(Ic_segmento, "SIN SEGMENTO") as Ic_segmento,
# MAGIC   COUNT(DISTINCT Ie_cabecera),
# MAGIC   COUNT(*),
# MAGIC   AVG(Monto_CLP),
# MAGIC   MEDIAN(Monto_CLP),
# MAGIC   SUM(Monto_CLP)
# MAGIC from t_pdlb_alertas_bp_odp_recibidas_v0
# MAGIC where Ie_cabecera not in (15385628) 
# MAGIC --group by 1
# MAGIC order by 1 asc

# COMMAND ----------

df = spark.sql("""select 
                If_fecha_ref, 
                Ie_cabecera, 
                COALESCE(Ic_segmento, "SIN SEGMENTO") as Ic_segmento,
                log10(Monto_CLP) Monto_CLP 
                from t_pdlb_alertas_bp_odp_recibidas_v0
                where Ie_cabecera not in (15385628) 
                """).toPandas()

percentiles = [20,40,50,60,80,100]
figsize = (30,20)

createHistplot(df, "Monto_CLP", percentil= percentiles, figsize=figsize, font_size=30)
createHistplotbySegmento(df, "Ic_segmento", "Monto_CLP", percentil= [25,50,75,100], figsize=(30,30), plots=(3,2))

# COMMAND ----------

print(pow(10, 7.33), pow(10, 7.65), pow(10, 7), pow(10, 8.8), pow(10, 7.5), pow(10, 6.8))

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   odp.Ie_cabecera,
# MAGIC   count (distinct odp.If_fecha_ref)
# MAGIC from t_pdlb_alertas_bp_odp_recibidas_v0 odp
# MAGIC group by 1
# MAGIC having count (distinct odp.If_fecha_ref) > 30

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   odp.Ie_cabecera,
# MAGIC   count (distinct odp.If_fecha_ref)
# MAGIC from t_pdlb_alertas_bp_odp_recibidas_v0 odp
# MAGIC group by 1

# COMMAND ----------

query = """
SELECT
  *
from DL_BP_BPriv.T_AI_ODP_SEMANALES
"""
readDataFromTeradata(query, "t_pdlb_alertas_bp_odp_recibidas", "pdelabo", "Bancobci")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC Ie_cabecera,
# MAGIC Ic_segmento,
# MAGIC Ic_banquero,
# MAGIC Nombre_cabecera,
# MAGIC log10(SUM(Monto_clp)) as Suma,
# MAGIC log10(AVG(Monto_clp))  as Prom,
# MAGIC log10(MEDIAN(Monto_clp)) as Mediana,
# MAGIC COUNT(*) as N
# MAGIC from t_pdlb_alertas_bp_odp_recibidas
# MAGIC
# MAGIC group by 1,2,3,4
# MAGIC having COUNT(*) >=50

# COMMAND ----------

query = """
SELECT 
	*
FROM DL_BP_BPriv.T_AI_ODP_SEMANALES
"""
readDataFromTeradata(query, "t_pdlb_alertas_bpr_odp_semanal", "pdelabo", "teradata")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from t_pdlb_alertas_bpr_odp_semanal limit 10;

# COMMAND ----------

df = spark.sql("""
select 
  Ic_banquero  as Banquero,
  gerente,
  Valor,
  Promedio,
  Mediana,
  cast(Oportunidad_median / 1000000 as float) as Oportunidad
FROM t_pdlb_alertas_bpr_odp_semanal
order by 2
""").toPandas()

palette = {"Numero Alertas": "#0360a0", "Numero Clientes": "#c9101c", "Oportunidad":"#00953a"}

font_size = 35
plt.figure(figsize=(40,20))
barplot = sns.barplot(data=df, x='Banquero', y='Mediana', hue='Valor', palette=palette)

# Cambiamos el tamaño de la letra de los ejes
plt.xticks(fontsize=font_size, rotation=90) # Eje X
plt.yticks(fontsize=font_size) # Eje Y
plt.xlabel("")
plt.ylabel("")

# Cambiamos el tamaño de la letra de la leyenda
plt.legend(fontsize=font_size, loc='upper left')

# Mostramos el gráfico
plt.show()

# font_size = 35
# plt.figure(figsize=(40,20))
# barplot = sns.barplot(data=df, x='Banquero', y='Oportunidad', c="#c9101c")

# # Cambiamos el tamaño de la letra de los ejes
# plt.xticks(fontsize=font_size, rotation=90) # Eje X
# plt.yticks(fontsize=font_size) # Eje Y
# plt.xlabel("")
# plt.ylabel("")

# # Cambiamos el tamaño de la letra de la leyenda
# plt.legend(fontsize=font_size, loc='upper left')

# # Mostramos el gráfico
# plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #III) Saldos Vista

# COMMAND ----------

query = """
-- Alerta
SELECT 	
	fechas.Tf_fecha,
	fechas.Tc_moneda,
	SUM(odp.Te_monto)				as Te_monto_odp,
	SUM(odp.Te_monto_clp)		as Te_monto_odp_clp,
	SUM(odp.Te_rut)					as Te_n_ruts_odp,
	SUM(odp.Te_cabecera)		as Te_n_hh_odp,
	SUM(ctas.Te_monto)			as Te_monto_odp_sv,
	SUM(ctas.Te_monto_clp)	as Te_monto_odp_sv_clp,
	SUM(ctas.Te_rut)				as Te_n_ruts_odp_sv,
	SUM(ctas.Te_cabecera)		as Te_n_hh_odp_sv
FROM  Vector_Fechas fechas
LEFT JOIN DL_BP_BPriv.T_AI_BPR_ODP_RECIBIDAS_CONS odp
	ON fechas.Tf_fecha = odp.Tf_fecha
	AND fechas.Tc_moneda = odp.Tc_moneda
LEFT JOIN DL_BP_BPriv.T_AI_BPR_ODP_RECIBIDAS_CTAS_CONS ctas
	ON fechas.Tf_fecha = ctas.Tf_fecha
	AND fechas.Tc_moneda = ctas.Tc_moneda
GROUP BY 1, 2
--ORDER BY 1 desc, 2 desc
"""

readDataFromTeradata(query, "t_pdlb_alertas_bp_odp_sv2", "pdelabo", "Bancobci")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   *
# MAGIC FROM t_pdlb_alertas_bp_odp_sv2

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   *
# MAGIC FROM t_pdlb_alertas_bp_odp_sv2
# MAGIC where Tc_moneda <> 'USD'
# MAGIC       and Te_monto_odp is not null

# COMMAND ----------

query = """
SELECT
	Tc_moneda,
	tf_fecha,
	te_rut,
	te_cabecera,
	SUM(Te_monto)   as Monto_sv,
	SUM(Ie_monto)   as Monto_journey,
	SUM(Te_monto_clp) as Monto_clp_sv,
	SUM(Ie_monto_clp) as Monto_clp_journey
FROM (SELECT 
	event_id.Te_event_id,
	event_id.Tc_moneda,
	event_id.tf_fecha,
	event_id.te_rut,
	event_id.te_cabecera,
	tdm.Te_monto,
	odp.Ie_monto,
	tdm.Te_monto_clp,
	odp.Ie_monto_clp
FROM DL_BP_BPriv.T_AI_vector_event_id event_id
LEFT JOIN DL_BP_BPriv.T_AI_ODP_Recibidas_event_tdm tdm
	on event_id.Te_event_id = tdm.Te_event_id
LEFT JOIN DL_BP_BPriv.I_AI_BPR_ODP_RECIBIDAS	odp 
	on event_id.Te_event_id = odp.Ie_event_id
	and odp.if_fecha_Ref between cast('2023-03-31' as date) and cast('2024-03-31' as date)
)A
group by 1,2,3,4
"""

readDataFromTeradata(query, "t_pdlb_alertas_bp_odp_sv3", "pdelabo", "teradata")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   *
# MAGIC FROM t_pdlb_alertas_bp_odp_sv3
# MAGIC where Monto_clp_sv is null and Monto_clp_journey is not null

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   *
# MAGIC FROM t_pdlb_alertas_bp_odp_sv3
# MAGIC where Monto_clp_sv is not null and Monto_clp_journey is null

# COMMAND ----------

# MAGIC %md
# MAGIC #IV) Simulacion

# COMMAND ----------

query = """
SELECT
	ODP.Te_week_start ,
	ODP.If_fecha_ref ,
	ODP.Ie_cabecera,
	ODP.Ic_segmento,
	ODP.Ic_banquero,
	SUM(ODP.Monto_CLP) as Monto_CLP
FROM DL_BP_BPriv.T_AI_ODP_SEMANALES ODP
GROUP BY 1,2,3,4,5
"""
readDataFromTeradata(query, "t_pdlb_alertas_bpr_odp_analisis_semanalv2", "pdelabo", "teradata")

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import coalesce, avg, countDistinct, col, sum, expr

filtros = [i for i in range(0, 250, 10)]
sdf = spark.sql(f"""
        select
              0      as Te_filtro,
              Tc_segmento,
              avg(n_hh)         Te_avg_n_hh,
              median(n_hh)   Te_median_n_hh,
              SUM(n_hh)        Te_sum_n_hh,
              avg(n_alertas)   Te_avg_n_alertas,
              median(n_alertas)   Te_median_n_alertas,
              max(N_alertas)      Te_max_n_alertas,
              max(n_hh)              Te_max_n_hh
        from (
        SELECT 
            Te_week_start,
            COALESCE(Ic_segmento, "SIN SEGMENTO") as Tc_segmento,
            COUNT(DISTINCT Ie_cabecera) as N_HH,
            COUNT(DISTINCT Ie_rut) as N_cli,
            COUNT(*) as N_alertas,
            AVG(Monto_CLP) as Te_monto_prom_clp,
            SUM(Monto_CLP) as Te_monto_suma_clp
        FROM t_pdlb_alertas_bpr_odp_analisis_semanalv2
        where Monto_CLP > 0
        GROUP BY 1, 2)A
        group by 2
        """)
# Inicializas tus almacenamientos
almacenamiento_df = spark.createDataFrame([], sdf.schema)

for filtro in filtros:
  df = spark.sql(f"""
          select
              {filtro}      as Te_filtro,
              Tc_segmento,
              cast(avg(n_hh) as float) Te_avg_n_hh,
              median(n_hh)   Te_median_n_hh,
              SUM(n_hh)        Te_sum_n_hh,
              cast(avg(n_alertas) as float)   Te_avg_n_alertas,
              median(n_alertas)   Te_median_n_alertas,
              max(N_alertas)      Te_max_n_alertas,
              max(n_hh)              Te_max_n_hh
          from (
          SELECT 
              Te_week_start,
              COALESCE(Ic_segmento, "SIN SEGMENTO") as Tc_segmento,
              COUNT(DISTINCT Ie_cabecera) as N_HH,
              COUNT(DISTINCT Ie_rut) as N_cli,
              COUNT(*) as N_alertas,
              AVG(Monto_CLP) as Te_monto_prom_clp,
              SUM(Monto_CLP) as Te_monto_suma_clp
          FROM t_pdlb_alertas_bpr_odp_analisis_semanalv2
          where Monto_CLP > {filtro}*1000000
          GROUP BY 1, 2)A
          group by 2
          """)

  # Unir el resultado al dataframe de almacenamiento 
  almacenamiento_df = almacenamiento_df.union(df)

# Ve el resultado
almacenamiento_df.display()

# COMMAND ----------

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

# Convertir tu DataFrame de Spark a un DataFrame de Pandas
almacenamiento_pandas_df = almacenamiento_df.toPandas()
total_valores_df = almacenamiento_pandas_df.groupby('Te_filtro', as_index=False)['Te_avg_n_alertas'].sum()
total_hh_df = almacenamiento_pandas_df.groupby('Te_filtro', as_index=False)['Te_avg_n_hh'].sum()

font_size = 30
my_palette = ["#016fb9", "#ef3642", "#ffd800", "#009539", "#01416d", "#390c0f"]

# Dibujar la línea en Seaborn
plt.figure(figsize=(30,20))
sns.lineplot(data=almacenamiento_pandas_df, x='Te_filtro', y='Te_avg_n_alertas', hue='Tc_segmento', marker='o', palette=my_palette)

for index, row in total_valores_df.iterrows():
  if row['Te_filtro'] in (20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220):
    plt.annotate('{:.0f}'.format(round(row['Te_avg_n_alertas'], 0)), xy=(row['Te_filtro'], 20), fontsize=font_size+5, c=my_palette[0])

for index, row in total_hh_df.iterrows():
  if row['Te_filtro'] in (20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220):
    plt.annotate('{:.0f}'.format(round(row['Te_avg_n_hh'], 0)), xy=(row['Te_filtro'], 15), fontsize=font_size+5, c=my_palette[1])

plt.axvline(100, color='black', linestyle='--') 

# Establecer las etiquetas del gráfico
plt.title('Cantidad de Alertas', fontsize=font_size)
plt.xlabel('Filtro (MM CLP)', fontsize=font_size) 
plt.ylabel('', fontsize=font_size) 
plt.tick_params(axis='y', labelsize=font_size)
plt.tick_params(axis='x', labelsize=font_size)
plt.legend(fontsize=font_size, loc='upper left')

# Mostrar el gráfico
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##c. Alertas por Banquero semanales

# COMMAND ----------

# MAGIC %sql
# MAGIC drop week_end, gerente, nombre_cabecera, ic_moneda, ie_rut, monto from t_pdlb_alertas_bpr_odp_analisis_semanalv2

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC     Ic_banquero,
# MAGIC     round(cast(avg(n_hh) as float), 0) Te_avg_n_hh,
# MAGIC     median(n_hh)   Te_median_n_hh,
# MAGIC     SUM(n_hh)        Te_sum_n_hh,
# MAGIC     round(cast(avg(n_alertas) as float), 0)   Te_avg_n_alertas,
# MAGIC     median(n_alertas)   Te_median_n_alertas,
# MAGIC     SUM(n_alertas)      Te_sum_n_alertas,
# MAGIC     max(N_alertas)      Te_max_n_alertas,
# MAGIC     max(n_hh)              Te_max_n_hh,
# MAGIC     sum(Te_monto_suma_clp) Te_sum_monto_clp
# MAGIC from (
# MAGIC   SELECT 
# MAGIC       Te_week_start,
# MAGIC       Ic_banquero,
# MAGIC       COUNT(DISTINCT Ie_cabecera) as N_HH,
# MAGIC       COUNT(*) as N_alertas,
# MAGIC       AVG(Monto_CLP) as Te_monto_prom_clp,
# MAGIC       SUM(Monto_CLP) as Te_monto_suma_clp
# MAGIC   FROM t_pdlb_alertas_bpr_odp_analisis_semanalv2
# MAGIC   where Monto_CLP > 100*1000000
# MAGIC GROUP BY 1, 2)A
# MAGIC group by 1

# COMMAND ----------

df = spark.sql("""
select
    Ic_banquero as Banquero,
    'N - Alertas' as Variable,
    median(n_alertas)   Valor
from (
  SELECT 
      Te_week_start,
      Ic_banquero,
      COUNT(DISTINCT Ie_cabecera) as N_HH,
      COUNT(*) as N_alertas,
      AVG(Monto_CLP) as Te_monto_prom_clp,
      SUM(Monto_CLP) as Te_monto_suma_clp
  FROM t_pdlb_alertas_bpr_odp_analisis_semanalv2
  where Monto_CLP > 50*1000000
GROUP BY 1, 2)A
group by 1

UNION ALL 

select
    Ic_banquero as Banquero,
    'N - Households' as Variable,
    median(n_hh)   Valor
from (
  SELECT 
      Te_week_start,
      Ic_banquero,
      COUNT(DISTINCT Ie_cabecera) as N_HH,
      COUNT(*) as N_alertas,
      AVG(Monto_CLP) as Te_monto_prom_clp,
      SUM(Monto_CLP) as Te_monto_suma_clp
  FROM t_pdlb_alertas_bpr_odp_analisis_semanalv2
  where Monto_CLP > 50*1000000
GROUP BY 1, 2)A
group by 1
""").toPandas()

# Separa los dataframes basados en las variables
df_alertas = df[df['Variable'] == 'N - Alertas']
df_households = df[df['Variable'] == 'N - Households']
df_alertas = df_alertas.sort_values(by='Valor', ascending=True)

# Concatena los dataframes de nuevo
df = pd.concat([df_alertas, df_households])
palette = {"N - Alertas": "#0360a0", "N - Households": "#c9101c"}

font_size = 35
plt.figure(figsize=(35,20))
barplot = sns.barplot(data=df, x='Banquero', y='Valor', hue='Variable', palette=palette)

for p in barplot.patches:
    if p.get_height() > 0: # Esto evita los problemas con barras sin valor
        barplot.annotate(
            format(p.get_height(), '.0f'), 
            (p.get_x() + p.get_width() / 2., p.get_height()), 
            ha = 'center', 
            va = 'center', 
            xytext = (0, 10), 
            textcoords = 'offset points', 
            fontsize = font_size
        )


# Cambiamos el tamaño de la letra de los ejes
plt.xticks(fontsize=font_size, rotation=90) # Eje X
plt.yticks(fontsize=font_size) # Eje Y
plt.xlabel("") # Eje Y
plt.ylabel("") # Eje Y

# Cambiamos el tamaño de la letra de la leyenda
plt.legend(fontsize=font_size)

# Mostramos el gráfico
plt.show()