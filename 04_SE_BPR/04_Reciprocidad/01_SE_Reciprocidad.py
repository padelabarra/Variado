# Databricks notebook source
# MAGIC %md
# MAGIC #Inicializacion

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

# MAGIC %sql
# MAGIC select
# MAGIC --  t.target_segmento                 as `Segmento`,
# MAGIC   count(distinct t.target_cabecera) as N_hh,
# MAGIC   AVG(t.Td_deuda_sf_avg3m),
# MAGIC   MEDIAN(t.Td_deuda_sf_avg3m),
# MAGIC   pow(10,AVG(t.Td_deuda_sf_avg3m)),
# MAGIC   pow(10,MEDIAN(t.Td_deuda_sf_avg3m)),
# MAGIC   pow(10,8.63)
# MAGIC FROM  analytics_inversiones.t_ai_bp_se_vinculacion t
# MAGIC --group by 1

# COMMAND ----------

# MAGIC %sql
# MAGIC select count(*), count(distinct Target_Cabecera) from analytics_inversiones.t_pdlb_se_aum_potencial where Td_porc_sow > 0 and Target_Periodo = 202402
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC --select * from analytics_inversiones.T_AI_BP_SE_VINCULACION limit 10;
# MAGIC select 
# MAGIC count(*)  pca.Tc_segmento,
# MAGIC   median(Td_deuda_bci_avg3m / Td_deuda_sf_avg3m) 
# MAGIC from analytics_inversiones.t_pdlb_vinculacion_bpr pca
# MAGIC where pca.Te_periodo_ref = 202311
# MAGIC group by 1;

# COMMAND ----------

# MAGIC %md
# MAGIC #A. Nuevo analisis

# COMMAND ----------

# MAGIC %sql
# MAGIC                       select *
# MAGIC                       from analytics_inversiones.t_pdlb_se_aum_potencial aum
# MAGIC                       where 
# MAGIC                         aum.Target_Periodo = 202402

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC                       select 
# MAGIC                         Target_Segmento   as  Segmento,
# MAGIC                         Target_Cabecera   as  Cabecera,
# MAGIC                         AUM        as  `AUM`,
# MAGIC                         aum.Td_porc_sow as `SOW Deuda`,
# MAGIC                         AUM / aum.AUM_Potencial_Corregido as `SOW Inversiones`
# MAGIC                       from analytics_inversiones.t_pdlb_se_aum_potencial aum
# MAGIC                       where 
# MAGIC                         aum.Target_Periodo = 202402
# MAGIC                         and aum.Td_porc_sow >= 0.3
# MAGIC                         and (aum.AUM / aum.AUM_Potencial_Corregido <=0.3)

# COMMAND ----------

df_scatter = spark.sql("""
                      select 
                        Target_Segmento   as  Segmento,
                        Target_Cabecera   as  Cabecera,
                        AUM        as  `AUM`,
                        aum.Td_porc_sow as `SOW Deuda`,
                        AUM / aum.AUM_Potencial_Corregido as `SOW Inversiones`
                      from analytics_inversiones.t_pdlb_se_aum_potencial aum
                      where 
                        aum.Target_Periodo = 202402
                      """).toPandas()

font_size = 50
plt.rcParams['font.size'] = font_size

# Creamos una grilla 1x2 para los subplots
fig, ax = plt.subplots(1, 1, figsize=(20, 17))
sns.scatterplot(x="SOW Deuda", y="SOW Inversiones", data=df_scatter, ax=ax, s=font_size)
ax.set_xlabel("SOW Deuda", fontsize=font_size)
ax.set_ylabel("SOW Inversiones", fontsize=font_size)
ax.tick_params(axis='x', labelsize=font_size)
ax.tick_params(axis='y', labelsize=font_size)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##0. Factores Reciprocidad

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace table analytics_inversiones.t_ai_bpr_factores_reciprocidad as (
# MAGIC select 
# MAGIC   Tc_segmento,
# MAGIC   median(Te_reciprocidad) as Te_reciprocidad
# MAGIC from (
# MAGIC     select
# MAGIC       t.Target_Cabecera,
# MAGIC       coalesce(cab.segmento, "SIN SEGMENTO") as Tc_segmento,
# MAGIC       (pow(10, t.Td_saldo_vista) + t.aum) / pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Te_reciprocidad
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     WHERE
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC       and t.AUM/t.AUM_Potencial_Corregido >= 0.3
# MAGIC       and t.Td_porc_sow >= 0.3
# MAGIC --      and t.Principalidad = 1
# MAGIC       )A
# MAGIC group by 1
# MAGIC union all 
# MAGIC select 
# MAGIC   'Banca',
# MAGIC   median(Te_reciprocidad) as Te_reciprocidad
# MAGIC from (
# MAGIC     select
# MAGIC       t.Target_Cabecera,
# MAGIC       coalesce(cab.segmento, "SIN SEGMENTO") as Tc_segmento,
# MAGIC       (pow(10, t.Td_saldo_vista) + t.aum) / pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Te_reciprocidad
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     WHERE
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC       and t.AUM/t.AUM_Potencial_Corregido >= 0.3
# MAGIC       and t.Td_porc_sow >= 0.3
# MAGIC --      and t.Principalidad = 1
# MAGIC       )A
# MAGIC group by 1
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_ai_bpr_factores_reciprocidad;

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   'Banca',
# MAGIC   median(Te_reciprocidad) as Te_reciprocidad,
# MAGIC   count(distinct Target_Cabecera)
# MAGIC from (
# MAGIC     select
# MAGIC       t.Target_Cabecera,
# MAGIC       coalesce(cab.segmento, "SIN SEGMENTO") as Tc_segmento,
# MAGIC       (pow(10, t.Td_saldo_vista) + t.aum) / pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Te_reciprocidad
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     WHERE
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC       and t.AUM/t.AUM_Potencial_Corregido >= 0.3
# MAGIC       and t.Td_porc_sow >= 0.3
# MAGIC       and t.Principalidad = 1
# MAGIC       )A
# MAGIC group by 1

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   segmento,
# MAGIC   count(distinct target_cabecera),
# MAGIC   median(Te_saldo + AUM),
# MAGIC   median(deuda_bci),
# MAGIC   round(median(Te_reciprocidad), 1),
# MAGIC   median(Vinculacion_potencial)
# MAGIC from (
# MAGIC     select
# MAGIC       t.Target_Cabecera,
# MAGIC       coalesce(cab.segmento, "SIN SEGMENTO") as segmento,
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Deuda_BCI,
# MAGIC       t.AUM,
# MAGIC       t.AUM_Potencial_Corregido,
# MAGIC       t.Td_porc_sow,
# MAGIC       pow(10, t.Td_deuda_sf_avg3m) as Td_deuda_sf_avg3m,
# MAGIC       pow(10,t.Td_saldo_vista) as Te_saldo,
# MAGIC       (pow(10, t.Td_saldo_vista) + t.aum) / pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Te_reciprocidad,
# MAGIC       t.Vinculacion_potencial
# MAGIC     FROM analytics_inversiones.t_ai_se_brp_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     WHERE
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC       and t.AUM/t.AUM_Potencial_Corregido >= 0.3
# MAGIC       and t.Td_porc_sow >= 0.3
# MAGIC       )A
# MAGIC group by 1
# MAGIC union all 
# MAGIC select 
# MAGIC   'x',
# MAGIC   count(distinct target_cabecera),
# MAGIC   median(Te_saldo + AUM),
# MAGIC   median(deuda_bci),
# MAGIC   round(median(Te_reciprocidad), 1),
# MAGIC   median(Vinculacion_potencial)
# MAGIC from (
# MAGIC     select
# MAGIC       t.Target_Cabecera,
# MAGIC       coalesce(cab.segmento, "SIN SEGMENTO") as segmento,
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Deuda_BCI,
# MAGIC       t.AUM,
# MAGIC       t.AUM_Potencial_Corregido,
# MAGIC       t.Td_porc_sow,
# MAGIC       pow(10, t.Td_deuda_sf_avg3m) as Td_deuda_sf_avg3m,
# MAGIC       pow(10,t.Td_saldo_vista) as Te_saldo,
# MAGIC       (pow(10, t.Td_saldo_vista) + t.aum) / pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Te_reciprocidad,
# MAGIC       t.Vinculacion_potencial
# MAGIC     FROM analytics_inversiones.t_ai_se_brp_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     WHERE
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC       and t.AUM/t.AUM_Potencial_Corregido >= 0.3
# MAGIC       and t.Td_porc_sow >= 0.3
# MAGIC       )A
# MAGIC group by 1
# MAGIC order by 1

# COMMAND ----------

# MAGIC %md
# MAGIC ##i. Sin Inversiones

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   A.tramo,
# MAGIC   COUNT(DISTINCT Target_Cabecera),
# MAGIC   SUM(A.Deuda_BCI),
# MAGIC   AVG(A.Td_porc_sow)                    as SOW,
# MAGIC   SUM(A.AUM_Potencial_Corregido)         as AUM,
# MAGIC   SUM(A.Te_reciprocidad * A.Deuda_BCI) as Oportunidad_reciprocidad,
# MAGIC   sum(case when A.AUM_Potencial_Corregido < A.Te_reciprocidad * A.Deuda_BCI then A.AUM_Potencial_Corregido else A.Te_reciprocidad * A.Deuda_BCI end ) as Oportunidad
# MAGIC from(
# MAGIC select
# MAGIC   t.Target_Cabecera,
# MAGIC   pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Deuda_BCI,
# MAGIC   case 
# MAGIC     when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow < 250 * 1000000 then 1
# MAGIC     when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow < 500 * 1000000 then 2
# MAGIC     when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow < 1000 * 1000000 then 3
# MAGIC     when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow < 2000 * 1000000 then 4
# MAGIC     when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow > 2000 * 1000000 then 5
# MAGIC   end as tramo,
# MAGIC   t.AUM_Potencial_Corregido,
# MAGIC   rec.Te_reciprocidad,
# MAGIC   t.Td_porc_sow
# MAGIC FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC   on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC   and cab.RUT = cab.RUT_CABECERA
# MAGIC left join analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC   on rec.Tc_segmento = 'Banca'
# MAGIC WHERE 
# MAGIC   t.Target_Periodo = 202402
# MAGIC   and t.Target_AUM = 0
# MAGIC   and t.Td_porc_sow >= 0.3
# MAGIC   AND pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC )A
# MAGIC group by 1
# MAGIC order by 1 asc

# COMMAND ----------

# MAGIC %md
# MAGIC ##ii. Con Inversiones

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Target_Segmento   as  Segmento,
# MAGIC   Target_Cabecera   as  Cabecera,
# MAGIC   AUM        as  `AUM`,
# MAGIC   t.Td_porc_sow as `SOW Deuda`,
# MAGIC   AUM / t.AUM_Potencial_Corregido as `SOW Inversiones`
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC where 
# MAGIC   t.Target_Periodo = 202402
# MAGIC --  and t.Td_porc_sow >=0.3
# MAGIC --  and AUM / t.AUM_Potencial_Corregido <=0.3
# MAGIC   and pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC   and t.Target_AUM > 0
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   A.tramo,
# MAGIC   COUNT(DISTINCT Target_Cabecera),
# MAGIC   SUM(A.Deuda_BCI),
# MAGIC   AVG(A.Td_porc_sow)                    as SOW,
# MAGIC   SUM(A.AUM_Potencial_Corregido)         as AUM,
# MAGIC   SUM(A.Te_reciprocidad * A.Deuda_BCI) as Oportunidad_reciprocidad,
# MAGIC   sum(case when A.AUM_Potencial_Corregido < A.Te_reciprocidad * A.Deuda_BCI then A.AUM_Potencial_Corregido else A.Te_reciprocidad * A.Deuda_BCI end ) as Oportunidad,
# MAGIC   SUM(AUM) as AUM
# MAGIC from (
# MAGIC     select
# MAGIC       t.Target_Cabecera,
# MAGIC       coalesce(cab.segmento, "SIN SEGMENTO")      as Tc_segmento,
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Deuda_BCI,
# MAGIC       t.AUM,
# MAGIC       t.AUM_Potencial_Corregido,
# MAGIC       case 
# MAGIC         when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow < 250 * 1000000 then 1
# MAGIC         when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow < 500 * 1000000 then 2
# MAGIC         when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow < 1000 * 1000000 then 3
# MAGIC         when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow < 2000 * 1000000 then 4
# MAGIC         when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 2000 * 1000000 then 5
# MAGIC       end as tramo,
# MAGIC       t.Td_porc_sow,
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad as Oportunidad_Deuda,
# MAGIC       rec.Te_reciprocidad,
# MAGIC       t.AUM
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     left join analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC       on rec.Tc_segmento = 'Banca'
# MAGIC     WHERE 
# MAGIC       t.Target_Periodo = 202402
# MAGIC   and t.Td_porc_sow >=0.3
# MAGIC   and AUM / t.AUM_Potencial_Corregido <=0.3
# MAGIC   and t.Target_AUM > 0
# MAGIC   and pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC       )A
# MAGIC --where tramo = 4
# MAGIC group by 1
# MAGIC order by 1

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   segmento,
# MAGIC   count(distinct target_cabecera),
# MAGIC   median(deuda_bci),
# MAGIC   median(te_saldo + A.AUM),
# MAGIC   median(a.reciprocidad),
# MAGIC   median(a.vinculacion_potencial),
# MAGIC   median(A.AUM / A.AUM_Potencial_Corregido)
# MAGIC from (
# MAGIC     select
# MAGIC       t.Target_Cabecera,
# MAGIC       coalesce(cab.segmento, "SIN SEGMENTO") as segmento,
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Deuda_BCI,
# MAGIC       t.AUM,
# MAGIC       t.AUM_Potencial_Corregido,
# MAGIC       t.Td_porc_sow,
# MAGIC       pow(10, t.Td_saldo_vista)    as Te_saldo, 
# MAGIC       pow(10, t.Td_deuda_sf_avg3m) as Td_deuda_sf_avg3m,
# MAGIC       (pow(10, t.Td_saldo_vista) + t.aum) / pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as reciprocidad,
# MAGIC       t.Vinculacion_potencial
# MAGIC     FROM analytics_inversiones.t_ai_se_brp_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     WHERE
# MAGIC       t.Target_Periodo = 202402
# MAGIC       and pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC       and (pow(10, t.Td_saldo_vista) + t.AUM) >= 300 * 1000000
# MAGIC       )A
# MAGIC group by 1
# MAGIC union all 
# MAGIC select 
# MAGIC   "agrupado",
# MAGIC   count(distinct target_cabecera),
# MAGIC   median(deuda_bci),
# MAGIC   median(te_saldo + A.AUM),
# MAGIC   median(a.reciprocidad),
# MAGIC   median(a.vinculacion_potencial),
# MAGIC   median(A.AUM / A.AUM_Potencial_Corregido)
# MAGIC from (
# MAGIC     select
# MAGIC       t.Target_Cabecera,
# MAGIC       coalesce(cab.segmento, "SIN SEGMENTO") as segmento,
# MAGIC       pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as Deuda_BCI,
# MAGIC       t.AUM,
# MAGIC       t.AUM_Potencial_Corregido,
# MAGIC       t.Td_porc_sow,
# MAGIC       pow(10, t.Td_saldo_vista)    as Te_saldo, 
# MAGIC       pow(10, t.Td_deuda_sf_avg3m) as Td_deuda_sf_avg3m,
# MAGIC       (pow(10, t.Td_saldo_vista) + t.aum) / pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow as reciprocidad,
# MAGIC       t.Vinculacion_potencial
# MAGIC     FROM analytics_inversiones.t_ai_se_brp_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     WHERE
# MAGIC       t.Target_Periodo = 202402
# MAGIC       and pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC       and (pow(10, t.Td_saldo_vista) + t.AUM) >= 300 * 1000000
# MAGIC       )A
# MAGIC order by 1

# COMMAND ----------

# MAGIC %md
# MAGIC #B. Funnel

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Target_Segmento   as  Segmento,
# MAGIC   Target_Cabecera   as  Cabecera,
# MAGIC   AUM        as  `AUM`,
# MAGIC   t.Td_porc_sow as `SOW Deuda`,
# MAGIC   AUM / t.AUM_Potencial_Corregido as `SOW Inversiones`
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC where 
# MAGIC   t.Target_Periodo = 202402
# MAGIC   and t.Td_porc_sow >=0.3
# MAGIC   and AUM / t.AUM_Potencial_Corregido <=0.3
# MAGIC --  and pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC   and t.Target_AUM > 0

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Target_Segmento   as  Segmento,
# MAGIC   Target_Cabecera   as  Cabecera,
# MAGIC   AUM        as  `AUM`,
# MAGIC   t.Td_porc_sow as `SOW Deuda`,
# MAGIC   AUM / t.AUM_Potencial_Corregido as `SOW Inversiones`
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC where 
# MAGIC   t.Target_Periodo = 202402
# MAGIC   and t.Td_porc_sow >=0.3
# MAGIC   and AUM / t.AUM_Potencial_Corregido <=0.3
# MAGIC   and pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow >= 110 * 1000000
# MAGIC   and t.Target_AUM > 0

# COMMAND ----------



# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   A.banquero  as Banquero,
# MAGIC   A.Campanna  as Iniciativa,
# MAGIC   A.Segmento,
# MAGIC   COUNT(DISTINCT A.Cabecera) as N,
# MAGIC   SUM(Oportunidad)           as Oportunidad 
# MAGIC from(
# MAGIC select
# MAGIC       t.target_cabecera   as Cabecera,
# MAGIC       cab.segmento   as Segmento,
# MAGIC       "Reciprocidad - con Inversiones" as Campanna,
# MAGIC       cab.banquero,
# MAGIC     case 
# MAGIC       when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
# MAGIC       ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
# MAGIC     END - t.AUM as `Oportunidad` 
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     left join analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC       on coalesce(cab.segmento, "SIN SEGMENTO") = rec.Tc_segmento
# MAGIC     WHERE 
# MAGIC       t.Target_Periodo = 202402
# MAGIC       and t.Target_AUM > 0
# MAGIC       and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 1000 * 1000000
# MAGIC       and t.AUM / t.AUM_Potencial_Corregido <= 0.3
# MAGIC       and t.Td_porc_sow >= 0.3
# MAGIC
# MAGIC UNION ALL 
# MAGIC
# MAGIC select
# MAGIC   t.target_cabecera   as Cabecera,
# MAGIC   cab.segmento   as Segmento,
# MAGIC   "Reciprocidad - sin Inversiones" as Campanna,
# MAGIC   cab.banquero,
# MAGIC   case 
# MAGIC     when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
# MAGIC     ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
# MAGIC   END - t.AUM as `Oportunidad` 
# MAGIC FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC     on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC     and cab.RUT = cab.RUT_CABECERA
# MAGIC left join analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC   on coalesce(cab.segmento, "SIN SEGMENTO") = rec.Tc_segmento
# MAGIC where t.Target_Periodo = 202402 
# MAGIC       and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 1000 * 1000000
# MAGIC       and t.Target_AUM = 0
# MAGIC       and t.Td_porc_sow >= 0.3)A
# MAGIC group by 1,2,3

# COMMAND ----------

# MAGIC %md
# MAGIC #C. Leads

# COMMAND ----------

df = spark.sql("""
select 
  A.banquero  as Banquero,
  A.Campanna  as Iniciativa,
  COUNT(DISTINCT A.Cabecera) as N,
  SUM(Oportunidad)           as Oportunidad 
from(
select
      t.target_cabecera   as Cabecera,
      cab.segmento   as Segmento,
      "Reciprocidad - con Inversiones" as Campanna,
      cab.banquero,
    case 
      when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
      ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
    END - t.AUM as `Oportunidad` 
    FROM analytics_inversiones.t_pdlb_se_aum_potencial t
    left join analytics_inversiones.T_pdlb_AI_cabeceras cab
      on t.Target_Cabecera = cab.RUT_CABECERA
      and cab.RUT = cab.RUT_CABECERA
    left join analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
      on rec.Tc_segmento = 'BANCA'
    WHERE 
      t.Target_Periodo = 202402
      and t.Target_AUM > 0
      and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 1000 * 1e6
      and t.AUM / t.AUM_Potencial_Corregido <= 0.3
      and t.Td_porc_sow >= 0.3
      and t.Target_Banquero is not null
      and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= pow(10, t.Td_saldo_vista) + t.AUM

UNION ALL 

select
  t.target_cabecera   as Cabecera,
  cab.segmento   as Segmento,
  "Reciprocidad - sin Inversiones" as Campanna,
  cab.banquero,
  case 
    when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
    ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
  END - t.AUM as `Oportunidad` 
FROM analytics_inversiones.t_pdlb_se_aum_potencial t
left join analytics_inversiones.T_pdlb_AI_cabeceras cab
    on t.Target_Cabecera = cab.RUT_CABECERA
    and cab.RUT = cab.RUT_CABECERA
left join analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
  on rec.Tc_segmento = 'BANCA'
where 
      t.Target_Periodo = 202402
      and t.Target_AUM = 0
      and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 1000 * 1e6
      and t.AUM / t.AUM_Potencial_Corregido <= 0.3
      and t.Td_porc_sow >= 0.3
      and t.Target_Banquero is not null
      and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= pow(10, t.Td_saldo_vista) + t.AUM
)A
group by 1,2
order by 2, 3 asc
""").toPandas()

palette = {"Reciprocidad - sin Inversiones": "#c9101c", "Reciprocidad - con Inversiones": "#0360a0"}

font_size = 35
plt.figure(figsize=(40,25))
barplot = sns.barplot(data=df, x='Banquero', y='N', hue='Iniciativa', palette=palette)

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
plt.xticks(fontsize=font_size, rotation=90)
plt.yticks(fontsize=font_size)
plt.xlabel("")
plt.ylabel("")
plt.legend(fontsize=font_size)
plt.show()


# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   A.banquero  as Banquero,
# MAGIC   A.Campanna  as Iniciativa,
# MAGIC   COUNT(DISTINCT A.Cabecera) as N,
# MAGIC   SUM(Oportunidad)           as Oportunidad 
# MAGIC from(
# MAGIC select
# MAGIC       t.target_cabecera   as Cabecera,
# MAGIC       cab.segmento   as Segmento,
# MAGIC       "Reciprocidad - con Inversiones" as Campanna,
# MAGIC       cab.banquero,
# MAGIC     case 
# MAGIC       when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
# MAGIC       ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
# MAGIC     END - t.AUM as `Oportunidad` 
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC     left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC       on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC       and cab.RUT = cab.RUT_CABECERA
# MAGIC     left join analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC       on coalesce(cab.segmento, "SIN SEGMENTO") = rec.Tc_segmento
# MAGIC     WHERE 
# MAGIC       t.Target_Periodo = 202402
# MAGIC       and t.Target_AUM > 0
# MAGIC       and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 500 * 1000000
# MAGIC       and t.AUM / t.AUM_Potencial_Corregido <= 0.3
# MAGIC       and t.Td_porc_sow >= 0.3
# MAGIC
# MAGIC UNION ALL 
# MAGIC
# MAGIC select
# MAGIC   t.target_cabecera   as Cabecera,
# MAGIC   cab.segmento   as Segmento,
# MAGIC   "Reciprocidad - sin Inversiones" as Campanna,
# MAGIC   cab.banquero,
# MAGIC   case 
# MAGIC     when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
# MAGIC     ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
# MAGIC   END - t.AUM as `Oportunidad` 
# MAGIC FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC     on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC     and cab.RUT = cab.RUT_CABECERA
# MAGIC left join analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC   on coalesce(cab.segmento, "SIN SEGMENTO") = rec.Tc_segmento
# MAGIC where t.Target_Periodo = 202402 
# MAGIC       and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 500 * 1000000
# MAGIC       and t.Target_AUM = 0
# MAGIC       and t.Td_porc_sow >= 0.3
# MAGIC )A
# MAGIC group by 1,2
# MAGIC order by 2, 3 asc

# COMMAND ----------

# MAGIC %md
# MAGIC #D. Datos para CG

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   UPPER(cab.BANQUERO)        as Banquero,
# MAGIC   t.Target_Cabecera   as Rut_cabecera,
# MAGIC   UPPER(cab.NOMBRE_CABECERA) as Nombre_cabecera,
# MAGIC   COALESCE(cab.SEGMENTO, "SIN SEGMENTO")        as Segmento,
# MAGIC   CASE WHEN t.Principalidad > 0 THEN 'SI' ELSE 'NO' END     as Principalidad,
# MAGIC   t.Te_n_hh           as N_household,
# MAGIC   CAST(pow(10, t.Td_deuda_sf_avg3m) * t.Td_porc_sow AS BIGINT)  as Deuda_BCI,
# MAGIC   CAST(pow(10, t.Td_aum_bci) AS BIGINT) - 1     as AUM_BCI,
# MAGIC   CAST(pow(10, t.Td_saldo_vista) AS BIGINT) - 1 as Saldo_vista,
# MAGIC   ROUND(t.Td_porc_sow, 2)                       as SOW_deuda,
# MAGIC   ROUND(t.AUM / t.AUM_Potencial_Corregido, 2 )  as SOW_inversiones,
# MAGIC   ROUND(t.Vinculacion_potencial, 2)             as Vinculacion,
# MAGIC   cast(t.AUM_Potencial_Corregido - t.AUM as BIGINT)                                  as Oportunidad_AUM,
# MAGIC   CAST(rec.Te_reciprocidad * pow(10, t.Td_deuda_sf_avg3m) * t.Td_porc_sow - t.AUM AS BIGINT) as Oportunidad_Reciprocidad 
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC left join analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC   on cab.RUT_CABECERA = t.Target_Cabecera
# MAGIC   and cab.RUT = cab.RUT_CABECERA
# MAGIC left join analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC   on rec.Tc_segmento = 'Banca'
# MAGIC where t.Target_Periodo = 202402 
# MAGIC       and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 110 * 1e6
# MAGIC       and t.Td_porc_sow >= 0.3
# MAGIC       and t.AUM / t.AUM_Potencial_Corregido <= 0.3
# MAGIC       and t.Target_Banquero is not null

# COMMAND ----------

tablon = """
SELECT * FROM DL_BP_BPriv.T_AI_BP_SE_VINCULACION
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", tablon) \
    .option("user", 'pdelabo') \
    .option("password", 'teradata') \
    .option("numPartitions", 8) \
    .load()

df.createOrReplaceTempView("t_pdlb_bpr_vinculacion")

# COMMAND ----------

def upDataFromDatabricksv2(dataframe, table, user, password):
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

# COMMAND ----------

sdf = spark.sql("""
                select 
                  t.Target_Cabecera   as Rut_cabecera,
                  cab.NOMBRE_CABECERA as Nombre_cabecera,
                  cab.SEGMENTO        as Segmento,
                  t.Te_n_hh           as N_household,
                  pow(10, t.Td_deuda_sf_avg3m) * t.Td_porc_sow  as Deuda_BCI,
                  pow(10, t.Td_aum_bci)                         as AUM_BCI,
                  pow(10, t.Td_saldo_vista)                     as Saldo_vista,
                  t.Td_porc_sow                                 as SOW_deuda,
                  t.AUM / t.AUM_Potencial_Corregido             as SOW_inversiones,
                  t.Vinculacion_potencial                       as Vinculacion
                from analytics_inversiones.t_pdlb_se_aum_potencial t
                left join analytics_inversiones.t_pdlb_cabeceras cab
                  on cab.RUT_CABECERA = t.Target_Cabecera
                  and cab.RUT = cab.RUT_CABECERA
                where 
                  t.Target_Periodo = 202402
                """)

table = 'DL_BP_BPriv.T_AI_SE_METRICAS_RECIPROCIDAD_CG'
upDataFromDatabricksv2(sdf, table, 'pdelabo', 'teradata')

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_se_aum_potencial where  5784021

# COMMAND ----------

# MAGIC %md
# MAGIC #E. Campaña Reciprocidad