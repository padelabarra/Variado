# Databricks notebook source
# MAGIC %md
# MAGIC #Iniciativa de reciprocidad
# MAGIC Campaña para grupos familiares de clientes de la banca privada, donde se va a ir a buscar aquellos que cuentan con un alto SOW de deuda (gran parte de la deuda a nivel comercial, hipotecario y de consumo a nivel chileno la cuentan con nosotros). <br> 
# MAGIC
# MAGIC Se busca ir a ofrecer productos de inversión, ante la falta de "reciprocidad" por parte del cliente. La reciprocidad es un indicador que relaciona el nivel de deuda versus el nivel de AUM (activos administrados), del cliente con el banco. <br> 
# MAGIC
# MAGIC Al ser todos clientes de la banca privada, sabemos que cuentan con altos niveles de patrimonio invertible fuera del banco, pero esta campaña esta enfocada en aquellos que no nos tienen AUM, pero si deuda.

# COMMAND ----------

# MAGIC %md
# MAGIC ##I) Inicializacion

# COMMAND ----------

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
import statsmodels.api as sm
import xgboost as xgb
import seaborn as sns
from matplotlib import font_manager as fm
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# COMMAND ----------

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
  spark.sql("DROP TABLE IF EXISTS {0}".format(table))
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

def fontForPlot():
  """
  Setear fuente de los graficos
  """
  path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
  prop = fm.FontProperties(fname=path)
  new_font = fm.FontEntry(fname=path, name=prop.get_name())
  sns.set(font=prop.get_name(), style = 'white')
  fm.fontManager.ttflist.append(new_font)
  return "Fuente seteada"

# COMMAND ----------

# MAGIC %md
# MAGIC ##II) Codigo

# COMMAND ----------

# MAGIC %md
# MAGIC ###i. Propuesta inicial:
# MAGIC 1. SOW Inversiones <= 30%
# MAGIC 2. SOW Deuda >= 30%
# MAGIC 3. Deuda BCI >= 1.000 MM 

# COMMAND ----------

# MAGIC %md
# MAGIC ###ii. Nueva Propuesta:
# MAGIC 1. SOW Deuda >= 30%
# MAGIC 2. Deuda BCI >= 500 MM
# MAGIC 3. Filtro de riesgo:<br>
# MAGIC   a. Sin DICOM<br>
# MAGIC   b. Sin deuda castigada (mayor a 90 días) o vencida (30 a 60 días)
# MAGIC 4. Reciprocidad <= 50%
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ####i. Cargar datos deuda 

# COMMAND ----------

target = """SELECT * FROM DL_BP_BPriv.T_AI_BP_DSF_RECIPROCIDAD_HH"""
readDataFromTeradata(target, "dsr_brz_da_analytics_inversiones.T_AI_PDLBO_RECIPROCIDAD_FILTRO", "pdelabo", "MACH3094")
rec = """SELECT * FROM DL_BP_BPriv.t_ai_bpr_factores_reciprocidad"""
readDataFromTeradata(rec, "dsr_brz_da_analytics_inversiones.t_ai_bpr_factores_reciprocidad", "pdelabo", "MACH3094")
potencial = """SELECT * FROM DL_BP_BPriv.t_pdlb_se_aum_potencial"""
readDataFromTeradata(potencial, "dsr_brz_da_analytics_inversiones.t_pdlb_se_aum_potencial", "pdelabo", "MACH3094")

# COMMAND ----------

cabe = """
SELECT
    rut_cabecera,
    rut,
    segmento,
    banquero
FROM DL_BP_BPriv.WM_CABECERAS_BPR_TEST
"""
readDataFromTeradata(cabe, "dsr_brz_da_analytics_inversiones.T_pdlb_AI_cabeceras", "pdelabo", "MACH3094")

# COMMAND ----------

sdf = spark.sql("""
        select
            t.target_cabecera   as Cabecera,
            cab.segmento        as Segmento,
            cab.banquero,
          case 
            when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
            ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
          END/1e6 - t.AUM/1e6 as `Oportunidad`,
          t.AUM/1e6,
          t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m)/1e6 as Te_deuda_BCI,
          (pow(10, t.Td_saldo_vista) + t.AUM)/1e6          as Te_aum_liquido,
          t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) / (pow(10, t.Td_saldo_vista) + t.AUM)          as Te_reciprocidad,
          COALESCE(filtro.Td_mora_vencida_60_90d+filtro.Td_mora_castigada_90d+filtro.Td_deuda_SF_ind+filtro.Td_deuda_SF_dir+filtro.Td_deuda_blanda_ext_30d + filtro.Td_deuda_blanda_SF_30d, 0)/1000 as Te_deuda_castigada,
          filtro.Te_flag_contacto,
          filtro.Te_flag_muerto
        FROM dsr_brz_da_analytics_inversiones.t_pdlb_se_aum_potencial t
        left join dsr_brz_da_analytics_inversiones.T_pdlb_AI_cabeceras cab
          on t.Target_Cabecera = cab.RUT_CABECERA
          and cab.RUT = cab.RUT_CABECERA
        left join dsr_brz_da_analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
          on rec.Tc_segmento = 'Banca'
        left join dsr_brz_da_analytics_inversiones.T_AI_PDLBO_RECIPROCIDAD_FILTRO filtro
          on filtro.Te_cabecera = t.Target_Cabecera
          and filtro.Te_periodo_ref = t.Target_Periodo
        WHERE 
          t.Target_Periodo = 202402
          and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 500 * 1e6
          and t.Td_porc_sow >= 0.3
          and t.Target_Banquero is not null
          and (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m))  <= 0.5
""")


# COMMAND ----------

sdf.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ####ii. Filtro Riesgo

# COMMAND ----------

upDataFromDatabricksv2(sdf, "DL_BP_BPriv.T_AI_BP_HH_FILTRO_RIESGO", "pdelabo", "MACH3094")

# COMMAND ----------

# MAGIC %md
# MAGIC ####iii. Cruce con data

# COMMAND ----------

visacion = pd.read_csv("/Workspace/Repos/pdelabo@bci.cl/analytics_inversiones/Espacios_Personales/pdelabo/Databricks/04_SE_BPR/04_Reciprocidad/DICOM_BPR.csv")
visacion_sdf = spark.createDataFrame(visacion)
visacion_sdf.createOrReplaceTempView("t_pdlb_ai_dicom")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   t.target_cabecera   as Cabecera,
# MAGIC   cab.segmento        as Segmento,
# MAGIC   cab.banquero,
# MAGIC case 
# MAGIC   when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
# MAGIC   ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
# MAGIC END/1e6 - t.AUM/1e6 as `Oportunidad`,
# MAGIC  t.AUM/1e6,
# MAGIC  t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m)/1e6 as Te_deuda_BCI,
# MAGIC  (pow(10, t.Td_saldo_vista) + t.AUM)/1e6          as Te_aum_liquido,
# MAGIC  t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) / (pow(10, t.Td_saldo_vista) + t.AUM)          as Te_reciprocidad,
# MAGIC  COALESCE(filtro.Td_mora_vencida_60_90d+filtro.Td_mora_castigada_90d, 0)/1000 as Te_deuda_castigada,
# MAGIC  filtro.Te_flag_contacto,
# MAGIC  filtro.Te_flag_muerto,
# MAGIC  case when t.AUM < 5e6 then "Reciprocidad - sin Inversiones" ELSE "Reciprocidad - con Inversiones" END as Campanna,
# MAGIC   visacion.TIENE_BOLCOM
# MAGIC FROM dsr_brz_da_analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC left join dsr_brz_da_analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC   on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC   and cab.RUT = cab.RUT_CABECERA
# MAGIC left join dsr_brz_da_analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC   on rec.Tc_segmento = 'Banca'
# MAGIC left join dsr_brz_da_analytics_inversiones.T_AI_PDLBO_RECIPROCIDAD_FILTRO filtro
# MAGIC   on filtro.Te_cabecera = t.Target_Cabecera
# MAGIC   and filtro.Te_periodo_ref = t.Target_Periodo
# MAGIC left join t_pdlb_ai_dicom visacion
# MAGIC   on visacion.Te_cabecera = t.target_cabecera
# MAGIC WHERE 
# MAGIC   t.Target_Periodo = 202402
# MAGIC   and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 1000 * 1e6
# MAGIC   and t.Td_porc_sow >= 0.3
# MAGIC   and (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m))  <= 0.5
# MAGIC --  and COALESCE(filtro.Td_mora_vencida_60_90d+filtro.Td_mora_castigada_90d, 0)/1000 <= 100
# MAGIC
# MAGIC   

# COMMAND ----------

df = spark.sql("""
select 
  A.Tc_banquero  as Banquero,
  CASE 
    WHEN A.Te_dicom = 1 OR A.Te_deuda_castigada > 0 THEN 'Riesgo - DICOM'
    ELSE
      CASE 
        WHEN A.Te_aum < 1e6 THEN "Reciprocidad - sin Inversiones" 
        ELSE "Reciprocidad - con Inversiones" 
      END
  END                                      AS Tc_campanna,
  COUNT(DISTINCT A.Te_cabecera) as N,
  SUM(A.Te_oportunidad)         as Oportunidad 
from(
      SELECT
        t.target_cabecera   as Te_cabecera,
        cab.segmento        as Tc_segmento,
        cab.banquero        as Tc_banquero,
      CASE 
        WHEN pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  
          THEN t.AUM_Potencial_Corregido 
        ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
      END - t.AUM                                  as Te_oportunidad,
      t.AUM                                        as Te_aum,
      t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) as Te_deuda_BCI,
      (pow(10, t.Td_saldo_vista) + t.AUM)          as Te_aum_liquido,
      t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) / (pow(10, t.Td_saldo_vista) + t.AUM)                                         as Te_reciprocidad,
      COALESCE(filtro.Td_mora_vencida_60_90d+filtro.Td_mora_castigada_90d, 0) as Te_deuda_castigada,
      COALESCE(filtro.Te_flag_contacto, 0)     AS Te_contacto,
      COALESCE(filtro.Te_flag_muerto, 0)       AS Te_muerto,
      COALESCE(visacion.TIENE_BOLCOM, 0)       AS Te_dicom
      FROM dsr_brz_da_analytics_inversiones.t_pdlb_se_aum_potencial t
      left join dsr_brz_da_analytics_inversiones.T_pdlb_AI_cabeceras cab
        on t.Target_Cabecera = cab.RUT_CABECERA
        and cab.RUT = cab.RUT_CABECERA
      left join dsr_brz_da_analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
        on rec.Tc_segmento = 'Banca'
      left join dsr_brz_da_analytics_inversiones.T_AI_PDLBO_RECIPROCIDAD_FILTRO filtro
        on filtro.Te_cabecera = t.Target_Cabecera
        and filtro.Te_periodo_ref = t.Target_Periodo
      left join t_pdlb_ai_dicom visacion
        on visacion.Te_cabecera = t.target_cabecera
      WHERE 
        t.Target_Periodo = 202402
        and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 1000 * 1e6
        and t.Td_porc_sow >= 0.3
        and (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m))  <= 0.5
      )A
    WHERE 1=1
      AND A.Te_contacto = 0
    GROUP BY 1,2
    order by 2, 3 asc
""").toPandas()

palette = {"Reciprocidad - sin Inversiones": "#c9101c", 
           "Reciprocidad - con Inversiones": "#0360a0", 
           "Riesgo - DICOM": "#ffd800"}

font_size = 35
plt.figure(figsize=(40,25))
barplot = sns.barplot(data=df, x='Banquero', y='N', hue='Tc_campanna', palette=palette)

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
# MAGIC SELECT
# MAGIC   t.target_cabecera   as Te_cabecera,
# MAGIC   cab.segmento        as Tc_segmento,
# MAGIC   cab.banquero        as Tc_banquero,
# MAGIC CASE 
# MAGIC   WHEN pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  
# MAGIC     THEN t.AUM_Potencial_Corregido 
# MAGIC   ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
# MAGIC END - t.AUM                                  as Te_oportunidad,
# MAGIC t.AUM - 1                                    as Te_aum,
# MAGIC t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) as Te_deuda_BCI,
# MAGIC (pow(10, t.Td_saldo_vista) + t.AUM) - 1      as Te_aum_liquido,
# MAGIC (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m)) as Te_reciprocidad,
# MAGIC COALESCE(filtro.Td_mora_vencida_60_90d+filtro.Td_mora_castigada_90d, 0)*1e3 as Te_deuda_castigada,
# MAGIC COALESCE(filtro.Te_flag_contacto, 0)          AS Te_contacto,
# MAGIC COALESCE(filtro.Te_flag_muerto, 0)            AS Te_muerto,
# MAGIC COALESCE(visacion.TIENE_BOLCOM, 0)            AS Te_dicom
# MAGIC FROM dsr_brz_da_analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC left join dsr_brz_da_analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC   on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC   and cab.RUT = cab.RUT_CABECERA
# MAGIC left join dsr_brz_da_analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC   on rec.Tc_segmento = 'Banca'
# MAGIC left join dsr_brz_da_analytics_inversiones.T_AI_PDLBO_RECIPROCIDAD_FILTRO filtro
# MAGIC   on filtro.Te_cabecera = t.Target_Cabecera
# MAGIC   and filtro.Te_periodo_ref = t.Target_Periodo
# MAGIC left join t_pdlb_ai_dicom visacion
# MAGIC   on visacion.Te_cabecera = t.target_cabecera
# MAGIC WHERE 
# MAGIC   t.Target_Periodo = 202402
# MAGIC   and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 1000 * 1e6
# MAGIC   and t.Td_porc_sow >= 0.3
# MAGIC   and (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m))  <= 0.5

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
  cab.segmento        as Segmento,
  cab.banquero,
case 
  when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
  ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
END/1e6 - t.AUM/1e6 as `Oportunidad`,
 t.AUM/1e6,
 t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m)/1e6 as Te_deuda_BCI,
 (pow(10, t.Td_saldo_vista) + t.AUM)/1e6          as Te_aum_liquido,
 t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) / (pow(10, t.Td_saldo_vista) + t.AUM)          as Te_reciprocidad,
 COALESCE(filtro.Td_mora_vencida_60_90d+filtro.Td_mora_castigada_90d, 0)/1000 as Te_deuda_castigada,
 filtro.Te_flag_contacto,
 filtro.Te_flag_muerto,
 case when t.AUM < 5e6 then "Reciprocidad - sin Inversiones" ELSE "Reciprocidad - con Inversiones" END as Campanna 
FROM dsr_brz_da_analytics_inversiones.t_pdlb_se_aum_potencial t
left join dsr_brz_da_analytics_inversiones.T_pdlb_AI_cabeceras cab
  on t.Target_Cabecera = cab.RUT_CABECERA
  and cab.RUT = cab.RUT_CABECERA
left join dsr_brz_da_analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
  on rec.Tc_segmento = 'Banca'
left join dsr_brz_da_analytics_inversiones.T_AI_PDLBO_RECIPROCIDAD_FILTRO filtro
  on filtro.Te_cabecera = t.Target_Cabecera
  and filtro.Te_periodo_ref = t.Target_Periodo
left join t_pdlb_ai_dicom visacion
  on visacion.Te_cabecera = t.target_cabecera
  and visacion.Tc_iniciativa = 'RECIPROCIDAD'
WHERE 
  t.Target_Periodo = 202402
  and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 1000 * 1e6
  and t.Td_porc_sow >= 0.3
  and t.Target_Banquero is not null
  and t.AUM / t.AUM_Potencial_Corregido <= 0.3
  and (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m))  <= 0.5
  and COALESCE(filtro.Td_mora_vencida_60_90d+filtro.Td_mora_castigada_90d, 0)/1000 <= 100
  and coalesce(visacion.TIENE_BOLCOM, 0) = 0  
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

df_scatter = spark.sql("""
select 
  t.Target_Segmento   as  Segmento,
  t.Target_Cabecera   as  Cabecera,
  CASE 
    WHEN (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m)) > 1 THEN 1
    else (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m)) 
    END as Reciprocidad,
  t.Td_porc_sow as `SOW Deuda`,
  t.AUM / t.AUM_Potencial_Corregido as `SOW Inversiones`
FROM dsr_brz_da_analytics_inversiones.t_pdlb_se_aum_potencial t""").toPandas()

font_size = 30
plt.rcParams['font.size'] = font_size

# Para cada valor creamos un scatterplot
values = ['Reciprocidad', 'SOW Inversiones']

# Creamos una grilla 1x2 para los subplots
fig, axs = plt.subplots(1, 2, figsize=(25, 10))
for ax, value in zip(axs.flatten(), values):
    sns.scatterplot(x="SOW Deuda", y=value, data=df_scatter, ax=ax)
    ax.set_xlabel("SOW Deuda", fontsize=font_size)
    ax.set_ylabel(value, fontsize=font_size)
    ax.tick_params(axis='x', labelsize=font_size)
    ax.tick_params(axis='y', labelsize=font_size)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count(distinct t.Target_Cabecera)
# MAGIC FROM dsr_brz_da_analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC where
# MAGIC (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m)) < 0.5

# COMMAND ----------

# MAGIC %md
# MAGIC ##iii.Leads

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   t.target_cabecera   as Cabecera,
# MAGIC   cab.segmento        as Segmento,
# MAGIC   cab.banquero        as Banquero,
# MAGIC /*case 
# MAGIC   when pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad > t.AUM_Potencial_Corregido  THEN t.AUM_Potencial_Corregido 
# MAGIC   ELSE pow(10, t.Td_deuda_sf_avg3m)* t.Td_porc_sow * rec.Te_reciprocidad
# MAGIC END/1e6 - t.AUM/1e6 as `Oportunidad`,*/
# MAGIC  t.AUM/1e6            as `AUM (MM)`,
# MAGIC  t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m)/1e6 as `Deuda BCI (MM)`,
# MAGIC  (pow(10, t.Td_saldo_vista) + t.AUM)/1e6          as `AUM Liquido  (MM)`,
# MAGIC  ROUND((pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m)), 2) as Reciprocidad,
# MAGIC  ROUND(COALESCE(filtro.Td_mora_vencida_60_90d+filtro.Td_mora_castigada_90d, 0)/1000, 2) as `Mora (MM)`,
# MAGIC  filtro.Te_flag_contacto  as `Flag - No contacto`,
# MAGIC  filtro.Te_flag_muerto    as `Flag - Muerte`,
# MAGIC  case when t.AUM < 5e6 then "Reciprocidad - sin Inversiones" ELSE "Reciprocidad - con Inversiones" END as `Campaña`
# MAGIC FROM dsr_brz_da_analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC left join dsr_brz_da_analytics_inversiones.T_pdlb_AI_cabeceras cab
# MAGIC   on t.Target_Cabecera = cab.RUT_CABECERA
# MAGIC   and cab.RUT = cab.RUT_CABECERA
# MAGIC left join dsr_brz_da_analytics_inversiones.t_ai_bpr_factores_reciprocidad rec
# MAGIC   on rec.Tc_segmento = 'Banca'
# MAGIC left join dsr_brz_da_analytics_inversiones.T_AI_PDLBO_RECIPROCIDAD_FILTRO filtro
# MAGIC   on filtro.Te_cabecera = t.Target_Cabecera
# MAGIC   and filtro.Te_periodo_ref = t.Target_Periodo
# MAGIC left join t_pdlb_ai_dicom visacion
# MAGIC   on visacion.Te_cabecera = t.target_cabecera
# MAGIC   and visacion.Tc_iniciativa = 'RECIPROCIDAD'
# MAGIC WHERE 
# MAGIC   t.Target_Periodo = 202402
# MAGIC   and t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m) >= 1000 * 1e6
# MAGIC   and t.Td_porc_sow >= 0.3
# MAGIC   and t.Target_Banquero is not null
# MAGIC   and t.AUM / t.AUM_Potencial_Corregido <= 0.3
# MAGIC   and (pow(10, t.Td_saldo_vista) + t.AUM) / (t.Td_porc_sow * pow(10, t.Td_deuda_sf_avg3m))  <= 0.5
# MAGIC   and COALESCE(filtro.Td_mora_vencida_60_90d+filtro.Td_mora_castigada_90d, 0)/1000 <= 100
# MAGIC   and coalesce(visacion.TIENE_BOLCOM, 0) = 0  