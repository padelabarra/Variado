# Databricks notebook source
# MAGIC %md
# MAGIC # Curvas Modelo Profundizar:
# MAGIC Del proyecto de modelos de inversión, del modelo de **Profundizar** se tiene la necesidad de conceptualizar el problema para poder entender que buscamos.<br>
# MAGIC Se evidencia problema en la target, dado que se ve como éxito cualquier inversión **mayor** a 0.
# MAGIC
# MAGIC 1. ROC-AUC
# MAGIC 2. LIFT
# MAGIC 3. LIFT por segmento

# COMMAND ----------

# MAGIC %md
# MAGIC #I. Inicializacion

# COMMAND ----------

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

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

def createHistplot(df, var, font_size=25, percentil=[20, 40, 60, 80, 100], my_palette = ['#007ed2', '#009539', '#0360a0'], figsize=(20,15), titulo = ""):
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
  axs.set_title(f'Distribución de {var} - {titulo}', fontsize=font_size)
  plt.legend(loc='upper right', fontsize=font_size - 5)
  plt.show()

def createHistplotbyVar(df, var, var_sep, font_size=25, figsize=(20,15)):
  """
  Crear histograma con percentiles en la grafica marcados y los valores representativos de dichos valores
  """
  df[var] = df[var].astype(float)
  var_sep_col = df[var_sep].unique()

  plt.figure(figsize=figsize)
  for idx, te_periodo in enumerate(var_sep_col):
    temp_df = df[df[var_sep] == te_periodo]
    ax = sns.kdeplot(data=temp_df, x=var, fill=True, alpha=0.5, label=f'{var_sep} = {te_periodo}')

  ax.set_ylabel("", fontsize = font_size)
  ax.set_xlabel(var, fontsize=font_size)
  ax.set_title(f'Distribución de {var} por {var_sep}', fontsize=font_size)
  ax.tick_params(axis='y', labelsize=font_size)
  ax.tick_params(axis='x', labelsize=font_size)
  plt.legend(loc='upper right', fontsize=font_size - 5)
  plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #II. Codigo

# COMMAND ----------

po = """
SELECT
    prob.rut                                                            as Te_rut
    , fecha_ref                                                         as Te_periodo
    , SUM(CASE WHEN MODELO_ID = 15 THEN prob.valor ELSE 0 END)          as Td_prob_dap
    , SUM(CASE WHEN MODELO_ID = 16 THEN prob.valor ELSE 0 END)          as Td_prob_fm
    , CASE WHEN Td_prob_dap > Td_prob_fm THEN Td_prob_dap ELSE Td_prob_fm END   as Td_prob
FROM 
    MKT_CRM_ANALYTICS_TB.MP_INV_PROB_HIST prob
WHERE 
    FECHA_REF BETWEEN 201901 AND 202406
    AND MODELO_ID IN (15, 16)
GROUP BY 1,2
"""
readDataFromTeradata(po, "dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROF_PROBA", "pdelabo", "MACH3094")

# COMMAND ----------

# MAGIC %sql OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROF_PROBA

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO where Te_rut = 18928800

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     A.Te_periodo_ref_next
# MAGIC     , A.Te_rut 
# MAGIC     , A.Td_prob
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 0 THEN 1 ELSE 0 END AS Te_exito_0
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 5e3 THEN 1 ELSE 0 END AS Te_exito_5k
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 10e3 THEN 1 ELSE 0 END AS Te_exito_10k
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 40e3 THEN 1 ELSE 0 END AS Te_exito_40k
# MAGIC FROM
# MAGIC ( SELECT 
# MAGIC     prob.Te_rut
# MAGIC     , prob.Te_periodo
# MAGIC     , prob.Td_prob
# MAGIC     , LEAD(prob.Te_periodo, 1, 0) OVER (PARTITION BY prob.Te_rut ORDER BY prob.Te_periodo) as Te_periodo_ref_next
# MAGIC     FROM 
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROF_PROBA prob
# MAGIC )A
# MAGIC LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO mstr
# MAGIC     ON A.Te_rut = mstr.Te_rut
# MAGIC     AND A.Te_periodo_ref_next = mstr.Te_periodo
# MAGIC WHERE 
# MAGIC     A.Te_periodo BETWEEN 202101 AND 202312
# MAGIC order by A.Te_periodo, A.Te_rut

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROF_PROBA_ACTUALES AS (
# MAGIC   SELECT
# MAGIC     A.Te_periodo
# MAGIC     , A.Te_rut 
# MAGIC     , A.Td_prob
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 0     THEN 1 ELSE 0 END AS Te_exito_0
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 5e3   THEN 1 ELSE 0 END AS Te_exito_5k
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 10e3  THEN 1 ELSE 0 END AS Te_exito_10k
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 40e3  THEN 1 ELSE 0 END AS Te_exito_40k
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 100e3 THEN 1 ELSE 0 END AS Te_exito_100k
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 1e6   THEN 1 ELSE 0 END AS Te_exito_1MM
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 5e6   THEN 1 ELSE 0 END AS Te_exito_5MM
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 20e6  THEN 1 ELSE 0 END AS Te_exito_20MM
# MAGIC     , CASE WHEN COALESCE(mstr.Te_monto, 0)> 100e6 THEN 1 ELSE 0 END AS Te_exito_100MM
# MAGIC FROM
# MAGIC   ( SELECT 
# MAGIC       prob.Te_rut
# MAGIC       , prob.Te_periodo
# MAGIC       , prob.Td_prob
# MAGIC       , LEAD(prob.Te_periodo, 1, 0) OVER (PARTITION BY prob.Te_rut ORDER BY prob.Te_periodo) as Te_periodo_ref_next
# MAGIC       FROM 
# MAGIC       dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROF_PROBA prob
# MAGIC   )A
# MAGIC LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO mstr
# MAGIC     ON A.Te_rut = mstr.Te_rut
# MAGIC     AND A.Te_periodo_ref_next = mstr.Te_periodo
# MAGIC ORDER BY 
# MAGIC   A.Te_periodo
# MAGIC   , A.Te_rut
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC describe dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROF_PROBA_ACTUALES

# COMMAND ----------

df = spark.sql("""
                SELECT
                    A.Te_periodo
                    , A.Te_rut 
                    , A.Td_prob
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 0 THEN 1 ELSE 0 END AS Te_exito_0
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 5e3 THEN 1 ELSE 0 END AS Te_exito_5k
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 10e3 THEN 1 ELSE 0 END AS Te_exito_10k
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 40e3 THEN 1 ELSE 0 END AS Te_exito_40k
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 100e3 THEN 1 ELSE 0 END AS Te_exito_100k
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 1e6 THEN 1 ELSE 0 END AS Te_exito_1MM
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 5e6 THEN 1 ELSE 0 END AS Te_exito_5MM
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 20e6 THEN 1 ELSE 0 END AS Te_exito_20MM
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 100e6 THEN 1 ELSE 0 END AS Te_exito_100MM
                FROM
                ( SELECT 
                    prob.Te_rut
                    , prob.Te_periodo
                    , prob.Td_prob
                    , LEAD(prob.Te_periodo, 1, 0) OVER (PARTITION BY prob.Te_rut ORDER BY prob.Te_periodo) as Te_periodo_ref_next
                    FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROF_PROBA prob
                )A
                LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO mstr
                    ON A.Te_rut = mstr.Te_rut
                    AND A.Te_periodo_ref_next = mstr.Te_periodo
                WHERE 
                    A.Te_periodo BETWEEN 202101 AND 202312
                """).toPandas()
        

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Perfomance Modelos Actuales

# COMMAND ----------

from sklearn.metrics import roc_curve, auc

df['valor'] = df['Td_prob'].astype(float)

for i in ["Te_exito_0", "Te_exito_5k", "Te_exito_10k", "Te_exito_40k", "Te_exito_100k", "Te_exito_1MM", "Te_exito_5MM", "Te_exito_20MM", "Te_exito_100MM"]:        
    # Compute the ROC curve
    fpr, tpr, thresholds = roc_curve(df[i], df.valor)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, color='#ef3641', lw=2, label='AUC = %0.2f' % roc_auc)
    plt.plot([0, 1], [0, 1], color='#016fb9', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Ratio de Falsos Positivos')
    plt.ylabel('Ratio de Verdaderos Posivos')
    plt.title('Curva ROC - Profundizar ' + i)
    plt.legend(loc="lower right")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Perfomance Feature Store

# COMMAND ----------

df = spark.sql("""
                SELECT
                    A.Te_periodo
                    , A.Te_rut 
                    , A.Td_prob
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 0 THEN 1 ELSE 0 END AS Te_exito_0
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 5e3 THEN 1 ELSE 0 END AS Te_exito_5k
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 10e3 THEN 1 ELSE 0 END AS Te_exito_10k
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 40e3 THEN 1 ELSE 0 END AS Te_exito_40k
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 100e3 THEN 1 ELSE 0 END AS Te_exito_100k
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 1e6 THEN 1 ELSE 0 END AS Te_exito_1MM
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 5e6 THEN 1 ELSE 0 END AS Te_exito_5MM
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 20e6 THEN 1 ELSE 0 END AS Te_exito_20MM
                    , CASE WHEN COALESCE(mstr.Te_monto, 0)> 100e6 THEN 1 ELSE 0 END AS Te_exito_100MM
                FROM
                ( SELECT 
                    prob.Te_rut
                    , prob.Te_periodo
                    , prob.Td_prob
                    , LEAD(prob.Te_periodo, 1, 0) OVER (PARTITION BY prob.Te_rut ORDER BY prob.Te_periodo) as Te_periodo_ref_next
                    FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROF_PROBA prob
                )A
                LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO mstr
                    ON A.Te_rut = mstr.Te_rut
                    AND A.Te_periodo_ref_next = mstr.Te_periodo
                WHERE 
                    A.Te_periodo BETWEEN 202101 AND 202312
                """).toPandas()
        