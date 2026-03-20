# Databricks notebook source
# MAGIC %md
# MAGIC #Conceptualización Profundizar
# MAGIC Del proyecto de modelos de inversión, del modelo de **Profundizar** se tiene la necesidad de conceptualizar el problema para poder entender que buscamos.

# COMMAND ----------

# MAGIC %md
# MAGIC ##A. Inicializacion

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
# MAGIC ##B. Codigo

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   *
# MAGIC FROM 
# MAGIC   prd_gld_da_feature_store.i_ai_fs_aum_409 tbl
# MAGIC WHERE
# MAGIC   tbl.IC_CATEGORIA_INVERSION = 'PROFUNDIZAR'
# MAGIC   AND tbl.
# MAGIC LIMIT 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_FEATURE_IMP_VAR_ACTUALES ( 
# MAGIC SELECT 
# MAGIC   po.*
# MAGIC   , features.*
# MAGIC   , CASE WHEN COALESCE(maestro.Te_monto, 0) > 0   THEN 1 ELSE 0 END Te_inv_bci
# MAGIC   , CASE WHEN COALESCE(disp.Te_monto, 0) < 0      THEN 1 ELSE 0 END Te_disp
# MAGIC   , CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 0  THEN 1 ELSE 0 END Te_inv
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
# MAGIC INNER JOIN prd_gld_da_feature_store.i_ai_fs_aum_409 features
# MAGIC   ON po.Te_rut = features.Ie_rut
# MAGIC   AND po.Te_periodo_ref_next = features.Ie_periodo_ref
# MAGIC   AND features.Ic_categoria_inversion = 'PROFUNDIZAR'
# MAGIC LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO disp
# MAGIC   ON po.Te_rut = disp.Te_rut
# MAGIC   AND po.Te_periodo_ref_next = disp.Te_periodo_ref
# MAGIC LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
# MAGIC   ON po.Te_rut = maestro.Te_rut
# MAGIC   AND po.Te_periodo_ref_next = maestro.Te_periodo
# MAGIC )