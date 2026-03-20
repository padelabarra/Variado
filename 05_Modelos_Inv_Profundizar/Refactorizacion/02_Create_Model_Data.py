# Databricks notebook source
# MAGIC %md
# MAGIC #Prototipo de Modelos de Profundizar
# MAGIC La lógica corresponde a un flujo de datos que permita  entrenar y experimentar resultados de manera sencilla respecto al modelo de profundizar. Se busca lo siguiente:
# MAGIC 1. Incluir nuevas features (mercado, demográficas, saldos de inversiones, etc)
# MAGIC 2. Cambiar el PO: incluyendo nuevos clientes (BPR; CFI; Ecosistema) 
# MAGIC 3. Mezclar los modelos en único modelo de predicción
# MAGIC 4. Experimentar sobre el monto de inversión necesario para el entrenamiento
# MAGIC
# MAGIC Este notebook corresponde a la **transformación de datos**.

# COMMAND ----------

# MAGIC %md
# MAGIC #I) Inicializacion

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

# COMMAND ----------

# MAGIC %md
# MAGIC Parametros

# COMMAND ----------

# Periodos que entran
train_start = 201901
test_end = 202406

# COMMAND ----------

spark.conf.set('databricks.train_start',train_start)
spark.conf.set('databricks.test_end',test_end)

# COMMAND ----------

# MAGIC %md
# MAGIC #II) Codigo

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_ALL PARTITIONED BY (Te_periodo_ref_po) AS (
# MAGIC   SELECT 
# MAGIC     po.Te_rut             AS Te_rut_po
# MAGIC     , po.Te_periodo_ref   AS Te_periodo_ref_po
# MAGIC     , features.*
# MAGIC     , feature_store.*
# MAGIC     , COALESCE(tgt.Te_flag_inv, 0)   as Te_inv
# MAGIC     , COALESCE(disp.Te_inv_fuera, 0) as Te_disp
# MAGIC     , market.*
# MAGIC     , CASE 
# MAGIC         WHEN COALESCE(tgt.Te_flag_inv, 0) + COALESCE(disp.Te_inv_fuera, 0) > 1 THEN 1 
# MAGIC         ELSE COALESCE(tgt.Te_flag_inv, 0) + COALESCE(disp.Te_inv_fuera, 0)
# MAGIC       END as Te_inv_disp
# MAGIC   FROM
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
# MAGIC   LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_INV_BCI tgt
# MAGIC     on po.Te_rut = tgt.Te_rut
# MAGIC     and po.Te_periodo_ref_next = tgt.Te_periodo_ref
# MAGIC   LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO disp
# MAGIC     on po.Te_rut = disp.Te_rut
# MAGIC     and po.Te_periodo_ref_next = disp.Te_periodo_ref
# MAGIC   LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_FEATURES features
# MAGIC     on po.Te_rut = features.Te_rut
# MAGIC     and po.Te_periodo_ref = features.Te_periodo_ref
# MAGIC   LEFT JOIN prd_gld_da_feature_store.i_ai_fs_aum_409 feature_store
# MAGIC     on po.Te_rut = feature_store.IE_RUT
# MAGIC     and po.Te_periodo_ref = feature_store.IE_PERIODO_REF
# MAGIC     and feature_store.IC_CATEGORIA_INVERSION = 'PROFUNDIZAR'
# MAGIC   LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_PROF_FEATURES_MERCADO market
# MAGIC     on po.Te_periodo_ref = market.Date
# MAGIC   WHERE
# MAGIC     po.Te_periodo_ref >= ${databricks.train_start}
# MAGIC     AND po.Te_periodo_ref <= ${databricks.test_end}
# MAGIC );

# COMMAND ----------

# MAGIC %sql
# MAGIC OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_ALL 

# COMMAND ----------

# MAGIC %sql DESCRIBE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_ALL

# COMMAND ----------

# MAGIC %md
# MAGIC ###iv. Cambiar tipo de datos

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.sql.types import DecimalType, FloatType, LongType, IntegerType, ShortType, ByteType

# Lee la tabla features en un DataFrame de Spark
sdf = spark.read.table('dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_ALL')

# Creo un bucle para todas las columnas en el DataFrame
for column in sdf.schema:
    df_temp = sdf
    if isinstance(column.dataType, DecimalType):
        precision = column.dataType.precision
        if precision <= 3:
            df_temp = sdf.withColumn(column.name, col(column.name).cast(ByteType()))
        elif precision <= 5:
            df_temp = sdf.withColumn(column.name, col(column.name).cast(ShortType()))
        elif precision <= 9:
            df_temp = sdf.withColumn(column.name, col(column.name).cast(IntegerType()))
        elif precision <= 18:
            df_temp = sdf.withColumn(column.name, col(column.name).cast(LongType()))
        else:
            df_temp = sdf.withColumn(column.name, col(column.name).cast(FloatType()))
    sdf = df_temp
            
spark.sql("DROP TABLE IF EXISTS dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS")
sdf.write.mode("overwrite").saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS")

# COMMAND ----------

# MAGIC %sql
# MAGIC OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS

# COMMAND ----------

# MAGIC %md
# MAGIC ###v. Chequear Datos

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po where 
# MAGIC   po.te_rut = 18928800

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   * 
# MAGIC from 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS po
# MAGIC WHERE 
# MAGIC   po.Te_rut_po > 6e6 
# MAGIC   and po.ECH_Open is not null
# MAGIC LIMIT 10