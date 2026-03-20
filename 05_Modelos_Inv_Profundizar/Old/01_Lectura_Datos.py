# Databricks notebook source
# MAGIC %md
# MAGIC #Prototipo de Modelos de Profundizar
# MAGIC La lógica corresponde a un notebook que permita entrenar y experimentar resultados de manera sencilla respecto al modelo de profundizar. Se busca lo siguiente:
# MAGIC 1. Incluir nuevas features (mercado, demográficas, saldos de inversiones, etc)
# MAGIC 2. Cambiar el PO: incluyendo nuevos clientes (BPR; CFI; Ecosistema) 
# MAGIC 3. Mezclar los modelos en único modelo de predicción
# MAGIC 4. Experimentar sobre el monto de inversión necesario para el entrenamiento

# COMMAND ----------

# MAGIC %md
# MAGIC #I) Inicializacion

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

# COMMAND ----------

# MAGIC %md
# MAGIC #II) Codigo

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Tablas delta de PO y Target

# COMMAND ----------

# MAGIC %md
# MAGIC ###i. Cargar y crear PO desde Teradata

# COMMAND ----------

po = """SELECT 
                TRIM(Te_periodo_ref)    as Te_periodo_ref
                , Te_rut
                , Te_saldo_ini
                , ROUND(Td_porc_dap)    as Td_porc_dap
                , ROUND(Td_porc_ffmm)   as Td_porc_ffmm
                , ROUND(Td_porc_cbd)    as Td_porc_cdb
            FROM 
                DL_BP_BPriv.T_AI_AUM_MES
        """
readDataFromTeradata(po, "dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST", "pdelabo", "UCLA30")

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH base_table AS (
# MAGIC   SELECT 
# MAGIC       Te_rut
# MAGIC     , Te_periodo_ref
# MAGIC     , Te_saldo_ini
# MAGIC     , LAG(te_saldo_ini, 1) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) AS prev1_te_saldo_ini
# MAGIC     , LAG(te_saldo_ini, 2) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) AS prev2_te_saldo_ini
# MAGIC     , LAG(te_saldo_ini, 3) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) AS prev3_te_saldo_ini
# MAGIC   FROM
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST
# MAGIC ),
# MAGIC
# MAGIC flag_base AS (
# MAGIC   SELECT 
# MAGIC       Te_rut
# MAGIC     , Te_periodo_ref
# MAGIC     , CASE WHEN Te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_current
# MAGIC     , CASE WHEN prev1_te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_prev1
# MAGIC     , CASE WHEN prev2_te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_prev2
# MAGIC     , CASE WHEN prev3_te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_prev3
# MAGIC   FROM 
# MAGIC     base_table
# MAGIC )
# MAGIC
# MAGIC SELECT 
# MAGIC   base.Te_periodo_ref
# MAGIC   , SUM(case when base.te_rut < 50e6 then 1 else 0 end) as Te_pn
# MAGIC   , COUNT(DISTINCT base.Te_rut) Te_rut
# MAGIC FROM
# MAGIC   flag_base base
# MAGIC WHERE 
# MAGIC   flag_current + flag_prev1 + flag_prev2 + flag_prev3 = 4 -- se cumplen ambas condiciones
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1 DESC

# COMMAND ----------

_sqldf.createOrReplaceTempView("temp_po_prof")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO (
# MAGIC   SELECT 
# MAGIC     Te_periodo_ref
# MAGIC     , Te_rut
# MAGIC     , LEAD(Te_periodo_ref, 1, 0) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) as Te_periodo_ref_next
# MAGIC   FROM temp_po_prof base
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO

# COMMAND ----------

# MAGIC %md
# MAGIC ###ii. Cargar y crear target desde Teradata

# COMMAND ----------

target = """SELECT * FROM DL_BP_BPriv.T_AI_MAESTRO_EVENTOS_CONS"""
readDataFromTeradata(target, "dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS", "pdelabo", "UCLA30")

# COMMAND ----------

# MAGIC %sql OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO AS (
# MAGIC SELECT 
# MAGIC     YEAR(maestro.Tf_fecha) * 100 + MONTH(maestro.Tf_fecha)  AS Te_periodo
# MAGIC     , maestro.Te_rut                                        AS Te_rut
# MAGIC     , SUM(maestro.Te_monto)                                 AS Te_monto_sum
# MAGIC     , CASE WHEN Te_monto_sum > 10e3 THEN 1 ELSE 0 END       AS Te_inv
# MAGIC FROM 
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS maestro
# MAGIC WHERE
# MAGIC     TRIM(maestro.Tc_tipo_evento) IN ('Inversion', 'Rescate')
# MAGIC GROUP BY
# MAGIC     Te_periodo
# MAGIC     , maestro.Te_rut
# MAGIC )

# COMMAND ----------

target = """SELECT * FROM Edw_TempUsu.T_AI_MOD_INV_PROF_DISPCOMP_NETO_ACC"""
readDataFromTeradata(target, "dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO", "pdelabo", "UCLA30")

# COMMAND ----------

# MAGIC %sql OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO

# COMMAND ----------

# MAGIC %md
# MAGIC ###iii. Cargar y crear Features desde Teradata

# COMMAND ----------

features = """SELECT * FROM Edw_TempUsu.T_AI_MOD_INV_PROF_FEATURES"""
readDataFromTeradata(features, "dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_FEATURES", "pdelabo", "UCLA30")

# COMMAND ----------

# MAGIC %sql OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_FEATURES

# COMMAND ----------

# MAGIC %md
# MAGIC ###iv. Crear tablon basal de entrenamiento

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET PARTITIONED BY (Te_periodo_ref) AS (
# MAGIC   SELECT 
# MAGIC     po.Te_rut             AS Te_rut_po
# MAGIC     , po.Te_periodo_ref   AS Te_periodo_ref_po
# MAGIC     , features.*
# MAGIC     , COALESCE(tgt.Te_flag_inv, 0)   as Te_inv
# MAGIC     , COALESCE(disp.Te_inv_fuera, 0) as Te_disp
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
# MAGIC   WHERE
# MAGIC     po.Te_periodo_ref >= 201901
# MAGIC );

# COMMAND ----------

# MAGIC %sql
# MAGIC OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET 

# COMMAND ----------

# MAGIC %md
# MAGIC ###iv. Cambiar tipo de datos

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.sql.types import DecimalType, FloatType, LongType, IntegerType, ShortType, ByteType

# Lee la tabla features en un DataFrame de Spark
df = spark.read.table('dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET')

# Creo un bucle para todas las columnas en el DataFrame
for column in df.schema:
    if isinstance(column.dataType, DecimalType):
        precision = column.dataType.precision
        if precision <= 3:
            df = df.withColumn(column.name, col(column.name).cast(ByteType()))
        elif precision <= 5:
            df = df.withColumn(column.name, col(column.name).cast(ShortType()))
        elif precision <= 9:
            df = df.withColumn(column.name, col(column.name).cast(IntegerType()))
        elif precision <= 18:
            df = df.withColumn(column.name, col(column.name).cast(LongType()))
        else:
            df = df.withColumn(column.name, col(column.name).cast(FloatType()))
            
df.write.mode("overwrite").saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODELO")

# COMMAND ----------

# MAGIC %sql
# MAGIC OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODELO

# COMMAND ----------

# MAGIC %md
# MAGIC ###v. Chequear Datos

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   *
# MAGIC from 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODELO datos
# MAGIC where 
# MAGIC   1=1
# MAGIC --  and datos.fecha_ref = 202303
# MAGIC   and datos.rut = 18928800

# COMMAND ----------

train_start = 202301
train_end = 202304
validation_end = 202306
test_end = 202306
data_table = "dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_CASTED_v2"


data = spark.sql( f"""
                    SELECT 
                        COUNT(*)
                    FROM 
                        {data_table}
                    WHERE 
                        fecha_ref >= {train_start}
                        and fecha_ref <= {train_end}
                """).toPandas()
data.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ##c. Sampling

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   train.fecha_ref
# MAGIC   , SUM(CASE WHEN train.Tc_nuevo_segmento = 'Preferencial' THEN 1 ELSE 0 END) N_Preferencial
# MAGIC   , SUM(CASE WHEN train.Tc_nuevo_segmento = 'Premier' THEN 1 ELSE 0 END) N_Premier
# MAGIC   , SUM(CASE WHEN train.Tc_nuevo_segmento = 'Persona' THEN 1 ELSE 0 END) N_Persona
# MAGIC   , SUM(CASE WHEN train.Tc_nuevo_segmento = 'Preferencial Mas' THEN 1 ELSE 0 END) N_Preferencial_Mas
# MAGIC   , SUM(CASE WHEN train.Tc_nuevo_segmento IS NULL THEN 1 ELSE 0 END) N_sinSegmento
# MAGIC   , SUM(CASE WHEN train.Ic_genero IS NULL THEN 1 ELSE 0 END) N_sinGenero
# MAGIC from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC WHERE train.fecha_ref > 201912
# MAGIC GROUP BY 
# MAGIC   1

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   train.fecha_ref
# MAGIC   , COUNT(DISTINCT train.rut)
# MAGIC   , COUNT(*)
# MAGIC from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC WHERE train.fecha_ref > 201912
# MAGIC GROUP BY 
# MAGIC   1

# COMMAND ----------

# MAGIC %md
# MAGIC #III) Chequeo Target

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   train.fecha_ref
# MAGIC   , COUNT(DISTINCT train.rut)
# MAGIC   , COUNT(*)
# MAGIC   , SUM(train.Te_inv_disp)
# MAGIC   , SUM(train.Te_inv_disp) / COUNT(DISTINCT train.rut)
# MAGIC from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC WHERE train.fecha_ref between 201912 and 202312
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1 DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   'Invierte o disp'
# MAGIC   , COUNT(DISTINCT train.rut)
# MAGIC from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC WHERE 
# MAGIC   train.fecha_ref BETWEEN 202201 AND 202312 
# MAGIC   and train.Te_inv_disp = 1
# MAGIC UNION ALL 
# MAGIC select 
# MAGIC   'Dispara'
# MAGIC   , COUNT(DISTINCT train.rut)
# MAGIC from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC WHERE 
# MAGIC   train.fecha_ref BETWEEN 202201 AND 202312 
# MAGIC   and train.Te_disp = 1
# MAGIC UNION ALL 
# MAGIC select 
# MAGIC   'invierte'
# MAGIC   , COUNT(DISTINCT train.rut)
# MAGIC from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC WHERE 
# MAGIC   train.fecha_ref BETWEEN 202001 AND 202312
# MAGIC   and train.Te_inv = 1

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Mismos Clientes

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   COUNT(DISTINCT Te_rut)
# MAGIC   , CASE 
# MAGIC       WHEN N_inv > 20 THEN 'TRAMO V - 20'
# MAGIC       WHEN N_inv > 15 THEN 'TRAMO IV - 15'
# MAGIC       WHEN N_inv > 10 THEN 'TRAMO III- 10'
# MAGIC       WHEN N_inv > 5 THEN 'TRAMO II- 5'
# MAGIC       WHEN N_inv > 3 THEN 'TRAMO I- 3'
# MAGIC       WHEN N_inv > 1 THEN 'TRAMO 0- 1'
# MAGIC       ELSE 'SIN Inversion' 
# MAGIC     END AS tramo_recurrencia_inv
# MAGIC FROM(
# MAGIC     select 
# MAGIC       train.rut                 as Te_rut
# MAGIC       , SUM(train.Te_inv)       as N_inv
# MAGIC       , SUM(train.Te_inv_disp)  as N_inv_disp
# MAGIC       , SUM(train.Te_disp)      as N_disp
# MAGIC     FROM 
# MAGIC       dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC     WHERE 
# MAGIC       train.fecha_ref BETWEEN 202001 AND 202312 
# MAGIC     GROUP BY 1)A
# MAGIC group by 2
# MAGIC   

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   COUNT(DISTINCT Te_rut)
# MAGIC   , CASE 
# MAGIC       WHEN N_disp > 20 THEN 'TRAMO V - 20'
# MAGIC       WHEN N_disp > 15 THEN 'TRAMO IV - 15'
# MAGIC       WHEN N_disp > 10 THEN 'TRAMO III- 10'
# MAGIC       WHEN N_disp > 5 THEN 'TRAMO II- 5'
# MAGIC       WHEN N_disp > 3 THEN 'TRAMO I- 3'
# MAGIC       WHEN N_disp > 1 THEN 'TRAMO 0- 1'
# MAGIC       ELSE 'SIN Inversion' 
# MAGIC     END AS tramo_recurrencia_inv
# MAGIC FROM(
# MAGIC     select 
# MAGIC       train.rut                 as Te_rut
# MAGIC       , SUM(train.Te_inv)       as N_inv
# MAGIC       , SUM(train.Te_inv_disp)  as N_inv_disp
# MAGIC       , SUM(train.Te_disp)      as N_disp
# MAGIC     FROM 
# MAGIC       dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC     WHERE 
# MAGIC       train.fecha_ref BETWEEN 202201 AND 202312 
# MAGIC     GROUP BY 1)A
# MAGIC group by 2
# MAGIC   

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Proporcion por Segmento

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   train.fecha_ref
# MAGIC   , train.Tc_nuevo_segmento
# MAGIC   , COUNT(DISTINCT train.rut)
# MAGIC   , SUM(CASE WHEN train.Te_inv_disp = 1 THEN 1 ELSE 0 END)
# MAGIC from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC WHERE train.fecha_ref > 201912
# MAGIC GROUP BY 1,2

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   train.fecha_ref
# MAGIC   , train.Tc_nuevo_segmento
# MAGIC   , COUNT(DISTINCT train.rut)
# MAGIC   , SUM(CASE WHEN train.Te_inv_disp = 1 THEN 1 ELSE 0 END)
# MAGIC from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_DEMO_MALLA train
# MAGIC WHERE 
# MAGIC   train.fecha_ref > 201912
# MAGIC   and train.Te_inv_disp = 1
# MAGIC GROUP BY 1,2

# COMMAND ----------

# MAGIC %md
# MAGIC ##c. Sesgo DAP/FFMM/CDB

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Te_periodo_ref
# MAGIC   , SUM(CASE WHEN Te_flag_inv = 1 THEN 1 ELSE 0 END)
# MAGIC   , SUM(CASE WHEN Te_flag_dap = 1 THEN 1 ELSE 0 END)
# MAGIC   , SUM(CASE WHEN Te_flag_fm = 1 THEN 1 ELSE 0 END)
# MAGIC   , SUM(CASE WHEN Te_flag_rv = 1 THEN 1 ELSE 0 END)
# MAGIC from dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_INV_BCI
# MAGIC group by 1
# MAGIC order by 1 desc;