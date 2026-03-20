# Databricks notebook source
# MAGIC %md
# MAGIC #a) Banca Privada

# COMMAND ----------

import pandas as pd

dic_inr = pd.read_csv("/Workspace/Users/pdelabo@bci.cl/SE_BancaPrivada/00_Propuesta/Diccionario_INR.csv", delimiter = ",")
s_dic_inr = spark.createDataFrame(dic_inr)
s_dic_inr.createOrReplaceTempView("t_pdlb_dic_inr")

# COMMAND ----------

inr = """
  SELECT 
    inr.*
  FROM DL_BP_BPriv.P_AI_BP_MARGENES_INR inr
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", inr) \
    .option("user", 'pdelabo') \
    .option("password", 'teradata') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_inr")

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace table analytics_inversiones.t_pdlb_inr_bpr as (
# MAGIC select
# MAGIC   inr.Pe_periodo_ref  as Te_periodo_ref, 
# MAGIC   inr.Pd_rut          as Te_rut,
# MAGIC   TRIM(inr.pc_cod_producto)   as Tc_codigo,
# MAGIC   UPPER(dic.lin_ges_des)      as Tc_desc_partida,
# MAGIC   CASE 
# MAGIC     WHEN 'FIL15' = LEFT(TRIM(inr.pc_cod_producto), 5) THEN 'CORREDORA'
# MAGIC     ELSE  CASE 
# MAGIC             WHEN 'FIL' = LEFT(TRIM(inr.pc_cod_producto), 3)
# MAGIC             THEN 'FILIALES'
# MAGIC             ELSE COALESCE(TRIM(UPPER(dic.tipo)), inr.pc_cod_producto)
# MAGIC           END
# MAGIC   END as Tc_tipo_grafico,                  
# MAGIC   COALESCE(TRIM(UPPER(dic.tipo)), inr.pc_cod_producto)          as Tc_tipo,
# MAGIC   SUM(inr.Pd_margen_bruto)  as MB_CLP,
# MAGIC   SUM(inr.Pd_INR)           as MM_INR
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC group by 1,2,3,4,5,6);

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   inr.Tc_tipo_grafico,
# MAGIC   SUM(CASE WHEN inr.MM_INR) as INR
# MAGIC FROM analytics_inversiones.t_pdlb_inr_bpr inr
# MAGIC WHERE inr.Te_periodo_ref between 202301 and 202312
# MAGIC GROUP BY 1
# MAGIC HAVING SUM(inr.MM_INR) > 0
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC #b) PBP+

# COMMAND ----------

inr = """
  SELECT 
    inr.*
  FROM DL_BP_BPriv.T_AI_INR_PBPmas inr
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", inr) \
    .option("user", 'pdelabo') \
    .option("password", 'Bancobci') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_inr_pbp")

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace table analytics_inversiones.t_pdlb_inr_pbp as (
# MAGIC   select
# MAGIC   inr.Pe_periodo_ref  as Te_periodo_ref, 
# MAGIC   inr.Pd_rut          as Te_rut,
# MAGIC   TRIM(inr.pc_cod_producto)   as Tc_codigo,
# MAGIC   UPPER(dic.lin_ges_des)      as Tc_desc_partida,
# MAGIC   CASE 
# MAGIC     WHEN 'FIL15' = LEFT(TRIM(inr.pc_cod_producto), 5) THEN 'CORREDORA'
# MAGIC     ELSE  CASE 
# MAGIC             WHEN 'FIL' = LEFT(TRIM(inr.pc_cod_producto), 3)
# MAGIC             THEN 'FILIALES'
# MAGIC             ELSE COALESCE(TRIM(UPPER(dic.tipo)), inr.pc_cod_producto)
# MAGIC           END
# MAGIC   END as Tc_tipo_grafico,                
# MAGIC   COALESCE(TRIM(UPPER(dic.tipo)), inr.pc_cod_producto)          as Tc_tipo,
# MAGIC   SUM(inr.Pd_margen_bruto)  as MB_CLP,
# MAGIC   SUM(inr.Pd_INR)           as MM_INR
# MAGIC from t_pdlb_inr_pbp inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC group by 1,2,3,4,5,6);

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   inr.Tc_tipo_grafico,
# MAGIC   SUM(inr.MM_INR) as INR
# MAGIC FROM analytics_inversiones.t_pdlb_inr_pbp inr
# MAGIC WHERE inr.Te_periodo_ref between 202301 and 202312
# MAGIC GROUP BY 1
# MAGIC HAVING SUM(inr.MM_INR) > 0
# MAGIC ;