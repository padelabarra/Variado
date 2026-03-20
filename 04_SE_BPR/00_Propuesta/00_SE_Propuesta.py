# Databricks notebook source
# MAGIC %md
# MAGIC ##1. Analisis SOW 

# COMMAND ----------


cabeceras = """
  SELECT 
    * 
  FROM DL_BP_BPriv.I_AI_BP_SOW_DEUDA sow
  left join DL_BP_BPriv.WM_CABECERAS_BPR_TEST wcbt 
    on wcbt.rut_cabecera = sow.id_cabecera
    and wcbt.rut_cabecera = wcbt.rut
where Ie_periodo_ref = 202309
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_sow_deuda")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC
# MAGIC create or replace table t_pdlb_sow_deuda as (SELECT * FROM t_pdlb_sow_deuda);

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   *
# MAGIC from analytics_inversiones.t_pdlb_sow_deuda

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count (distinct Id_cabecera)
# MAGIC from analytics_inversiones.t_pdlb_sow_deuda sow
# MAGIC where sow.Id_deuda_BCI_prom3m > 0 

# COMMAND ----------

# MAGIC %md
# MAGIC ##2. Analisis INR

# COMMAND ----------

# MAGIC %md
# MAGIC ###a. Leyendo diccionario

# COMMAND ----------

import pandas as pd

dic_inr = pd.read_csv("/Workspace/Users/pdelabo@bci.cl/SE_BancaPrivada/00_Propuesta/Diccionario_INR.csv", delimiter = ",")
s_dic_inr = spark.createDataFrame(dic_inr)
s_dic_inr.createOrReplaceTempView("t_pdlb_dic_inr")

# COMMAND ----------

# MAGIC %md
# MAGIC ###b. Leyendo Margenes

# COMMAND ----------

inr = """
  SELECT 
    inr.*,
    wcbt.banquero, 
    wcbt.segmento
  FROM DL_BP_BPriv.P_AI_BP_MARGENES_INR inr
  left join DL_BP_BPriv.WM_CABECERAS_BPR_TEST wcbt 
    on inr.pd_rut = wcbt.rut
where Pe_periodo_ref between 202212 and 202311
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", inr) \
    .option("user", 'pdelabo') \
    .option("password", 'Epr3a%dl') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_inr")

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   inr.segmento,
# MAGIC   inr.pc_cod_producto,
# MAGIC   dic.lin_ges_des,
# MAGIC   dic.tipo,
# MAGIC   SUM(inr.Pd_INR)/1000000 as MM_INR,
# MAGIC   SUM(inr.Pd_INR)/910.28 as MMUSD_INR,
# MAGIC   SUM(inr.Pd_margen_bruto)/1000000 as MM_MB,
# MAGIC   SUM(inr.Pd_margen_bruto)/910.28 as MMUSD_MB,
# MAGIC   count(distinct inr.Pd_cabecera) as N
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC group by 1,2,3,4
# MAGIC order by 2 desc
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   Pd_rut,  
# MAGIC   SUM(inr.Pd_inr)/1000000 as MM_INR
# MAGIC from t_pdlb_inr inr
# MAGIC group by 1
# MAGIC having MM_INR < 0

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   COUNT(DISTINCT Pd_rut),
# MAGIC   COUNT(DISTINCT Pd_cabecera),
# MAGIC   SUM(inr.Pd_margen_bruto)/1000000 as MM_MB,
# MAGIC   SUM(inr.Pd_inr)/1000000 as MM_INR
# MAGIC from t_pdlb_inr inr
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   inr.segmento,
# MAGIC   inr.pc_cod_producto,
# MAGIC   dic.lin_ges_des,
# MAGIC   dic.tipo,
# MAGIC   SUM(inr.Pd_INR)/1000000 as MM_INR,
# MAGIC   SUM(inr.Pd_INR)/910.28 as MMUSD_INR,
# MAGIC   SUM(inr.Pd_margen_bruto)/1000000 as MM_MB,
# MAGIC   SUM(inr.Pd_margen_bruto)/910.28 as MMUSD_MB,
# MAGIC   count(distinct inr.Pd_cabecera) as N
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC group by 1,2,3,4
# MAGIC order by 2 desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   inr.segmento,
# MAGIC   inr.Pd_cabecera,
# MAGIC   inr.pc_cod_producto,
# MAGIC   dic.lin_ges_des,
# MAGIC   dic.tipo,
# MAGIC   SUM(inr.Pd_margen_bruto)/1000000 as MM_MB,
# MAGIC   SUM(inr.Pd_margen_bruto)/910.28 as USD_MB,
# MAGIC   SUM(inr.Pd_INR)/1000000 as MM_INR,
# MAGIC   SUM(inr.Pd_INR)/910.28 as USD_INR,
# MAGIC   count(distinct inr.Pd_cabecera) as N
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC where dic.tipo = 'Credito Comercial' and inr.segmento = 'SFO'
# MAGIC group by 1,2,3,4,5
# MAGIC order by 2 desc

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Cabeceras con mayores créditos

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   inr.segmento,
# MAGIC   inr.Pd_cabecera,
# MAGIC   dic.tipo,
# MAGIC   SUM(inr.Pd_margen_bruto)/1000000 as MM_MB,
# MAGIC   SUM(inr.Pd_margen_bruto)/910.28 as USD_MB,
# MAGIC   SUM(inr.Pd_INR)/1000000 as MM_INR,
# MAGIC   SUM(inr.Pd_INR)/910.28 as USD_INR,
# MAGIC   count(distinct inr.Pd_cabecera) as N
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC where dic.tipo = 'Credito Comercial' and inr.segmento = 'SFO'
# MAGIC group by 1,2,3
# MAGIC order by 3 desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   inr.pc_cod_producto,
# MAGIC   dic.lin_ges_des,
# MAGIC   dic.tipo,
# MAGIC   SUM(inr.Pd_INR) as INR,
# MAGIC   SUM(inr.Pd_margen_bruto) as MB,
# MAGIC   count(distinct inr.Pd_cabecera) as N,
# MAGIC   count(distinct inr.Pd_rut) as N_clientes
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC where pc_cod_producto in ('YEN',
# MAGIC 'DER',
# MAGIC 'CRS',
# MAGIC 'ECU',
# MAGIC 'FRS',
# MAGIC 'LBS',
# MAGIC 'FWD',
# MAGIC 'US$',
# MAGIC 'YUAN')
# MAGIC group by 1,2,3
# MAGIC order by 2 desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   dic.Tipo,
# MAGIC   SUM(inr.Pd_margen_bruto) as MB,
# MAGIC   SUM(inr.Pd_INR) as INR
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC --where inr.pc_cod_producto <> '4_CC'
# MAGIC group by 1
# MAGIC order by 2 desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   dic.Tipo,
# MAGIC   SUM(inr.Pd_margen_bruto) as INR
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC group by 1 
# MAGIC order by 2 desc

# COMMAND ----------

# MAGIC %md
# MAGIC ###c. Separado por tipo de Cliente

# COMMAND ----------

cli_aum = """
  SELECT 
    * 
  FROM DL_BP_BPriv.T_AI_Clientes_con_AUM 
"""

spark_aum = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cli_aum) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 4) \
    .load()

spark_aum.createOrReplaceTempView("t_pdlb_cli_aum")

cli_sin_aum = """
  SELECT 
    * 
  FROM DL_BP_BPriv.T_AI_Clientes_sin_AUM 
"""

spark_sin_aum = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cli_sin_aum) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 4) \
    .load()

spark_sin_aum.createOrReplaceTempView("t_pdlb_cli_sin_aum")

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC *
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC inner join t_pdlb_cli_sin_aum cli
# MAGIC   on cli.ie_rut = inr.Pd_rut
# MAGIC --where dic.tipo <> 'Castigos/Provisiones' 
# MAGIC order by 2 desc
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   dic.Tipo,
# MAGIC   SUM(inr.Pd_INR) as INR
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC inner join t_pdlb_cli_sin_aum cli
# MAGIC   on cli.ie_rut = inr.Pd_rut
# MAGIC --where dic.tipo <> 'Castigos/Provisiones' 
# MAGIC group by 1 
# MAGIC order by 2 desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   dic.Tipo,
# MAGIC   dic.lin_ges_cod,
# MAGIC   dic.lin_ges_des,
# MAGIC   SUM(inr.Pd_INR) as INR
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC inner join t_pdlb_cli_aum cli
# MAGIC   on cli.ie_rut = inr.Pd_rut
# MAGIC --where dic.tipo <> 'Castigos/Provisiones' 
# MAGIC group by 1, 2,3
# MAGIC order by 2 desc

# COMMAND ----------



# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   dic.Tipo,
# MAGIC   SUM(inr.Pd_INR) as INR,
# MAGIC   SUM(inr.Pd_margen_bruto) as MB
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC inner join t_pdlb_cli_aum cli
# MAGIC   on cli.ie_rut = inr.Pd_rut
# MAGIC --where dic.tipo <> 'Castigos/Provisiones' 
# MAGIC group by 1 
# MAGIC order by 2 desc

# COMMAND ----------

# MAGIC %md
# MAGIC ##3. Bienes Patrimoniales

# COMMAND ----------

cabeceras = """
  SELECT 
    iabbp.*
  FROM DL_BP_BPriv.I_AI_BP_BIENES_PATRIMONIALES iabbp
where Ie_periodo_ref = 202309
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_bienes_patrimoniales")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   *
# MAGIC FROM t_pdlb_bienes_patrimoniales

# COMMAND ----------

# MAGIC %md
# MAGIC ##4. Ejemplo CHL

# COMMAND ----------

# MAGIC %md
# MAGIC INR

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   dic.Tipo,
# MAGIC --  dic.lin_ges_des,
# MAGIC --  inr.pc_cod_producto,
# MAGIC   SUM(inr.Pd_INR) as INR
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC where inr.Pd_rut in (76267399,
# MAGIC                     76033348,
# MAGIC                     76094741,
# MAGIC                     76098347,
# MAGIC                     76296644,
# MAGIC                     76580707,
# MAGIC                     15385628,
# MAGIC                     76060914,
# MAGIC                     76818146,
# MAGIC                     76824902,
# MAGIC                     76824903,
# MAGIC                     77048197,
# MAGIC                     77333226,
# MAGIC                     76780297,
# MAGIC                     76043076,
# MAGIC                     10160147,
# MAGIC                     76605049,
# MAGIC                     76780696,
# MAGIC                     77048194,
# MAGIC                     77230982,
# MAGIC                     76043072)
# MAGIC
# MAGIC group by 1
# MAGIC
# MAGIC order by 2 desc

# COMMAND ----------

# MAGIC %md
# MAGIC LBTR en el ultimo Año

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC SELECT DISTINCT
# MAGIC     cast(emisor.FLD_MDPOPE_SYS_NUM as BIGINT) as Numero_operacion_sistema,
# MAGIC     cast(emisor.FLD_MDPOPE_NUM_OPE as BIGINT) as Numero_operacion,
# MAGIC     emisor.event_date                         as Fecha,
# MAGIC     cast(substring(emisor.FLD_MDPOPE_RUT_CLI, 1, length(emisor.FLD_MDPOPE_RUT_CLI)-1) AS BIGINT) as Rut_emisor,
# MAGIC     substring(emisor.FLD_MDPOPE_RUT_CLI, LENGTH(emisor.FLD_MDPOPE_RUT_CLI), 1)                   as Emisor_dv,
# MAGIC     CAST(CASE
# MAGIC         WHEN CHARINDEX('-', receptor.FLD_MDPTRD_59_BEI) > 0 THEN SUBSTRING(receptor.FLD_MDPTRD_59_BEI, 1, CHARINDEX('-', receptor.FLD_MDPTRD_59_BEI) - 1) 
# MAGIC         ELSE SUBSTRING(receptor.FLD_MDPTRD_59_BEI, 2, LEN(receptor.FLD_MDPTRD_59_BEI) - 2)
# MAGIC     END AS INT) AS Rut_destino,
# MAGIC     CASE 
# MAGIC         WHEN CHARINDEX('-', receptor.FLD_MDPTRD_59_BEI) > 0 THEN SUBSTRING(receptor.FLD_MDPTRD_59_BEI, CHARINDEX('-', receptor.FLD_MDPTRD_59_BEI) + 1, LEN(receptor.FLD_MDPTRD_59_BEI))
# MAGIC         ELSE RIGHT(receptor.FLD_MDPTRD_59_BEI, 1)
# MAGIC     END         AS Destino_dv,
# MAGIC     emisor.FLD_MDPOPE_MDA_ISO                 as Moneda_operacion,       
# MAGIC     emisor.FLD_MDPOPE_TIP_OPE                 as Tipo_Persona_emisor,
# MAGIC     emisor.FLD_MDPOPE_BCO_ISO                  as Banco_destino,
# MAGIC     cast(emisor.FLD_MDPOPE_MTO_OPE as BIGINT) as Monto,
# MAGIC     emisor.FLD_MDPOPE_STS_OPE                 as Estado,
# MAGIC     ROW_NUMBER OVER ()
# MAGIC FROM
# MAGIC delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdpope/` emisor
# MAGIC left join delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdptrd/` receptor
# MAGIC     on emisor.FLD_MDPOPE_SYS_NUM = receptor.FLD_MDPOPE_SYS_NUM
# MAGIC where emisor.FLD_MDPOPE_STS_OPE = 'LIQ'
# MAGIC     and emisor.event_date >= 20221031
# MAGIC     and cast(emisor.FLD_MDPOPE_NUM_OPE as BIGINT) is not null
# MAGIC     and cast(substring(emisor.FLD_MDPOPE_RUT_CLI, 1, length(emisor.FLD_MDPOPE_RUT_CLI)-1) AS BIGINT)
# MAGIC     in (76267399,
# MAGIC         76033348,
# MAGIC         76094741,
# MAGIC         76098347,
# MAGIC         76296644,
# MAGIC         76580707,
# MAGIC         15385628,
# MAGIC         76060914,
# MAGIC         76818146,
# MAGIC         76824902,
# MAGIC         76824903,
# MAGIC         77048197,
# MAGIC         77333226,
# MAGIC         76780297,
# MAGIC         76043076,
# MAGIC         10160147,
# MAGIC         76605049,
# MAGIC         76780696,
# MAGIC         77048194,
# MAGIC         77230982,
# MAGIC         76043072);