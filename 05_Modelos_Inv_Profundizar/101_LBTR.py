# Databricks notebook source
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

# COMMAND ----------

from pyspark.sql.functions import col
sdf = spark.sql("""
                SELECT
                CAST(EMI.FLD_MDPOPE_SYS_NUM AS BIGINT)   AS Pe_num_ope_sist
                , EMI.FLD_MDPOPE_COD_PRO                 AS Pc_cod_prod
                , CAST(EMI.FLD_MDPOPE_NUM_OPE AS BIGINT) AS Pe_num_ope
                , EMI.event_date                         AS Pe_event_date
                , CAST(SUBSTRING(EMI.FLD_MDPOPE_RUT_CLI, 1, length(EMI.FLD_MDPOPE_RUT_CLI)-1) AS BIGINT)  AS Pe_rut_emisor
                , CAST(CASE
                            WHEN CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) > 0 
                            THEN SUBSTRING(REC.FLD_MDPTRD_59_BEI, 1, CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) - 1) 
                            ELSE SUBSTRING(REC.FLD_MDPTRD_59_BEI, 2, LEN(REC.FLD_MDPTRD_59_BEI) - 2)
                        END AS INT)                            AS Pe_rut_destino
                , TRIM(EMI.FLD_MDPOPE_MDA_ISO)                 AS Pc_moneda       
                , TRIM(EMI.FLD_MDPOPE_TIP_OPE)                 AS Pc_tipo_ope
                , TRIM(EMI.FLD_MDPOPE_BCO_ISO)                 AS Pc_banco_dest
                , CAST(EMI.FLD_MDPOPE_MTO_OPE AS BIGINT)       AS Pe_monto
                , TRIM(EMI.FLD_MDPOPE_STS_OPE)                 AS Pc_estado
                , TRIM(EMI.ogg_current_ts)                     AS fecha_carga
                , ROW_NUMBER() OVER(PARTITION BY EMI.FLD_MDPOPE_SYS_NUM, EMI.FLD_MDPOPE_COD_PRO, EMI.FLD_MDPOPE_NUM_OPE ORDER BY EMI.ogg_current_ts DESC) AS row_num
                FROM 
                    delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdpope/` AS EMI
                LEFT JOIN delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdptrd/` AS REC
                    ON EMI.FLD_MDPOPE_SYS_NUM = REC.FLD_MDPOPE_SYS_NUM
                WHERE 
                    TRIM(EMI.FLD_MDPOPE_STS_OPE) = 'LIQ'
                    AND EMI.event_date > 20190101
                ORDER BY fecha_carga DESC
                """)

#Ejecutando la consulta a nivel de sparl
sdf1 = sdf.filter(col("row_num") == 1).drop('row_num')
sdf2 = sdf1.filter(col("Pc_tipo_ope").isin(['PPJJ', 'PPNN']))
sdf3 = sdf2.dropDuplicates()

# COMMAND ----------

upDataFromDatabricksv2(sdf3, "EDW_TEMPUSU.T_AI_MOD_PROF_LBTR", "pdelabo", "UCLA30")