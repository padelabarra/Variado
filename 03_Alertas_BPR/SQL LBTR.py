# Databricks notebook source
# MAGIC %sql
# MAGIC SELECT DISTINCT 
# MAGIC   CAST(EMI.FLD_MDPOPE_SYS_NUM AS BIGINT)                                                        AS Ie_num_ope_sist
# MAGIC   , EMI.FLD_MDPOPE_COD_PRO                                                                      AS Ic_cod_prod
# MAGIC   , CAST(EMI.FLD_MDPOPE_NUM_OPE AS BIGINT)                                                      AS Ie_num_ope
# MAGIC   , EMI.event_date                                                                              AS Ie_event_date
# MAGIC   , CAST(SUBSTRING(EMI.FLD_MDPOPE_RUT_CLI, 1, length(EMI.FLD_MDPOPE_RUT_CLI)-1) AS BIGINT)      AS Ie_rut_emisor
# MAGIC   , EMI.FLD_MDPOPE_MDA_ISO                                                                      AS Ic_moneda       
# MAGIC   , EMI.FLD_MDPOPE_TIP_OPE                                                                      AS Ic_tipo_ope
# MAGIC   , EMI.FLD_MDPOPE_BCO_ISO                                                                      AS Ic_banco_dest
# MAGIC   , CAST(EMI.FLD_MDPOPE_MTO_OPE AS BIGINT)                                                      AS Ie_monto
# MAGIC   , EMI.FLD_MDPOPE_STS_OPE                                                                      AS Ic_estado
# MAGIC   , EMI.ogg_current_ts                                                                         AS fecha_carga
# MAGIC   , ROW_NUMBER() OVER(PARTITION BY EMI.FLD_MDPOPE_SYS_NUM, EMI.FLD_MDPOPE_COD_PRO, EMI.FLD_MDPOPE_NUM_OPE ORDER BY EMI.ogg_current_ts DESC) AS row_num
# MAGIC FROM delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdpope/` AS EMI
# MAGIC WHERE TRIM(EMI.FLD_MDPOPE_STS_OPE) = 'LIQ'
# MAGIC ORDER BY fecha_carga DESC

# COMMAND ----------

ope = _sqldf.toPandas()
ope = ope[ope.row_num == 1].drop(columns = ['row_num', 'fecha_carga'])

display(ope)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   REC.fld_mdpope_sys_num                                                                            AS Ie_num_ope_sist
# MAGIC   , REC.fld_mdptrf_sys_cor                                                                          AS num_sistema_corr
# MAGIC   , REC.fld_mdptrd_cor_trn                                                                          AS num_corr_trn
# MAGIC   , CAST(CASE
# MAGIC       WHEN CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) > 0 
# MAGIC         THEN SUBSTRING(REC.FLD_MDPTRD_59_BEI, 1, CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) - 1) 
# MAGIC         ELSE SUBSTRING(REC.FLD_MDPTRD_59_BEI, 2, LEN(REC.FLD_MDPTRD_59_BEI) - 2)
# MAGIC     END AS INT)                                                                                     AS Ie_rut_destino
# MAGIC   , CASE 
# MAGIC       WHEN CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) > 0 
# MAGIC         THEN SUBSTRING(REC.FLD_MDPTRD_59_BEI, CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) + 1, LEN(REC.FLD_MDPTRD_59_BEI))
# MAGIC         ELSE RIGHT(REC.FLD_MDPTRD_59_BEI, 1)
# MAGIC     END                                                                                             AS dv_receptor
# MAGIC   , REC.ogg_current_ts                                                                         AS fecha_carga
# MAGIC   , ROW_NUMBER() OVER(PARTITION BY REC.fld_mdpope_sys_num, REC.fld_mdptrf_sys_cor, REC.fld_mdptrd_cor_trn  ORDER BY REC.ogg_current_ts DESC) AS row_num
# MAGIC FROM delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdptrd/` AS REC

# COMMAND ----------

trd = _sqldf.toPandas()
trd = trd[trd.row_num == 1].drop(columns = ['row_num', 'fecha_carga'])

display(trd)

# COMMAND ----------

dfLBTR = ope.merge(trd[['Ie_num_ope_sist', 'Ie_rut_destino']], on='Ie_num_ope_sist', how='left')

# COMMAND ----------

print(dfLBTR['Ie_event_date'].min(), dfLBTR['Ie_event_date'].max())

# COMMAND ----------

dfLBTR.display()

# COMMAND ----------

def upDataFromDatabricksv2(dataframe, table, user, password) :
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

sdf = spark.createDataFrame(dfLBTR)
tabla_salida = "DL_BP_BPriv.I_AI_LBTR_BP"
ingesta = upDataFromDatabricksv2(sdf, tabla_salida, 'pdelabo', 'Bci2024')
print(ingesta)