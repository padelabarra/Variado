# Databricks notebook source
query = """
            SELECT
            cast(emisor.FLD_MDPOPE_SYS_NUM as BIGINT)*1000000000+emisor.event_date as Numero_operacion_sistema,
            cast(emisor.FLD_MDPOPE_NUM_OPE as BIGINT) as Numero_operacion,
            emisor.event_date                          as Fecha,
            cast(substring(emisor.FLD_MDPOPE_RUT_CLI, 1, length(emisor.FLD_MDPOPE_RUT_CLI)-1) AS BIGINT) as Rut_emisor,
            substring(emisor.FLD_MDPOPE_RUT_CLI, LENGTH(emisor.FLD_MDPOPE_RUT_CLI), 1)                   as Emisor_dv,
            CAST(CASE
                WHEN CHARINDEX('-', receptor.FLD_MDPTRD_59_BEI) > 0 THEN SUBSTRING(receptor.FLD_MDPTRD_59_BEI, 1, CHARINDEX('-', receptor.FLD_MDPTRD_59_BEI) - 1) 
                ELSE SUBSTRING(receptor.FLD_MDPTRD_59_BEI, 2, LEN(receptor.FLD_MDPTRD_59_BEI) - 2)
            END AS INT) AS Rut_destino,
            CASE 
                WHEN CHARINDEX('-', receptor.FLD_MDPTRD_59_BEI) > 0 THEN SUBSTRING(receptor.FLD_MDPTRD_59_BEI, CHARINDEX('-', receptor.FLD_MDPTRD_59_BEI) + 1, LEN(receptor.FLD_MDPTRD_59_BEI))
                ELSE RIGHT(receptor.FLD_MDPTRD_59_BEI, 1)
            END AS Destino_dv,
            TRIM(emisor.FLD_MDPOPE_MDA_ISO)                 as Moneda_operacion,       
            TRIM(emisor.FLD_MDPOPE_TIP_OPE)                 as Tipo_Persona_emisor,
            TRIM(emisor.FLD_MDPOPE_BCO_ISO)                 as Banco_destino,
            cast(emisor.FLD_MDPOPE_MTO_OPE as BIGINT)       as Monto,
            TRIM(emisor.FLD_MDPOPE_STS_OPE)                 as Estado,
            row_number()  OVER(PARTITION BY emisor.FLD_MDPOPE_SYS_NUM, emisor.FLD_MDPOPE_COD_PRO, emisor.FLD_MDPOPE_NUM_OPE ORDER BY emisor.ogg_current_ts DESC) AS row_num
            FROM
            delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdpope/` emisor
            left join delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdptrd/` receptor
                on emisor.FLD_MDPOPE_SYS_NUM = receptor.FLD_MDPOPE_SYS_NUM
            where emisor.FLD_MDPOPE_STS_OPE = 'LIQ'
                and emisor.event_date = {0}
                and cast(emisor.FLD_MDPOPE_NUM_OPE as BIGINT) is not null
                """
query = query.format(int(20240409))

sdf = spark.sql(query)

# COMMAND ----------

from pyspark.sql.functions import col
sdf1 = sdf.filter(col("row_num") == 1).drop('row_num')
sdf2 = sdf1.filter(col("Tipo_Persona_emisor").isin(['PPJJ', 'PPNN']))
sdf3 = sdf2.dropDuplicates()

# COMMAND ----------

sdf3.createOrReplaceTempView("t_pdlb_lbtr")
sdf3.display()

# COMMAND ----------

tablon = """
SELECT * FROM DL_BP_BPriv.WM_CABECERAS_BPR_TEST
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", tablon) \
    .option("user", 'pdelabo') \
    .option("password", 'Bancobci') \
    .option("numPartitions", 8) \
    .load()

df.createOrReplaceTempView("t_pdlb_cabeceras")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from t_pdlb_lbtr lbtr
# MAGIC join t_pdlb_cabeceras cab
# MAGIC   on lbtr.rut_emisor = cab.rut
# MAGIC   and cab.rut_cabecera = 4131984;