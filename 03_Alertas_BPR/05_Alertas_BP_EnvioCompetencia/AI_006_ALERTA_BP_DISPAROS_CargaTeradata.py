# Databricks notebook source
# MAGIC %md
# MAGIC #Carga de LBTR a Teradata
# MAGIC Dado que la data no se encuentra de forma correcta en Teradata, la idea es cargar los **LBTR (transferencias de Alto Valor)**, para poder usar el activo **AI_006_ALERTA_BP_DISPAROS_OP03**.
# MAGIC Para ello el notebook lee las tablas y las exporta a teradata.
# MAGIC
# MAGIC Anterior:
# MAGIC Se toman las tablas productivas del delta lake del workspace y se cargan al modelo:
# MAGIC - abfss://bronze@bcirg2dlsprd.dfs.core.windows.net/bdata/ingestas/MDPOPE/MDPOPE
# MAGIC - abfss://bronze@bcirg2dlsprd.dfs.core.windows.net/bdata/ingestas/MDPTRD/MDPTRD/
# MAGIC
# MAGIC Nuevo:
# MAGIC - abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_Finanzas_db/mdptdr/
# MAGIC - abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdptrd/   -> receptor
# MAGIC - abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdpope/   -> emisor

# COMMAND ----------

# MAGIC %md
# MAGIC ## I) Librerias
# MAGIC

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

#import numpy as np
import pyspark.pandas as pd
import teradatasql
from pyspark.sql.types import DecimalType

# COMMAND ----------

from datetime import datetime, timedelta

# Obtener la fecha de ayer.
yesterday = datetime.now() - timedelta(days=1)

# Formatearla como string en el formato "YYYYMMDD"
yesterday_str = yesterday.strftime("%Y%m%d")

# COMMAND ----------

# Parametro desde el Airflow
dbutils.widgets.removeAll()
dbutils.widgets.text("bd_analytics", "")
dbutils.widgets.text("bd_temp_analytics", "")
dbutils.widgets.text("db_date", "")
bd_analytics = dbutils.widgets.get("bd_analytics").upper()
bd_temp_analytics = dbutils.widgets.get("bd_temp_analytics").upper()
if dbutils.widgets.get("db_date").upper() != "":
    fecha_db = dbutils.widgets.get("db_date").upper()
    fecha = datetime.strptime(fecha_db, '%Y-%m-%d')
    fecha_str = fecha.strftime("%Y%m%d")
    db_event_date = fecha_str
else:
    db_event_date = yesterday_str

# COMMAND ----------

print(bd_analytics)
print(bd_temp_analytics)
print(db_event_date)

# COMMAND ----------

if bd_analytics == 'MKT_CRM_ANALYTICS_TB':
    user_td = dbutils.secrets.get('credenciales-teradata','user-td-pro')
    pass_td = dbutils.secrets.get('credenciales-teradata','pass-td-pro')
else: #si no, usar credeciales personales del data scientist
    user_td = "pdelabo"
    pass_td = "UCLA30"

# Para teradatasql
td_config_aux = {
    "user": user_td,
    "password": pass_td,
    "host": "teraprod.bci.cl"}
print(td_config_aux)

# COMMAND ----------

# MAGIC %md
# MAGIC ## II) Analisis

# COMMAND ----------

# MAGIC %md
# MAGIC use analytics_inversiones;
# MAGIC create or replace table dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS as(
# MAGIC SELECT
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
# MAGIC     emisor.FLD_MDPOPE_STS_OPE                 as Estado
# MAGIC FROM
# MAGIC delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdpope/` emisor
# MAGIC left join delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdptrd/` receptor
# MAGIC     on emisor.FLD_MDPOPE_SYS_NUM = receptor.FLD_MDPOPE_SYS_NUM
# MAGIC where emisor.FLD_MDPOPE_STS_OPE = 'LIQ'
# MAGIC     and emisor.event_date >= 20220831
# MAGIC     and cast(emisor.FLD_MDPOPE_NUM_OPE as BIGINT) is not null
# MAGIC )

# COMMAND ----------

# MAGIC %md
# MAGIC ##III) Ingestar a Teradata
# MAGIC Se cargan todos los movimientos de Teradata del dia a la tabla de T_AI_LBTR_DB.
# MAGIC
# MAGIC Para ello, se ven los movimientos del dia y esos se exportan a Teradata para luego cruzarse con los movimientos de los clientes de Banca Privada

# COMMAND ----------

# MAGIC %md
# MAGIC Se ven los movimientos del dia y esos se exportan a Teradata para luego cruzarse con los movimientos de los clientes de Banca Privada

# COMMAND ----------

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
query = query.format(int(db_event_date))

sdf = spark.sql(query)

# COMMAND ----------

from pyspark.sql.functions import col
sdf1 = sdf.filter(col("row_num") == 1).drop('row_num')
sdf2 = sdf1.filter(col("Tipo_Persona_emisor").isin(['PPJJ', 'PPNN']))
sdf3 = sdf2.dropDuplicates()

# COMMAND ----------

sdf3.display()

# COMMAND ----------

def upDataFromDatabricksv2(dataframe, table, user, password) :
    try :
        dataframe.write.format("jdbc")\
        .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,COLUMN_NAME=ON")\
        .option("driver", "com.teradata.jdbc.TeraDriver") \
        .option("dbtable", tabla_salida) \
        .option("user", user) \
        .option("password", pass_td) \
        .option("numPartitions", 5) \
        .option("truncate", True) \
        .mode('overwrite')\
        .save()
        responseDatabricks = "Datos Cargados en Teradata, tabla : {}".format(table)
        return responseDatabricks
    except Exception as e:
        raise Exception(str(e))

# COMMAND ----------

tabla_salida = "DL_BP_BPriv.T_AI_LBTR_BPv2".format(schema_ = bd_temp_analytics)
print(tabla_salida)
ingesta = upDataFromDatabricksv2(sdf3, tabla_salida, user_td, pass_td)
print(ingesta)