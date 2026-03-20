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
from datetime import datetime, timedelta
from pyspark.sql.functions import col

# COMMAND ----------

# MAGIC %md
# MAGIC ##II) Parametros

# COMMAND ----------

# Obtener la fecha de ayer.
yesterday = datetime.now() - timedelta(days=1)

# Verificar si yesterday era sábado o domingo
day_of_week = yesterday.weekday()
if day_of_week == 5:  # Si es Sábado, restamos un día para obtener el Viernes.
    last_friday = yesterday - timedelta(days=1)
elif day_of_week == 6:  # Si es Domingo, restamos dos días para obtener el Viernes.
    last_friday = yesterday - timedelta(days=2)
else:
    last_friday = yesterday 

# Formatear la fecha obtenida como string en el formato "YYYYMMDD"
yesterday_str = last_friday.strftime("%Y%m%d")

# COMMAND ----------

# Parametro desde el Airflow
dbutils.widgets.removeAll()
dbutils.widgets.text("BD_BP", "")
dbutils.widgets.text("BD_TEMP_BP", "")
dbutils.widgets.text("DB_DATE", "")
bd_analytics = dbutils.widgets.get("BD_BP").upper()
bd_temp_analytics = dbutils.widgets.get("BD_TEMP_BP").upper()
fecha_db = dbutils.widgets.get("DB_DATE").upper()

# Logica de los dias
if fecha_db != "":
    fecha = datetime.strptime(fecha_db, '%Y-%m-%d')
    # Revisamos si el día es lunes

    if fecha.weekday() == 0:
        fecha = fecha - timedelta(days=3)  # Retornamos al Viernes 
    else: 
        fecha = fecha - timedelta(days=1)  # Ayer
    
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
# MAGIC ##III) Ingestar a Teradata
# MAGIC Se cargan todos los movimientos de Teradata del dia a la tabla de **I_AI_LBTR**.
# MAGIC
# MAGIC Para ello, se ven los movimientos del dia y esos se exportan a Teradata para luego cruzarse con los movimientos de los clientes de Banca Privada

# COMMAND ----------

# MAGIC %md
# MAGIC Se ven los movimientos del dia y esos se exportan a Teradata para luego cruzarse con los movimientos de los clientes de Banca Privada

# COMMAND ----------

# MAGIC %sql
# MAGIC         SELECT DISTINCT 
# MAGIC         CAST(EMI.FLD_MDPOPE_SYS_NUM AS BIGINT)   AS Pe_num_ope_sist
# MAGIC         , EMI.FLD_MDPOPE_COD_PRO                 AS Pc_cod_prod
# MAGIC         , CAST(EMI.FLD_MDPOPE_NUM_OPE AS BIGINT) AS Pe_num_ope
# MAGIC         , EMI.event_date                         AS Pe_event_date
# MAGIC         , CAST(SUBSTRING(EMI.FLD_MDPOPE_RUT_CLI, 1, length(EMI.FLD_MDPOPE_RUT_CLI)-1) AS BIGINT)      AS Pe_rut_emisor
# MAGIC         , CAST(CASE
# MAGIC                     WHEN CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) > 0 
# MAGIC                     THEN SUBSTRING(REC.FLD_MDPTRD_59_BEI, 1, CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) - 1) 
# MAGIC                     ELSE SUBSTRING(REC.FLD_MDPTRD_59_BEI, 2, LEN(REC.FLD_MDPTRD_59_BEI) - 2)
# MAGIC                 END AS INT)                      AS Pe_rut_destino
# MAGIC         , EMI.FLD_MDPOPE_MDA_ISO                 AS Pc_moneda       
# MAGIC         , EMI.FLD_MDPOPE_TIP_OPE                 AS Pc_tipo_ope
# MAGIC         , EMI.FLD_MDPOPE_BCO_ISO                 AS Pc_banco_dest
# MAGIC         , CAST(EMI.FLD_MDPOPE_MTO_OPE AS BIGINT) AS Pe_monto
# MAGIC         , EMI.FLD_MDPOPE_STS_OPE                 AS Pc_estado
# MAGIC         , EMI.ogg_current_ts                     AS fecha_carga
# MAGIC         , ROW_NUMBER() OVER(PARTITION BY EMI.FLD_MDPOPE_SYS_NUM, EMI.FLD_MDPOPE_COD_PRO, EMI.FLD_MDPOPE_NUM_OPE ORDER BY EMI.ogg_current_ts DESC) AS row_num
# MAGIC         FROM 
# MAGIC         delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdpope/` AS EMI
# MAGIC         LEFT JOIN delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdptrd/` AS REC
# MAGIC             ON EMI.FLD_MDPOPE_SYS_NUM = REC.FLD_MDPOPE_SYS_NUM
# MAGIC         WHERE 
# MAGIC         TRIM(EMI.FLD_MDPOPE_STS_OPE) = 'LIQ'
# MAGIC         AND EMI.event_date = 20240216
# MAGIC         ORDER BY fecha_carga DESC

# COMMAND ----------

query_str = """
        SELECT DISTINCT 
        CAST(EMI.FLD_MDPOPE_SYS_NUM AS BIGINT)   AS Pe_num_ope_sist
        , EMI.FLD_MDPOPE_COD_PRO                 AS Pc_cod_prod
        , CAST(EMI.FLD_MDPOPE_NUM_OPE AS BIGINT) AS Pe_num_ope
        , EMI.event_date                         AS Pe_event_date
        , CAST(SUBSTRING(EMI.FLD_MDPOPE_RUT_CLI, 1, length(EMI.FLD_MDPOPE_RUT_CLI)-1) AS BIGINT)      AS Pe_rut_emisor
        , CAST(CASE
                    WHEN CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) > 0 
                    THEN SUBSTRING(REC.FLD_MDPTRD_59_BEI, 1, CHARINDEX('-', REC.FLD_MDPTRD_59_BEI) - 1) 
                    ELSE SUBSTRING(REC.FLD_MDPTRD_59_BEI, 2, LEN(REC.FLD_MDPTRD_59_BEI) - 2)
                END AS INT)                      AS Pe_rut_destino
        , EMI.FLD_MDPOPE_MDA_ISO                 AS Pc_moneda       
        , EMI.FLD_MDPOPE_TIP_OPE                 AS Pc_tipo_ope
        , EMI.FLD_MDPOPE_BCO_ISO                 AS Pc_banco_dest
        , CAST(EMI.FLD_MDPOPE_MTO_OPE AS BIGINT) AS Pe_monto
        , EMI.FLD_MDPOPE_STS_OPE                 AS Pc_estado
        , EMI.ogg_current_ts                     AS fecha_carga
        , ROW_NUMBER() OVER(PARTITION BY EMI.FLD_MDPOPE_SYS_NUM, EMI.FLD_MDPOPE_COD_PRO, EMI.FLD_MDPOPE_NUM_OPE ORDER BY EMI.ogg_current_ts DESC) AS row_num
        FROM 
        delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdpope/` AS EMI
        LEFT JOIN delta.`abfss://silver@bcirg2dlsprd.dfs.core.windows.net/slv_ProdServicios_ComercioInternacional_db/mdptrd/` AS REC
            ON EMI.FLD_MDPOPE_SYS_NUM = REC.FLD_MDPOPE_SYS_NUM
        WHERE 
        TRIM(EMI.FLD_MDPOPE_STS_OPE) = 'LIQ'
        AND EMI.event_date = {0}
        ORDER BY fecha_carga DESC
"""

#Ejecutando la consulta a nivel de sparl
query = query_str.format(int(db_event_date))
sdf = spark.sql(query)
sdf.display()

# COMMAND ----------

sdf1 = sdf.filter(col("row_num") == 1).drop('row_num', 'fecha_carga')
sdf2 = sdf1.filter(col("Pc_tipo_ope").isin(['PPJJ', 'PPNN']))

# COMMAND ----------

sdf2.display()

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
        return Exception(str(e))

# COMMAND ----------

tabla_salida = f"{bd_temp_analytics}.P_AI_LBTR_BP"
ingesta = upDataFromDatabricksv2(sdf2, tabla_salida, user_td, pass_td)
print(ingesta)

# COMMAND ----------

# MAGIC %md
# MAGIC ##IV) Cierre Notebook

# COMMAND ----------

dbutils.notebook.exit("{\"code\": null, \"status\":\"success\"}")