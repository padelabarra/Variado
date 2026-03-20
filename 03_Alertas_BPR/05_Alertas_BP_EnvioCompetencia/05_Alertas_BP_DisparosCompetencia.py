# Databricks notebook source
# MAGIC %md
# MAGIC # Disparos a la Competencia

# COMMAND ----------

!pip install openpyxl

# COMMAND ----------

# MAGIC %md
# MAGIC ##1. Lectura Datos

# COMMAND ----------

# MAGIC %md
# MAGIC ###A. Chequeo CSV

# COMMAND ----------

import pandas as pd
sept = pd.read_csv("/Workspace/Users/pdelabo@bci.cl/Alertas_BP/05_Alertas_BP_EnvioCompetencia/LBTR_Capra.csv")
sept.head()

# COMMAND ----------

cabeceras = """
    select 
        * 
    from DL_BP_BPriv.WM_CABECERAS_BPR_TEST
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df_1.createOrReplaceTempView("t_pdlb_cabeceras")

# COMMAND ----------

entidades_financieras = """
    select 
        * 
    from Mkt_Analytics_Per_Tb.ai_entidades_financieras b 
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", entidades_financieras) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df_1.display()
df_1.createOrReplaceTempView("t_pdlb_entidades")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_entidades as (select * from t_pdlb_entidades);
# MAGIC create or replace table t_pdlb_cabeceras as (select * from t_pdlb_cabeceras);

# COMMAND ----------

"""
# File location and type
file_location = "/FileStore/tables/pdelabo/ReporteLbtrAGOSTO_23-7.csv"
file_type = "csv"

# CSV options
infer_schema = "false"
first_row_is_header = "true"
delimiter = "|"

# The applied options are for CSV files. For other file types, these will be ignored.
df = spark.read.format(file_type) \
  .option("inferSchema", infer_schema) \
  .option("header", first_row_is_header) \
  .option("sep", delimiter) \
  .load(file_location)

df.createOrReplaceTempView("lbtr_bp_aux")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Chequear si se cargo bien la tabla
# MAGIC
# MAGIC select 
# MAGIC   `Rut Ordenante`,
# MAGIC   count(*),
# MAGIC   SUM(Monto)
# MAGIC from analytics_inversiones.odp_web 
# MAGIC where `Rut Ordenante` = 80005600
# MAGIC group by `Rut Ordenante`;
# MAGIC
# MAGIC select count(*) from analytics_inversiones.odp_web;

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Chequear si se cargo bien la tabla
# MAGIC
# MAGIC select 
# MAGIC   Rut_DB,
# MAGIC   count(*),
# MAGIC   SUM(MONTO)
# MAGIC from analytics_inversiones.odp_meco_bp 
# MAGIC where Rut_DB = 77813860
# MAGIC group by Rut_DB;
# MAGIC
# MAGIC select count(*) from analytics_inversiones.odp_meco_bp;

# COMMAND ----------

# MAGIC %sql 
# MAGIC select * from analytics_inversiones.lbtr_capra_bp where `RUT BENEFICIARIO` = 79545820

# COMMAND ----------

# MAGIC %sql select count(*) from analytics_inversiones.lbtr_capra_bp

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   `RUT ORDENANTE`,
# MAGIC   count(*)    as Cantidad,
# MAGIC   SUM(MONTO)  as Monto
# MAGIC from analytics_inversiones.lbtr_capra_bp 
# MAGIC where `RUT ORDENANTE` = 76777369
# MAGIC group by `RUT ORDENANTE`

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Carga a teradata

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from  analytics_inversiones.lbtr_capra_bp where `RUT ORDENANTE` = 6.060.511-4

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct
# MAGIC   lbtr.`RUT ORDENANTE` as RUT_ORDENANTE,
# MAGIC   lbtr.`NOMBRE ORDENANTE`,
# MAGIC   lbtr.`FECHA OPERACION` as FECHA,
# MAGIC   lbtr.`NOMBRE BENEFICIARIO` as BENEFICIARIO,
# MAGIC   SUM(lbtr.MONTO)  as Monto_LBTR
# MAGIC from analytics_inversiones.lbtr_capra_bp lbtr
# MAGIC --where lbtr.`FECHA OPERACION` between cast('2023-09-01' as date) and cast('2023-09-12' as date)
# MAGIC group by  
# MAGIC   RUT_ORDENANTE,
# MAGIC   FECHA,
# MAGIC   BENEFICIARIO,
# MAGIC   lbtr.`NOMBRE ORDENANTE`
# MAGIC order by Monto_LBTR DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC select *
# MAGIC from analytics_inversiones.lbtr_capra_bp lbtr
# MAGIC where lbtr.`RUT ORDENANTE` = 79545820

# COMMAND ----------

df = spark.sql("""
               select distinct
                  lbtr.`RUT ORDENANTE` as RUT_ORDENANTE,
                  lbtr.`FECHA OPERACION` as FECHA,
                  SUM(lbtr.MONTO)  as Monto_LBTR
                from analytics_inversiones.lbtr_capra_bp lbtr
                group by  
                  RUT_ORDENANTE,
                  FECHA,
                  BENEFICIARIO,
                  lbtr.`NOMBRE ORDENANTE`
                order by Monto_LBTR DESC
               """).fillna(0)

# COMMAND ----------

tbl_teradata = '{}.{}'.format("Edw_TempUsu", "LBTR_BP_2")
df.write.format("jdbc")\
.option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8")\
.option("driver", "com.teradata.jdbc.TeraDriver") \
.option("dbtable", tbl_teradata) \
.option("user", "pdelabo") \
.option("password", "bancobci") \
.option("numPartitions", 1) \
.mode("append")\
.save()

# COMMAND ----------

# MAGIC %run /Shared/Cafe_Analitico_Tutorial/Utils_R

# COMMAND ----------

# MAGIC %r
# MAGIC dbutils.widgets.text("Clave Teradata", "")
# MAGIC dbutils.widgets.text("Usuario Teradata", "")

# COMMAND ----------

# MAGIC %r
# MAGIC datawrang_libs()
# MAGIC connect_libs()
# MAGIC usuario <- dbutils.widgets.get("Usuario Teradata")
# MAGIC pass <- dbutils.widgets.get("Clave Teradata")
# MAGIC td_connect(usuario = usuario, pass = pass)
# MAGIC global_td()
# MAGIC dbutils.widgets.removeAll()

# COMMAND ----------

# MAGIC %r
# MAGIC library(SparkR)
# MAGIC sc <- sparkR.session(master="local")
# MAGIC sq <- sparkR.session(sc)
# MAGIC df <- SparkR::read.df("dbfs:/user/hive/warehouse/analytics_inversiones.db/lbtr_capra_bp",source="delta")
# MAGIC df <- df %>% SparkR::collect() %>% as_tibble()

# COMMAND ----------

# MAGIC %r
# MAGIC db_push(df,'Edw_TempUsu.LBTR_BP_2') 
# MAGIC ## convertir a dataframe en R

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Analisis

# COMMAND ----------

# MAGIC %md
# MAGIC ### A. Cuadratura datos Sandbox DL_BP_BPriv

# COMMAND ----------

lbtr = """
  select 
    lbtr.Fecha_Transaccion ,
    lbtr.Rut_Or  ,
    lbtr.Rut_Dst ,
    lbtr.Monto ,
    lbtr.Nombre_Dst ,
    cab.segmento,
    cab.banquero,
    cab.nombre_cabecera
  from DL_BP_BPriv.MP_LBTR_CARGO_BP lbtr 
  left join DL_BP_BPriv.WM_CABECERAS_BPR_TEST cab 
    on lbtr.Rut_Dst = cab.RUT 
  where cast(lbtr.Fecha_Transaccion as date) between cast('2023-06-01' as date) and cast('2023-09-12' as date)
"""

df_2 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", lbtr) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df_2.display()
df_2.createOrReplaceTempView("t_pdlb_lbtr_sandbox")

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   lbtr.`RUT ORDENANTE` as RUT_ORDENANTE,
# MAGIC   lbtr.`FECHA OPERACION` as FECHA,
# MAGIC   lbtr.`NOMBRE BENEFICIARIO` as BENEFICIARIO,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero  as BANQUERO,
# MAGIC   cab.nombre_cabecera as CABECERA,
# MAGIC   SUM(lbtr.MONTO)  as Monto_LBTR
# MAGIC from analytics_inversiones.lbtr_capra_bp lbtr
# MAGIC   join (select distinct rut_or from t_pdlb_lbtr_sandbox)sandbox
# MAGIC     on sandbox.rut_or = lbtr.`RUT ORDENANTE`
# MAGIC   left join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC     on lbtr.`RUT ORDENANTE` = cab.rut
# MAGIC where lbtr.fecha between cast('2023-06-01' as date) and cast('2023-08-01' as date)
# MAGIC group by  
# MAGIC   RUT_ORDENANTE,
# MAGIC   FECHA,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero,
# MAGIC   cab.nombre_cabecera,
# MAGIC   BENEFICIARIO
# MAGIC order by Monto_LBTR DESC

# COMMAND ----------

# MAGIC %md 
# MAGIC ####Conclusion

# COMMAND ----------

# MAGIC %md
# MAGIC Esta toda la informacion de los LBTR en el sandbox para aquellos que TIENEN segmento midas. Los que no esta complejo

# COMMAND ----------

# MAGIC %md
# MAGIC ### B. LBTR a la competencia data 3M - Operaciones

# COMMAND ----------

# MAGIC %sql
# MAGIC select *from analytics_inversiones.lbtr_capra_bp lbtr where lbtr.`NOMBRE ORDENANTE` like '%YARUR%'

# COMMAND ----------

# MAGIC %md
# MAGIC #### B.1 Todos los LBTR enviados

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct
# MAGIC   lbtr.`RUT ORDENANTE` as RUT_ORDENANTE,
# MAGIC   lbtr.`NOMBRE ORDENANTE`,
# MAGIC   lbtr.`FECHA OPERACION` as FECHA,
# MAGIC   lbtr.`NOMBRE BENEFICIARIO` as BENEFICIARIO,
# MAGIC   SUM(lbtr.MONTO)  as Monto_LBTR
# MAGIC from analytics_inversiones.lbtr_capra_bp lbtr
# MAGIC where lbtr.`RUT ORDENANTE` = 6060511
# MAGIC group by  
# MAGIC   RUT_ORDENANTE,
# MAGIC   FECHA,
# MAGIC   BENEFICIARIO,
# MAGIC   lbtr.`NOMBRE ORDENANTE`
# MAGIC order by Monto_LBTR DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct
# MAGIC   lbtr.`RUT ORDENANTE` as RUT_ORDENANTE,
# MAGIC   lbtr.`NOMBRE ORDENANTE`,
# MAGIC   lbtr.`FECHA OPERACION` as FECHA,
# MAGIC   lbtr.`NOMBRE BENEFICIARIO` as BENEFICIARIO,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero,
# MAGIC   cab.nombre_cabecera,
# MAGIC   ef.nombre_entidad,
# MAGIC   SUM(lbtr.MONTO)  as Monto_LBTR,
# MAGIC   case when ef.nombre_entidad is not null then 1 else 0 end as EF
# MAGIC from analytics_inversiones.lbtr_capra_bp lbtr
# MAGIC   left join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC     on lbtr.`RUT ORDENANTE` = cab.rut
# MAGIC   left join analytics_inversiones.t_pdlb_entidades_ ef
# MAGIC     on ef.rut_entidad = lbtr.`RUT BENEFICIARIO`
# MAGIC where rut
# MAGIC group by  
# MAGIC   RUT_ORDENANTE,
# MAGIC   FECHA,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero,
# MAGIC   cab.nombre_cabecera,
# MAGIC   BENEFICIARIO,
# MAGIC   lbtr.`NOMBRE ORDENANTE`,
# MAGIC   ef.nombre_entidad
# MAGIC order by Monto_LBTR DESC

# COMMAND ----------

# MAGIC %md
# MAGIC #### B.2 Todo los LBTR enviados a Entidades Financieras

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct 
# MAGIC   lbtr.`RUT ORDENANTE` as RUT_ORDENANTE,
# MAGIC   lbtr.`NOMBRE ORDENANTE`,
# MAGIC   lbtr.`FECHA OPERACION` as FECHA,
# MAGIC   lbtr.`NOMBRE BENEFICIARIO` as BENEFICIARIO,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero,
# MAGIC   cab.nombre_cabecera,
# MAGIC   ef.nombre_entidad,
# MAGIC   SUM(lbtr.MONTO)  as Monto_LBTR,
# MAGIC   case when ef.nombre_entidad is not null then 1 else 0 end as EF
# MAGIC from analytics_inversiones.lbtr_capra_bp lbtr
# MAGIC   left join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC     on lbtr.`RUT ORDENANTE` = cab.rut
# MAGIC   left join analytics_inversiones.t_pdlb_entidades_ ef
# MAGIC     on ef.rut_entidad = lbtr.`RUT BENEFICIARIO`
# MAGIC where cab.NOMBRE_CABECERA is not null
# MAGIC       and lbtr.`NOMBRE ORDENANTE` like "%OFTALMO%"
# MAGIC      -- and ef.nombre_entidad is not null
# MAGIC      -- and ef.nombre_entidad <> "NEVASA S.A., CORREDORES DE BOLSA"
# MAGIC group by  
# MAGIC   RUT_ORDENANTE,
# MAGIC   FECHA,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero,
# MAGIC   cab.nombre_cabecera,
# MAGIC   BENEFICIARIO,
# MAGIC   lbtr.`NOMBRE ORDENANTE`,
# MAGIC   ef.nombre_entidad
# MAGIC order by Monto_LBTR DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct
# MAGIC *
# MAGIC from analytics_inversiones.lbtr_bp lbtr
# MAGIC WHERE lbtr.rut_ordenante = 79545820;

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct
# MAGIC   lbtr.RUT_ORDENANTE,
# MAGIC   lbtr.nombre_ordenante,
# MAGIC   lbtr.FECHA_OPERACION,
# MAGIC   lbtr.nombre_beneficiario,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero,
# MAGIC   cab.nombre_cabecera,
# MAGIC   ef.nombre_entidad,
# MAGIC   SUM(lbtr.MONTO)  as Monto_LBTR
# MAGIC from analytics_inversiones.lbtr_bp lbtr
# MAGIC   join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC     on lbtr.rut_ordenante = cab.rut
# MAGIC   join analytics_inversiones.t_pdlb_entidades_ ef
# MAGIC     on ef.rut_entidad = lbtr.RUT_BENEFICIARIO
# MAGIC where ef.nombre_entidad <> 'NEVASA S.A., CORREDORES DE BOLSA'
# MAGIC group by  
# MAGIC   lbtr.RUT_ORDENANTE,
# MAGIC   lbtr.nombre_ordenante,
# MAGIC   lbtr.FECHA_OPERACION,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero,
# MAGIC   cab.nombre_cabecera,
# MAGIC   lbtr.nombre_beneficiario,
# MAGIC   ef.nombre_entidad
# MAGIC order by Monto_LBTR DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ### C. Ordenes de Pago

# COMMAND ----------

query = """
        SELECT 
          currency_trans_start_dt AS Tf_fecha,
          CASE
          	WHEN global_currency_cd = '101301' THEN 'USD' 
          	WHEN global_currency_cd = '114201' THEN 'EUR'
          	WHEN global_currency_cd = '110201' THEN 'GBP'
          ELSE 0 END as Moneda
          , ROUND(AVG(global_to_source_currency_rate),0) AS Td_moneda
        FROM EDW_VW.CURRENCY_TRANSLATION_RATE_HIST 
        WHERE 	
          source_currency_cd LIKE '%999%'
          AND global_currency_cd in ('114201', '101301', '110201')
          AND currency_trans_start_dt BETWEEN cast('2023-06-01' as date) AND cast('2023-09-12' as date)
         group by Tf_fecha, Moneda
        """

usd = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", query) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

usd.createOrReplaceTempView("t_pdlb_usd")

# COMMAND ----------

# MAGIC %md
# MAGIC #### C1. MECO

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   odp.*,
# MAGIC   cab.nombre_cabecera,
# MAGIC   CASE 
# MAGIC     WHEN odp.MONEDA = 13  THEN 'USD' 
# MAGIC     WHEN odp.MONEDA = 142 THEN 'EUR'
# MAGIC     WHEN odp.MONEDA = 36  THEN 'GBP'
# MAGIC   END as Moneda,
# MAGIC   usd.td_moneda*odp.MONTO as Monto_CLP
# MAGIC from analytics_inversiones.odp_meco_bp odp
# MAGIC join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC     on odp.rut_db = cab.rut
# MAGIC left join t_pdlb_usd usd 
# MAGIC   on odp.FECHA = usd.tf_fecha
# MAGIC   and (CASE 
# MAGIC         WHEN odp.MONEDA = 13  THEN 'USD' 
# MAGIC         WHEN odp.MONEDA = 142 THEN 'EUR'
# MAGIC         WHEN odp.MONEDA = 36  THEN 'GBP'
# MAGIC       END) = usd.Moneda
# MAGIC WHERE (
# MAGIC       UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FIP%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%LVIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%LARRAINVIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%LARRAIN VIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%AGF%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDORA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDOR%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDORES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%ASSET%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVESTMENTS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%BTG PACTUAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%BANCHILE%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CAPITAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%ADMINISTRADORA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%UBS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%COMPASS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PERSHING%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%SEGURO%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MORGAN STANLEY%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%STONEX%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MARKET%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%VENTURES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PICTON%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FONDO%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%JPMORGAN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%DVA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%AMERIS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIEROS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MONEDA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%DEUDA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%COLUNQUEN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVESTORS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVERSIONES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PRIVATE%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%STONEX%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%HSBC%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%EQUITY%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%CAPITAL%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%AFP%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENT%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%PERSHING%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%UBS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUNDS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENTS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVERSIONES%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%SECURITIES%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%DEBT%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%ALTERNATIVE%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%ASSET%'
# MAGIC       )
# MAGIC       and fecha >=  cast('2023-06-01' as date)
# MAGIC order by Monto_CLP DESC
# MAGIC       ;

# COMMAND ----------

# MAGIC %md
# MAGIC #### C2. FBP

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   odp.*,
# MAGIC   cab.nombre_cabecera,
# MAGIC   cab.NOMBRE_CLIENTE,
# MAGIC   odp.Monto * usd.td_moneda as Monto_CLP
# MAGIC from analytics_inversiones.odp_web odp
# MAGIC left join t_pdlb_usd usd 
# MAGIC   on odp.FECHA = usd.tf_fecha
# MAGIC   and odp.Moneda = usd.Moneda
# MAGIC join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC     on odp.`Rut Ordenante` = cab.rut
# MAGIC WHERE (UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FIP%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%LV%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%LARRAIN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%AGF%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDORA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDOR%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDORES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%ASSET%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVESTMENTS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%BTG PACTUAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%BANCHILE%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CAPITAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%ADMINISTRADORA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%UBS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%COMPASS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PERSHING%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%SEGURO%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MORGAN STANLEY%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%STONEX%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MARKET%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%VENTURES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PICTON%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FONDO%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%JPMORGAN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%DVA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%AMERIS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIEROS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MONEDA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%DEUDA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%COLUNQUEN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVESTORS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVERSIONES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PRIVATE%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%STONEX%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%HSBC%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%EQUITY%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%CAPITAL%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%AFP%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENT%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%PERSHING%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%UBS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUNDS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENTS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVERSIONES%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%SECURITIES%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%DEBT%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%ALTERNATIVE%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%ASSET%')
# MAGIC       and fecha >=  cast('2023-06-01' as date)
# MAGIC
# MAGIC ORDER BY Monto_CLP DESC
# MAGIC       ;

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   odp1.`Rut Ordenante` as Rut_Origen,
# MAGIC   cab.NOMBRE_CABECERA,
# MAGIC   odp1.`BENEFICIARIO`  as Nombre_Destino,
# MAGIC   odp1.Monto           as Monto,
# MAGIC   odp1.Monto * usd.td_moneda as Monto_CLP
# MAGIC from analytics_inversiones.odp_web odp1
# MAGIC left join t_pdlb_usd usd 
# MAGIC   on odp1.FECHA = usd.tf_fecha
# MAGIC   and odp1.Moneda = usd.Moneda
# MAGIC join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC     on odp1.`Rut Ordenante` = cab.rut
# MAGIC WHERE (UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FIP%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%LV%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%LARRAIN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%AGF%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDORA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDOR%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDORES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%ASSET%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVESTMENTS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%BTG PACTUAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%BANCHILE%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CAPITAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%ADMINISTRADORA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%UBS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%COMPASS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PERSHING%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%SEGURO%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MORGAN STANLEY%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%STONEX%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MARKET%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%VENTURES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PICTON%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FONDO%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%JPMORGAN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%DVA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%AMERIS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIEROS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MONEDA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%DEUDA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%COLUNQUEN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVESTORS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVERSIONES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PRIVATE%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%STONEX%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%HSBC%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%EQUITY%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%CAPITAL%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%AFP%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENT%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%PERSHING%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%UBS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUNDS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENTS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVERSIONES%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%SECURITIES%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%DEBT%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%ALTERNATIVE%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%ASSET%')
# MAGIC       and fecha >  cast('2023-06-01' as date)
# MAGIC
# MAGIC
# MAGIC UNION ALL
# MAGIC
# MAGIC select
# MAGIC   odp2.Rut_DB,
# MAGIC   cab.NOMBRE_CABECERA,
# MAGIC   odp2.`BENEFICIARIO`,
# MAGIC   odp2.MONTO,
# MAGIC   usd.td_moneda*odp2.MONTO as Monto_CLP
# MAGIC from analytics_inversiones.odp_meco_bp odp2
# MAGIC left join t_pdlb_usd usd 
# MAGIC   on odp2.FECHA = usd.tf_fecha
# MAGIC   and odp2.Moneda = usd.Moneda
# MAGIC join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC     on odp2.Rut_DB = cab.rut
# MAGIC WHERE (UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FIP%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%LV%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%LARRAIN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%AGF%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDORA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDOR%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CORREDORES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%ASSET%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVESTMENTS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%BTG PACTUAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%BANCHILE%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%CAPITAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%ADMINISTRADORA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%UBS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%COMPASS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PERSHING%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%SEGURO%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MORGAN STANLEY%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%STONEX%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MARKET%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%VENTURES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PICTON%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FONDO%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%JPMORGAN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%DVA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%AMERIS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%FINANCIEROS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%MONEDA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%DEUDA%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%COLUNQUEN%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVESTORS%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%INVERSIONES%'
# MAGIC       OR UPPER(BENEFICIARIO) LIKE '%PRIVATE%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%STONEX%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%HSBC%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%EQUITY%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%CAPITAL%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%AFP%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENT%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%PERSHING%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%UBS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUNDS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENTS%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVERSION%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%INVERSIONES%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%SECURITIES%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%DEBT%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%ALTERNATIVE%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%FINANCIAL%'
# MAGIC       OR UPPER(BENEFICIARIO)	LIKE	'%ASSET%')
# MAGIC       and fecha >  cast('2023-06-01' as date)
# MAGIC ORDER BY Monto_CLP DESC
# MAGIC       ;

# COMMAND ----------

# MAGIC %md
# MAGIC ###D. TEF

# COMMAND ----------

query = """ 
-- TEF
select 
	mteb.*,
	cab.RUT_CABECERA,
	cab.NOMBRE_CABECERA ,
	cab.SEGMENTO,
	cab.BANQUERO
from DL_BP_BPriv.MP_TEF_EMI_BP mteb 
	join DL_BP_BPriv.WM_CABECERAS_BPR_TEST cab 
		on cab.RUT = mteb.Rut_Or 
where mteb.Fecha_Transaccion between cast('2022-08-01' as date) and cast('2023-07-31' as date)
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", query) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("pdlb_ALERTA_BP_TEF")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table analytics_inversiones.t_pdlb_alerta_bp_eeff_tef as (select * from pdlb_ALERTA_BP_TEF)

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   * 
# MAGIC from analytics_inversiones.t_pdlb_alerta_bp_eeff_tef tef
# MAGIC   join t_pdlb_cabeceras cab
# MAGIC     on cab.RUT = tef.Rut_Or

# COMMAND ----------

# MAGIC %md
# MAGIC ##3. Funnel

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   count(distinct RUT),
# MAGIC   count(distinct RUT_CABECERA)
# MAGIC from analytics_inversiones.t_pdlb_cabeceras

# COMMAND ----------

query = """
        select distinct 
          ie_rut 
        from DL_BP_BPriv.I_AE_RUTERO_BP_HIST
        where ie_anomes_ref = (SELECT MAX(ie_anomes_ref) FROM DL_BP_BPriv.I_AE_RUTERO_BP_HIST)

        """

rutero = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", query) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

rutero.createOrReplaceTempView("t_pdlb_rutero")

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   count(distinct RUT),
# MAGIC   count(distinct RUT_CABECERA)
# MAGIC from analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC   join t_pdlb_rutero rutero on rutero.ie_rut = cab.RUT
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   count (distinct rut),
# MAGIC   count (distinct rut_cabecera)
# MAGIC from (
# MAGIC       select 
# MAGIC         odp1.rut,
# MAGIC         cab.RUT_CABECERA
# MAGIC       from analytics_inversiones.odp_meco_bp odp1
# MAGIC       join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC           on odp1.rut_db = cab.rut
# MAGIC
# MAGIC       union all 
# MAGIC
# MAGIC       select 
# MAGIC         odp2.`Rut Ordenante`,
# MAGIC         cab.RUT_CABECERA
# MAGIC       from analytics_inversiones.odp_web odp2
# MAGIC       join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC           on odp2.`Rut Ordenante` = cab.rut
# MAGIC
# MAGIC       union all 
# MAGIC
# MAGIC       select
# MAGIC         lbtr.`RUT ORDENANTE`,
# MAGIC         cab.RUT_CABECERA
# MAGIC       from analytics_inversiones.lbtr_capra_bp lbtr
# MAGIC       join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC         on lbtr.`RUT ORDENANTE` = cab.RUT
# MAGIC
# MAGIC       union all
# MAGIC
# MAGIC       select 
# MAGIC         tef.Rut_Or,
# MAGIC         cab.RUT_CABECERA
# MAGIC       from analytics_inversiones.t_pdlb_alerta_bp_eeff_tef tef
# MAGIC         join t_pdlb_cabeceras cab
# MAGIC           on cab.RUT = tef.Rut_Or) A
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   Tipo,
# MAGIC   SUM(Monto_CLP),
# MAGIC   count (distinct rut),
# MAGIC   count (distinct rut_cabecera)
# MAGIC from (
# MAGIC       select 
# MAGIC         'ODP MECO' as Tipo,
# MAGIC         odp.rut as RUT,
# MAGIC         cab.RUT_CABECERA as RUT_CABECERA,
# MAGIC         usd.td_moneda*odp.MONTO as Monto_CLP
# MAGIC       from analytics_inversiones.odp_meco_bp odp
# MAGIC       join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC           on odp.rut_db = cab.rut
# MAGIC       left join t_pdlb_usd usd 
# MAGIC         on odp.FECHA = usd.tf_fecha
# MAGIC         and (CASE 
# MAGIC               WHEN odp.MONEDA = 13  THEN 'USD' 
# MAGIC               WHEN odp.MONEDA = 142 THEN 'EUR'
# MAGIC               WHEN odp.MONEDA = 36  THEN 'GBP'
# MAGIC             END) = usd.Moneda
# MAGIC       WHERE (UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%FIP%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%LVIAL%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%LARRAINVIAL%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%LARRAIN VIAL%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%AGF%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%CORREDORA%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%CORREDOR%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%CORREDORES%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%ASSET%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%INVESTMENTS%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%BTG PACTUAL%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%BANCHILE%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%CAPITAL%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%ADMINISTRADORA%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%UBS%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%COMPASS%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%PERSHING%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%SEGURO%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%MORGAN STANLEY%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%STONEX%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%MARKET%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%VENTURES%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%PICTON%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%FONDO%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%JPMORGAN%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%DVA%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%AMERIS%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%FINANCIEROS%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%MONEDA%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%DEUDA%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%COLUNQUEN%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%INVESTORS%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%INVERSIONES%'
# MAGIC             OR UPPER(BENEFICIARIO) LIKE '%PRIVATE%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%STONEX%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%HSBC%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%EQUITY%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%CAPITAL%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%AFP%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENT%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%PERSHING%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%UBS%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%FUNDS%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENTS%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%INVERSION%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%INVERSIONES%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%SECURITIES%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%DEBT%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%ALTERNATIVE%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%FINANCIAL%'
# MAGIC             OR UPPER(BENEFICIARIO)	LIKE	'%ASSET%')
# MAGIC             and fecha >=  cast('2023-06-01' as date)
# MAGIC
# MAGIC       union all 
# MAGIC
# MAGIC       select 
# MAGIC         'ODP WEB' as Tipo,
# MAGIC         odp2.`Rut Ordenante` as RUT,
# MAGIC         cab.RUT_CABECERA     as RUT_CABECERA,
# MAGIC         usd.td_moneda*odp2.MONTO as Monto_CLP
# MAGIC       from analytics_inversiones.odp_web odp2
# MAGIC       join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC           on odp2.`Rut Ordenante` = cab.rut
# MAGIC       left join t_pdlb_usd usd 
# MAGIC         on odp2.FECHA = usd.tf_fecha
# MAGIC         and odp2.Moneda = usd.Moneda
# MAGIC       WHERE ( UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%FIP%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%LV%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%LARRAIN%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%AGF%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%CORREDORA%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%CORREDOR%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%CORREDORES%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%ASSET%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%INVESTMENTS%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%INVERSION%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%BTG PACTUAL%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%BANCHILE%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%CAPITAL%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%ADMINISTRADORA%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%UBS%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%FINANCIAL%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%COMPASS%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%PERSHING%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%SEGURO%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%MORGAN STANLEY%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%STONEX%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%MARKET%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%VENTURES%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%PICTON%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%FONDO%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%JPMORGAN%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%DVA%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%AMERIS%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%FINANCIEROS%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%MONEDA%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%DEUDA%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%COLUNQUEN%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%INVESTORS%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%INVERSIONES%'
# MAGIC         OR UPPER(BENEFICIARIO) LIKE '%PRIVATE%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%STONEX%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%HSBC%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%EQUITY%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%CAPITAL%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%AFP%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENT%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%PERSHING%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%UBS%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%FUNDS%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%INVESTMENTS%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%INVERSION%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%INVERSIONES%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%SECURITIES%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%DEBT%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%ALTERNATIVE%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%FUND%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%FINANCIAL%'
# MAGIC         OR UPPER(BENEFICIARIO)	LIKE	'%ASSET%'
# MAGIC         )
# MAGIC         and odp2.FECHA >=  cast('2023-06-01' as date)
# MAGIC
# MAGIC       union all 
# MAGIC
# MAGIC       select
# MAGIC         'LBTR' as Tipo,
# MAGIC         lbtr.`RUT ORDENANTE` as RUT,
# MAGIC         cab.RUT_CABECERA  as RUT_CABECERA,
# MAGIC         lbtr.MONTO        as MONTO_CLP
# MAGIC       from analytics_inversiones.lbtr_capra_bp lbtr
# MAGIC       join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC         on lbtr.`RUT ORDENANTE` = cab.RUT
# MAGIC       join analytics_inversiones.t_pdlb_entidades_ ef
# MAGIC         on ef.rut_entidad = lbtr.`RUT BENEFICIARIO`
# MAGIC       WHERE LBTR.`FECHA OPERACION` BETWEEN cast('2023-06-01' as date) and cast('2023-08-01' as date)
# MAGIC
# MAGIC       union all
# MAGIC
# MAGIC       select 
# MAGIC         'TEF' as Tipo,
# MAGIC         tef.Rut_Or        as RUT,
# MAGIC         cab.RUT_CABECERA  as RUT_CABECERA,
# MAGIC         tef.Monto         as MONTO_CLP
# MAGIC       from analytics_inversiones.t_pdlb_alerta_bp_eeff_tef tef
# MAGIC         join t_pdlb_cabeceras cab
# MAGIC           on cab.RUT = tef.Rut_Or
# MAGIC         join analytics_inversiones.t_pdlb_entidades_ ef
# MAGIC           on ef.rut_entidad = tef.Rut_Dst
# MAGIC           
# MAGIC           ) A
# MAGIC group by A.Tipo