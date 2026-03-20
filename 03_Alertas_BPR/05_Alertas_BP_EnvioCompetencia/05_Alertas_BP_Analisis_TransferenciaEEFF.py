# Databricks notebook source
# MAGIC %md
# MAGIC # Analisis de Datos: Gatillos Nuevos
# MAGIC Analizar la variable de rescates via aplicativos web para poder determinar el valor del "filtro" para el publico objetivo de la alerta
# MAGIC 2. Determinar la distribucion
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #### Inicializacion 

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_lbtr_dbricks limit 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_lbtr_dbricks as(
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
# MAGIC --    and emisor.FLD_MDPOPE_TIP_OPE in ('PPJJ', 'PPNN') 
# MAGIC )

# COMMAND ----------

!pip install teradatasql
!pip install numpy
!pip install -U seaborn

# COMMAND ----------

## EJERCICIO: Métricas de error en términos de flujos diarios de BP

import pandas as pd
import teradatasql
import seaborn as sns
import datetime
import numpy as np
import matplotlib.pyplot as plt

## Usando Pandas y teradatasql para extraer la data
def query_to_df(query):
  """
  Funcion que se conecta a teradata y devuelve el resultado de una consulta como DataFrame
  """
  with teradatasql.connect(host='teraprod.bci.cl',
                          database='DL_BP_BPriv',
                          user='pdelabo', 
                          password='3094Banco', 
                          logmech='LDAP') as connect:
    df = pd.read_sql(query, connect)
  return df

## convertir datetime to YYYYMM
def convert_string_date_to_integer_yyyymm(string_date):
  """Converts a string date to an integer YYYYMM.
  Args: string_date(The string date to convert).
  Returns: The integer YYYYMM.
  """
  date = datetime.datetime.strptime(string_date, '%Y-%m-%d')
  year = date.year
  month = date.month
  integer_yyyymm = year * 100 + month
  return integer_yyyymm

def plot_hist_percetile(df, variable):
  sns.set(rc={'figure.figsize':(15,10)})
  sns.histplot(data=df, x=variable, kde=True)
  percentiles = np.percentile(df[variable], [5, 25, 50, 75, 100])
  
  # Add the percentiles to the histplot
  for p in percentiles:
    plt.axvline(p, color='blue', linewidth = 1, linestyle = "dashed")
  # Set the start and end of the x-axis
  plt.figure()
  return print(percentiles)

# COMMAND ----------

# MAGIC %md
# MAGIC ### B. Gatillo Dispara a la Competencia

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1. Lectura

# COMMAND ----------

q_transfiere_eeff = """
    select 
        * 
    from DL_BP_BPriv.T_ai_tablon_fuga_diaria_evento_flujo_event_analisis
    where  Tf_fecha  between cast('2022-07-31' as date) and cast('2023-07-31' as date)
--    where abs(Td_TEF_S_EEFF ) + abs(Td_TEF_E_EEFF ) > 0
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_transfiere_eeff) \
    .option("user", 'pdelabo') \
    .option("password", '3094Banco') \
    .option("numPartitions", 4) \
    .load()

df_1.createOrReplaceTempView("pdlb_ALERTA_BP_Analisis_DisparosCompetencia")

# COMMAND ----------

q_saldo_inv = """
    SELECT
      sdab.customer_rut				AS Te_rut,
      cast(sdab.Valuation_Dt as date)	AS Tf_fecha,
      'CDB'							AS Tc_origen,
      SUM(sdab.custodian_value_clp) 	AS Te_monto
    FROM DL_BP_BPriv.Saldo_Diario_ACC_BP sdab
    WHERE cast(sdab.Valuation_Dt as date) BETWEEN cast('2022-07-31' as date) AND cast('2023-07-31' as date)
    GROUP by sdab.customer_rut, sdab.Valuation_Dt

    UNION ALL 

    -- Monto en DAP
    SELECT
      sddb.customer_rut					AS Te_rut,
      cast(sddb.Dap_Balance_Dt as date)		AS Tf_fecha,
      'DAP'								AS Tc_origen,
      SUM(sddb.Dap_Balance_Amt) 			AS Te_monto
    FROM DL_BP_BPriv.Saldo_Diario_Dap_BP sddb 
    WHERE cast(sddb.Dap_Balance_Dt as date) BETWEEN cast('2022-07-31' as date) AND cast('2023-07-31' as date)
    GROUP by sddb.customer_rut, sddb.Dap_Balance_Dt

    UNION ALL 

    -- Monto en FFMM
    SELECT
      sdfb.customer_rut				AS Te_rut,
      cast(sdfb.Balance_Dt as date) 	AS Tf_fecha,
      'FFMM',
      SUM(sdfb.Balance_Amt) 			AS Te_monto
    FROM DL_BP_BPriv.Saldo_Diario_Ffmm_BP sdfb
    WHERE cast(sdfb.Balance_Dt as date) BETWEEN cast('2022-07-31' as date) AND cast('2023-07-31' as date)
    GROUP by sdfb.customer_rut, sdfb.Balance_Dt
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_saldo_inv) \
    .option("user", 'pdelabo') \
    .option("password", '3094Banco') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("pdlb_ALERTA_BP_Analisis_DisparosCompetencia_saldoinv")

# COMMAND ----------

q_cabeceras = """
    select * from DL_BP_BPriv.AI_CABECERAS_BP_HIST acbh where periodo_ref = 202212
  """

df_3 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", '3094Banco') \
    .option("numPartitions", 4) \
    .load()

df_3.createOrReplaceTempView("pdlb_ALERTA_BP_Analisis_DisparosCompetencia_cabeceras")

# COMMAND ----------

q_EEFF_salida = """
    SELECT 
        a.Te_rut_pagador 	AS Te_rut
        , a.Tf_dia_ref 		AS Tf_fecha
        , 'S' 				AS Tc_dir_flujo
        , -sum(	CASE 	WHEN 
                  (a.Te_rut_beneficiario >= 50000000
                  AND b.rut_entidad  IS NULL 
                  AND a.Te_rut_beneficiario <> a.Te_rut_pagador) THEN a.Td_monto 
                ELSE 0 
            end) AS Td_amt_empresas
        , -sum(	CASE 	WHEN (a.Te_rut_beneficiario < 50000000 
                    AND b.rut_entidad IS null 
                    AND a.Te_rut_beneficiario <> a.Te_rut_pagador) 	
                    THEN a.Td_monto 
                ELSE 0 
            end) AS Td_amt_personas
        , -sum(	CASE 	WHEN 	(b.rut_entidad IS NULL 
                    AND a.Te_rut_beneficiario = a.Te_rut_pagador)
                  THEN a.Td_monto 
                ELSE 0 
            END * a.Te_otros_bancos) AS Td_amt_simismo_fuera
        , -sum(	CASE 
              WHEN b.rut_entidad IS NOT NULL THEN a.Td_monto 
              ELSE 0 
            END) AS Td_amt_eeff
        , b.nombre_entidad 
        , b.categoria
        ,sa.FinServ__Age__pc	as Edad
        ,sa.bci_rut_conyuge__c	as Conyuge,
        case when Te_rut_pagador > 50000000 then 'PJ' ELSE 'PN' END as Tipo_Persona
      FROM DL_BP_BPriv.T_ai_extraccion_mp_salida_flujo a --- VOLVER ACA
      LEFT JOIN Mkt_Analytics_Per_Tb.ai_entidades_financieras b 
        ON a.Te_rut_beneficiario = b.rut_entidad 
        AND b.categoria <> 'SOC. ADM. DE FONDOS DE PENSIONES'
      LEFT JOIN DL_BP_BPriv.SF_ACCOUNT sa 
		ON sa.bci_cli_rut__c = a.Te_rut_pagador
      where b.rut_entidad IS NOT NULL 
            and a.Tf_dia_ref between cast('2022-07-31' as date) and cast('2023-07-31' as date)
      GROUP BY Te_rut, Tf_fecha, b.nombre_entidad , b.categoria,sa.FinServ__Age__pc
        ,sa.bci_rut_conyuge__c
  """

df_4 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_EEFF_salida) \
    .option("user", 'pdelabo') \
    .option("password", '3094Banco') \
    .option("numPartitions", 4) \
    .load()

df_4.createOrReplaceTempView("pdlb_ALERTA_BP_Analisis_DisparosCompetencia_salidaEEFF")

# COMMAND ----------

q_EEFF_salida_hist = """
    SELECT 
        a.Te_rut_pagador 	AS Te_rut
        , a.Tf_dia_ref 		AS Tf_fecha
        , 'S' 				AS Tc_dir_flujo
        , -sum(	CASE 	WHEN 
                  (a.Te_rut_beneficiario >= 50000000
                  AND b.rut_entidad  IS NULL 
                  AND a.Te_rut_beneficiario <> a.Te_rut_pagador) THEN a.Td_monto 
                ELSE 0 
            end) AS Td_amt_empresas
        , -sum(	CASE 	WHEN (a.Te_rut_beneficiario < 50000000 
                    AND b.rut_entidad IS null 
                    AND a.Te_rut_beneficiario <> a.Te_rut_pagador) 	
                    THEN a.Td_monto 
                ELSE 0 
            end) AS Td_amt_personas
        , -sum(	CASE 	WHEN 	(b.rut_entidad IS NULL 
                    AND a.Te_rut_beneficiario = a.Te_rut_pagador)
                  THEN a.Td_monto 
                ELSE 0 
            END * a.Te_otros_bancos) AS Td_amt_simismo_fuera
        , -sum(	CASE 
              WHEN b.rut_entidad IS NOT NULL THEN a.Td_monto 
              ELSE 0 
            END) AS Td_amt_eeff
        , b.nombre_entidad 
        , b.categoria
      FROM DL_BP_BPriv.T_ai_extraccion_mp_salida_flujo a --- VOLVER ACA
      LEFT JOIN Mkt_Analytics_Per_Tb.ai_entidades_financieras b 
        ON a.Te_rut_beneficiario = b.rut_entidad 
        AND b.categoria <> 'SOC. ADM. DE FONDOS DE PENSIONES'
      where b.rut_entidad IS NOT NULL 
      GROUP BY Te_rut, Tf_fecha, b.nombre_entidad , b.categoria
  """

df_5 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_EEFF_salida_hist) \
    .option("user", 'pdelabo') \
    .option("password", '3094Banco') \
    .option("numPartitions", 4) \
    .load()

df_5.createOrReplaceTempView("pdlb_ALERTA_BP_Analisis_DisparosCompetencia_salidaEEFF_hist")

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Tabla de Evolucion

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   year(salida.Tf_fecha)         Anno,
# MAGIC   count(distinct salida.Te_rut) Numero_Clientes,
# MAGIC   count(distinct cab.rut_cabecera)  Numero_Cabeceras,
# MAGIC   count(distinct salida.Te_rut, salida.Tf_fecha, salida.Td_amt_eeff, salida.nombre_entidad) Numero_Operaciones,
# MAGIC   sum(salida.Td_amt_eeff) * -1 as Suma,
# MAGIC   salida.categoria
# MAGIC from pdlb_ALERTA_BP_Analisis_DisparosCompetencia_salidaEEFF_hist salida
# MAGIC   join pdlb_ALERTA_BP_Analisis_DisparosCompetencia_cabeceras cab
# MAGIC     on cab.rut = salida.Te_rut
# MAGIC group by Anno, salida.categoria
# MAGIC order by Anno desc

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Año actual

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   '1Y',
# MAGIC   count (distinct rut.Te_rut) as Numero_Clientes,
# MAGIC   count(distinct ca.Td_rut_cabecera) as Numero_Cabeceras,
# MAGIC   count(distinct rut.Te_rut, rut.Tf_fecha, rut.EEFF_Salida) Numero_Operaciones,
# MAGIC   SUM(rut.EEFF_Salida) * -1 as Suma,
# MAGIC   rut.categoria
# MAGIC from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_salida rut
# MAGIC   join pdlb_ALERTA_BP_Analisis_DisparosCompetencia_cabeceras cab
# MAGIC     on cab.rut = rut.Te_rut
# MAGIC   join (select distinct td_rut_cabecera from analytics_inversiones.t_pdlb_alerta_bp_disparos_eeff_cab)ca
# MAGIC     on ca.td_rut_cabecera = cab.rut_cabecera
# MAGIC group by rut.categoria

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2. Analisis

# COMMAND ----------

# MAGIC %md
# MAGIC ##### 2.0 Publico Objetivo

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Tablon

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table analytics_inversiones.pdlb_ALERTA_BP_Disparos_EEFF as(
# MAGIC select 
# MAGIC   flujo.Td_rut,
# MAGIC   flujo.Td_rut_cabecera,
# MAGIC   cabeceras.segmento,
# MAGIC   cabeceras.banquero,
# MAGIC   cabeceras.gerente,
# MAGIC   flujo.tf_fecha,
# MAGIC   SUM(CASE WHEN saldo_inv.Tc_origen = 'FFMM'  THEN saldo_inv.Te_monto ELSE 0 END)  as Saldo_FFMM,
# MAGIC   SUM(CASE WHEN saldo_inv.Tc_origen = 'CDB'   THEN saldo_inv.Te_monto ELSE 0 END)  as Saldo_CDB,
# MAGIC   SUM(CASE WHEN saldo_inv.Tc_origen = 'DAP'   THEN saldo_inv.Te_monto ELSE 0 END)  as Saldo_DAP,
# MAGIC   SUM(flujo.Td_SALDO_VISTA) + SUM(flujo.Td_SALDO_VISTA_MX) as Saldo_Vista_Cons,
# MAGIC   SUM(saldo_inv.Te_monto) as Saldo_Inv_Cons,
# MAGIC   SUM(flujo.Td_TEF_S_EEFF) as EEFF_Salida,
# MAGIC   SUM(flujo.Td_TEF_E_EEFF) as EEFF_Entrada
# MAGIC from  pdlb_ALERTA_BP_Analisis_DisparosCompetencia flujo
# MAGIC left join pdlb_ALERTA_BP_Analisis_DisparosCompetencia_saldoinv saldo_inv
# MAGIC   on flujo.tf_fecha = saldo_inv.Tf_fecha
# MAGIC   and saldo_inv.Te_rut = flujo.Td_rut
# MAGIC left join pdlb_ALERTA_BP_Analisis_DisparosCompetencia_cabeceras cabeceras
# MAGIC   on cabeceras.rut = flujo.Td_Rut
# MAGIC group by flujo.Td_rut,
# MAGIC   flujo.Td_rut_cabecera,
# MAGIC   cabeceras.segmento,
# MAGIC   cabeceras.banquero,
# MAGIC   cabeceras.gerente,
# MAGIC   flujo.tf_fecha)

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.pdlb_ALERTA_BP_Disparos_EEFF 
# MAGIC order by td_rut, Td_rut_cabecera, tf_fecha desc
# MAGIC limit 10;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace temporary view T_pdlb_ALERTA_BP_Disparos_EEFF_cab_aux as (
# MAGIC Select
# MAGIC   Td_rut_cabecera,
# MAGIC   tf_fecha,
# MAGIC   cabeceras.segmento,
# MAGIC   cabeceras.banquero,
# MAGIC   cabeceras.gerente,
# MAGIC   -1 * SUM(EEFF_Salida) as EE_Salida,
# MAGIC   SUM(Saldo_Vista_Cons) as Saldo_Vista,
# MAGIC   SUM(Saldo_Inv_Cons)   as Saldo_Inv
# MAGIC from analytics_inversiones.pdlb_ALERTA_BP_Disparos_EEFF cabeceras
# MAGIC group by Td_rut_cabecera,
# MAGIC   tf_fecha,
# MAGIC   cabeceras.segmento,
# MAGIC   cabeceras.banquero,
# MAGIC   cabeceras.gerente
# MAGIC );

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Saldos Cuentas Corriente por RUT

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count (distinct cab.Td_rut_cabecera),
# MAGIC   count(distinct ruts.td_rut)
# MAGIC from pdlb_ALERTA_BP_Disparos_EEFF cab
# MAGIC left join (SELECT Td_rut_cabecera, td_rutpdlb_ALERTA_BP_Disparos_EEFF ruts
# MAGIC   on cab.Td_rut_cabecera = ruts.Td_rut_cabecera
# MAGIC where cab.Saldo_Vista_Cons > 100000000;

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Funnel Clientes - Saldo Vista + Saldo Inversiones

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace temporary view T_pdlb_ALERTA_BP_Disparos_EEFF_cab_aux_2 as (
# MAGIC Select distinct 
# MAGIC   Td_rut_cabecera
# MAGIC from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_cab_aux cabeceras
# MAGIC where Saldo_Vista > 100000000 and Saldo_Inv > 100000000
# MAGIC group by Td_rut_cabecera
# MAGIC );

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count(distinct cab.td_rut_cabecera),
# MAGIC   count(distinct cab.td_rut)
# MAGIC from analytics_inversiones.pdlb_ALERTA_BP_Disparos_EEFF cab
# MAGIC join T_pdlb_ALERTA_BP_Disparos_EEFF_cab_aux_2 rut
# MAGIC   on rut.td_rut_cabecera = cab.Td_rut_cabecera

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Funnel Clientes - Saldo Vista + Saldo Inversiones + EEFF

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table T_pdlb_ALERTA_BP_Disparos_EEFF_cab as (
# MAGIC Select
# MAGIC   cabeceras.Td_rut_cabecera,
# MAGIC   cabeceras.tf_fecha,
# MAGIC   cabeceras.segmento,
# MAGIC   cabeceras.banquero,
# MAGIC   cabeceras.gerente,
# MAGIC   -1 * SUM(EEFF_Salida) as EE_Salida,
# MAGIC   SUM(Saldo_Vista_Cons) as Saldo_Vista,
# MAGIC   SUM(Saldo_Inv_Cons)   as Saldo_Inv
# MAGIC from analytics_inversiones.pdlb_ALERTA_BP_Disparos_EEFF cabeceras
# MAGIC join T_pdlb_ALERTA_BP_Disparos_EEFF_cab_aux_2 filtro
# MAGIC   on filtro.td_rut_cabecera = cabeceras.Td_rut_cabecera
# MAGIC group by cabeceras.Td_rut_cabecera,
# MAGIC   cabeceras.tf_fecha,
# MAGIC   cabeceras.segmento,
# MAGIC   cabeceras.banquero,
# MAGIC   cabeceras.gerente
# MAGIC HAVING abs(SUM(EEFF_Salida)) > 0
# MAGIC );

# COMMAND ----------

# MAGIC %sql
# MAGIC Select distinct 
# MAGIC   count(distinct Td_rut_cabecera),
# MAGIC   SUM(EE_Salida)
# MAGIC from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_cab cabeceras
# MAGIC where segmento is not null
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Funnel Clientes - # Cuentas que disparan

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count (distinct rut.td_rut) 
# MAGIC from analytics_inversiones.pdlb_alerta_bp_disparos_eeff rut
# MAGIC   join analytics_inversiones.t_pdlb_alerta_bp_disparos_eeff_cab ca
# MAGIC     on ca.Td_rut_cabecera = rut.Td_rut_cabecera
# MAGIC     and ca.segmento is not null
# MAGIC where abs(EEFF_Salida) > 0

# COMMAND ----------

# MAGIC %md
# MAGIC ##### 2.1 Caracterizacion

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC COUNT(DISTINCT cab.Td_rut_cabecera)
# MAGIC from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_cab cab
# MAGIC where cab.segmento is not null

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Caracterizacion Segmento

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   segmento
# MAGIC   ,COUNT(DISTINCT cab.Td_rut_cabecera)
# MAGIC   ,sum(cab.EE_Salida)
# MAGIC from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_cab cab
# MAGIC group by segmento

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Caracterizacion Banquero

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   cab.gerente as Gerente
# MAGIC   ,COUNT(DISTINCT cab.Td_rut_cabecera) as Cabeceras
# MAGIC   ,sum(cab.EE_Salida) Monto_Enviado
# MAGIC from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_cab cab
# MAGIC group by cab.gerente
# MAGIC order by Monto_Enviado desc

# COMMAND ----------

df_aux = spark.sql("""
select 
  cab.gerente as Gerente
  ,banquero as Banquero
  ,COUNT(DISTINCT cab.Td_rut_cabecera) as Cabeceras
  ,sum(cab.EE_Salida) Monto_Enviado
from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_cab cab
group by cab.gerente
  ,banquero
""")


# COMMAND ----------

import plotly.express as px

fig = px.bar(df_aux.toPandas(), x="Gerente", y="Monto_Enviado", 
             color="Banquero", 
             title="Monto EEFF ",
             labels={"Monto_Enviado": "Monto Enviado", "Banquero": "Banquero", "Gerente": "Gerente"},
             color_discrete_map={"gold": "gold", "silver": "silver", "bronze": "#c96"},
             template="simple_white")

#fig = px.add_line(df_aux.toPandas(), x="Gerente", y="Cabeceras")
fig.update_layout(legend=dict(yanchor="top", y=-0.3, orientation="h"), yaxis_title=None, title=None)
fig.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##### 2.2 Envio Dinero

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Caracterizacion Envio EEFF

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_salida as (
# MAGIC select 
# MAGIC   flujo.Te_rut,
# MAGIC   cab.Td_rut_cabecera,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero,
# MAGIC   cab.gerente,
# MAGIC   flujo.tf_fecha,
# MAGIC   flujo.nombre_entidad,
# MAGIC   flujo.categoria,
# MAGIC   flujo.edad,
# MAGIC   flujo.Conyuge,
# MAGIC   flujo.tipo_persona,
# MAGIC   SUM(flujo.Td_amt_EEFF) as EEFF_Salida
# MAGIC from  pdlb_ALERTA_BP_Analisis_DisparosCompetencia_salidaEEFF flujo
# MAGIC join (SELECT DISTINCT 
# MAGIC           ruts.Td_rut, 
# MAGIC           ruts.td_rut_cabecera
# MAGIC         from analytics_inversiones.pdlb_ALERTA_BP_Disparos_EEFF ruts)ruts
# MAGIC         on ruts.Td_rut = flujo.Te_rut
# MAGIC join (SELECT DISTINCT 
# MAGIC           cab.Td_rut_cabecera,
# MAGIC           cab.segmento,
# MAGIC           cab.banquero,
# MAGIC           cab.gerente 
# MAGIC       from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_cab cab)cab
# MAGIC   on cab.Td_rut_cabecera = ruts.Td_rut_cabecera
# MAGIC where cab.segmento is not null
# MAGIC group by flujo.Te_rut,
# MAGIC   cab.Td_rut_cabecera,
# MAGIC   cab.segmento,
# MAGIC   cab.banquero,
# MAGIC   cab.gerente,
# MAGIC   flujo.tf_fecha,
# MAGIC   flujo.nombre_entidad,
# MAGIC   flujo.categoria,
# MAGIC   flujo.edad,
# MAGIC   flujo.Conyuge,
# MAGIC   flujo.tipo_persona
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC --  categoria,  
# MAGIC   -1 * sum(EEFF_Salida) as Suma,
# MAGIC   count(distinct Td_rut_cabecera),
# MAGIC   count(distinct Te_rut),
# MAGIC   count(distinct tf_fecha, Te_rut, nombre_entidad)
# MAGIC from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_salida
# MAGIC where segmento is not null
# MAGIC --group by categoria
# MAGIC order by -1 * sum(EEFF_Salida) desc

# COMMAND ----------

df_2 = spark.sql("""
select 
  categoria, 
  nombre_entidad,
  count(distinct td_rut_cabecera),
  -1 * SUM(EEFF_Salida) Monto 
from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_salida
group by categoria, nombre_entidad
order by Monto desc""")

# COMMAND ----------

import plotly.express as px

fig = px.bar(df_2.toPandas(), x="categoria", y="Monto", 
             color="nombre_entidad", 
             title="Monto EEFF ",
             color_discrete_map={"gold": "gold", "silver": "silver", "bronze": "#c96"},
             template="simple_white")

#fig = px.add_line(df_aux.toPandas(), x="Gerente", y="Cabeceras")
#fig.update_layout(legend=dict(yanchor="top", y = -2, orientation="h", itemwidth=30), font=dict(size=8), yaxis_title=None, title=None, xaxis_title=None, height=500,)
fig.update_layout(legend=None, font=dict(size=8), yaxis_title=None, title=None, xaxis_title=None, height=500,)
fig.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##### 2.3 Edades y Quienes Mandan

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Tipo_Persona,
# MAGIC   count(*),
# MAGIC   avg(edad),
# MAGIC   median(edad),
# MAGIC   count(distinct td_rut_cabecera),
# MAGIC   count(distinct te_rut),
# MAGIC   count(distinct te_rut, tf_fecha, nombre_entidad),
# MAGIC   -1 * SUM(EEFF_Salida) Monto ,
# MAGIC   sum(case when Conyuge is not null then 1 else 0 end),
# MAGIC   sum(case when td_rut_cabecera = te_rut then 1 else 0 end)
# MAGIC from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_salida
# MAGIC group by Tipo_Persona
# MAGIC order by Monto desc
# MAGIC

# COMMAND ----------

import numpy as np

## plotear rescate normalizado en LOG
disparos_eeff_rut = df_eeff.toPandas().groupby(['Td_rut', 'Tf_fecha', 'Segmento']).agg({'Monto': 'sum'}).reset_index()
disparos_eeff_rut.display()
disparos_eeff_rut['Monto (Log)'] = np.log10(abs(disparos_eeff_rut['Monto'])).astype('float')
plot_hist_percetile(disparos_eeff_rut, 'Monto (Log)')

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3. Metricas

# COMMAND ----------

df_eeff = spark.sql("""
SELECT 
  Te_rut as Td_rut,
  Td_rut_cabecera,
  segmento as Segmento,
  banquero as Banquero,
  gerente as Gerente,
  tf_fecha as Tf_fecha,
  nombre_entidad as Entidad,
  categoria as Categoria,
  EEFF_Salida * -1 as Monto
FROM analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_salida""")
df_eeff.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ##### 3.1 Distribuciones

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Agrupado

# COMMAND ----------

import numpy as np

## plotear rescate normalizado en LOG
disparos_eeff_rut = df_eeff.toPandas().groupby(['Td_rut', 'Tf_fecha', 'Segmento']).agg({'Monto': 'sum'}).reset_index()
disparos_eeff_rut.display()
disparos_eeff_rut['Monto (Log)'] = np.log10(abs(disparos_eeff_rut['Monto'])).astype('float')
plot_hist_percetile(disparos_eeff_rut, 'Monto (Log)')

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   avg(EEFF_Salida * -1)   as Promedio,
# MAGIC   median(EEFF_Salida * -1)
# MAGIC FROM analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_salida

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Segmento

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   segmento,
# MAGIC   count(*) as numero,
# MAGIC   avg(EEFF_Salida * -1)   as Promedio,
# MAGIC   median(EEFF_Salida * -1) as Mediana,
# MAGIC   SUM(EEFF_Salida * -1)
# MAGIC FROM analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_salida
# MAGIC group by segmento
# MAGIC order by numero, promedio

# COMMAND ----------

plt.figure(figsize=(9,9))
plt.title("Distribucion Envio Entidades Financieras")

sns.kdeplot(data=disparos_eeff_rut, x="Monto (Log)", hue="Segmento", fill=True, common_norm=False, alpha=0.4)
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC select count(*), median(EEFF_Salida * -1) from analytics_inversiones.T_pdlb_ALERTA_BP_Disparos_EEFF_salida

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3. Win-rate

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Partimos por definir una ventana de 15 dias para tener la captacion natural

# COMMAND ----------

