# Databricks notebook source
# MAGIC %md
# MAGIC # Analisis de Fuga: Caracterizacion + Determinar Período
# MAGIC https://bcibank.atlassian.net/jira/software/projects/AIN/boards/3510?assignee=712020%3Adeb50e83-3aeb-4e05-82c3-4d05343189b5&selectedIssue=AIN-126
# MAGIC
# MAGIC Se busca determinar ventanas de tiempo, y caracterizar a los clientes de la BP
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #### Inicializacion 

# COMMAND ----------

# MAGIC %matplotlib inline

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

query = """
-- AUM POR PRODUCTO
select 
	Tc_origen,
	SUM(Te_monto)
from EDW_TEMPUSU.T_AI_SaldoInversion_BP  
where Tf_fecha = cast('2023-07-31' as date)
group by Tc_origen;
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", query) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

# COMMAND ----------

query = """
-- CLIENTES
select 
	count(distinct Te_rut_cabecera),
	count(distinct Te_rut)
from EDW_TEMPUSU.T_AI_SaldoInversion_BP_cons  saldo
join DL_BP_BPriv.WM_CABECERAS_BPR_TEST wcbt 
	on wcbt.RUT = saldo.Te_rut 
where 	Tf_fecha = cast('2023-07-31' as date)
		and Te_monto > 0
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", query) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

# COMMAND ----------

# MAGIC %md
# MAGIC #### 0. Lectura

# COMMAND ----------

q_cabeceras = """
    select distinct
      acb.rut_cabecera,
      acb.rut,
      acb.segmento,
      (select BANQUERO from DL_BP_BPriv.WM_CABECERAS_BPR_TEST where RUT = acb.RUT_CABECERA) as BANQUERO ,
      cli.perfil_inv
    from DL_BP_BPriv.AI_CABECERAS_BP acb
      join DL_BP_BPriv.WM_CABECERAS_BPR_TEST capra
        on capra.rut_cabecera = acb.rut_cabecera
    left join  Edm_Dminvers_Bpr_Vw.PERFIL_CLIENTE cli on acb.rut_cabecera = cli.Cli_Rut 
    where acb.periodo_ref = (SELECT MAX(periodo_ref) from DL_BP_BPriv.AI_CABECERAS_BP acb)
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df_1.createOrReplaceTempView("pdlb_ALERTA_BP_Cabeceras")

q_rutero = """
    select distinct
      rutero.*
    from DL_BP_BPriv.I_AE_RUTERO_BP_HIST rutero
    join DL_BP_BPriv.WM_CABECERAS_BPR_TEST capra
      on rutero.ie_rut = capra.rut
    where rutero.ie_anomes_ref = (select max(ie_anomes_ref) from DL_BP_BPriv.I_AE_RUTERO_BP_HIST)
"""

df_2 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_rutero) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df_2.createOrReplaceTempView("pdlb_ALERTA_BP_Rutero")

# COMMAND ----------

q_saldo_inv = """
SELECT
  sdab.customer_rut					AS Te_rut,
  cast(sdab.Valuation_Dt as date)	AS Tf_fecha,
  'CDB'								AS Tc_origen,
  SUM(sdab.custodian_value_clp) 	AS Te_monto
FROM DL_BP_BPriv.Saldo_Diario_ACC_BP sdab
WHERE cast(sdab.Valuation_Dt as date) BETWEEN cast('2018-07-31' as date) AND cast('2023-07-31' as date)
GROUP by sdab.customer_rut, sdab.Valuation_Dt

UNION ALL 

-- Monto en DAP
SELECT
  sddb.customer_rut						AS Te_rut,
  cast(sddb.Dap_Balance_Dt as date)		AS Tf_fecha,
  'DAP'									AS Tc_origen,
  SUM(sddb.Dap_Balance_Amt) 			AS Te_monto
FROM DL_BP_BPriv.Saldo_Diario_Dap_BP sddb 
WHERE cast(sddb.Dap_Balance_Dt as date) BETWEEN cast('2018-07-31' as date) AND cast('2023-07-31' as date)
GROUP by sddb.customer_rut, sddb.Dap_Balance_Dt

UNION ALL 

-- Monto en FFMM
SELECT
  sdfb.customer_rut					AS Te_rut,
  cast(sdfb.Balance_Dt as date) 	AS Tf_fecha,
  'FFMM',
  SUM(sdfb.Balance_Amt) 			AS Te_monto
FROM DL_BP_BPriv.Saldo_Diario_Ffmm_BP sdfb
WHERE cast(sdfb.Balance_Dt as date) BETWEEN cast('2018-07-31' as date) AND cast('2023-07-31' as date)
GROUP by sdfb.customer_rut, sdfb.Balance_Dt
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_saldo_inv) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df_1.createOrReplaceTempView("pdlb_ALERTA_BP_SaldoInv")

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1. Caracterizacion

# COMMAND ----------

# MAGIC %md
# MAGIC Público - Dimensionamiento
# MAGIC
# MAGIC Quiero entender el AUM de los clientes. 
# MAGIC
# MAGIC ¿Cuántos clientes tienen AUM en el último año? Cliente / Cabecera
# MAGIC
# MAGIC ¿Cuantos clientes hoy no tienen AUM?
# MAGIC
# MAGIC ¿Cuánto tiempo persiste el AUM?

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table T_pdlb_Saldo_Inv_hist_cabecera as (
# MAGIC
# MAGIC select 
# MAGIC   saldo_inv.Tf_fecha                Fecha,
# MAGIC   cab.rut_cabecera                  Rut_Cabecera,
# MAGIC   cab.segmento                      Segmento, 
# MAGIC   cab.banquero                      Banquero,
# MAGIC   cab.Perfil_Inv                    Perfil,
# MAGIC   sum(saldo_inv.Te_monto)           as Suma
# MAGIC from pdlb_ALERTA_BP_SaldoInv saldo_inv
# MAGIC left join pdlb_ALERTA_BP_Cabeceras cab
# MAGIC     on cab.rut = saldo_inv.Te_rut
# MAGIC group by Fecha, Rut_Cabecera, Segmento, Banquero, Perfil
# MAGIC order by Fecha desc);

# COMMAND ----------

# MAGIC %sql
# MAGIC select sum(suma)/1000000 from analytics_inversiones.T_pdlb_Saldo_Inv_hist_cabecera where fecha = cast('2023-07-31' as date);

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table T_pdlb_Saldo_Inv_hist as (
# MAGIC
# MAGIC select 
# MAGIC   saldo_inv.Tf_fecha                Fecha,
# MAGIC   cab.rut_cabecera                  Rut_Cabecera,
# MAGIC   cab.segmento                      Segmento, 
# MAGIC   cab.banquero                      Banquero,
# MAGIC   cab.rut                           Rut_Cliente,
# MAGIC   saldo_inv.Tc_Origen               Producto,
# MAGIC   sum(saldo_inv.Te_monto)           as Suma
# MAGIC from pdlb_ALERTA_BP_SaldoInv saldo_inv
# MAGIC   join pdlb_ALERTA_BP_Cabeceras cab
# MAGIC     on cab.rut = saldo_inv.Te_rut
# MAGIC group by Fecha, Rut_Cabecera, Segmento, Banquero, Rut_Cliente, Producto
# MAGIC order by Fecha desc);

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Diagrama de Venn

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count(*),
# MAGIC   sum(case when saldo_inv.Rut_Cliente >= 50000000 then 1 else 0 end) as PJ,
# MAGIC   sum(case when saldo_inv.Rut_Cliente < 50000000 then 1 else 0 end) as PN,
# MAGIC   sum(case when saldo_inv.Rut_Cliente >= 50000000 then 1 else 0 end) / count(*) as PJ,
# MAGIC   sum(case when saldo_inv.Rut_Cliente < 50000000 then 1 else 0 end) / count(*) as PN
# MAGIC from analytics_inversiones.T_pdlb_Saldo_Inv_hist saldo_inv
# MAGIC where saldo_inv.fecha = cast('2023-07-31' as date)

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Tabla de Evolucion

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   year(saldo_inv.Fecha)                       Anno,
# MAGIC   count(distinct saldo_inv.Rut_Cliente)       Numero_Clientes,
# MAGIC   SUM(saldo_inv.Suma)                         as Monto
# MAGIC from analytics_inversiones.T_pdlb_Saldo_Inv_hist saldo_inv
# MAGIC where (month(saldo_inv.Fecha) = 12 and day(saldo_inv.Fecha) = 31 and year(saldo_inv.Fecha) < 2023) 
# MAGIC       or  (month(saldo_inv.Fecha) = 7 and day(saldo_inv.Fecha) = 31 and year(saldo_inv.Fecha) = 2023) 
# MAGIC group by year(saldo_inv.Fecha)  
# MAGIC order by Anno desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   year(saldo_inv.Fecha)                       Anno,
# MAGIC   count(distinct saldo_inv.Rut_Cliente)       Numero_Clientes,
# MAGIC   SUM(CASE WHEN saldo_inv.Producto = 'FFM' THEN saldo_inv.suma ELSE 0 END)                         as Monto_FFMM,
# MAGIC   SUM(CASE WHEN saldo_inv.Producto = 'CDB' THEN saldo_inv.suma ELSE 0 END)                         as Monto_CBD,
# MAGIC   SUM(CASE WHEN saldo_inv.Producto = 'DAP' THEN saldo_inv.suma ELSE 0 END)                         as Monto_DAP
# MAGIC from analytics_inversiones.T_pdlb_Saldo_Inv_hist saldo_inv
# MAGIC where (month(saldo_inv.Fecha) = 12 and day(saldo_inv.Fecha) = 31 and year(saldo_inv.Fecha) < 2023) 
# MAGIC       or  (month(saldo_inv.Fecha) = 7 and day(saldo_inv.Fecha) = 31 and year(saldo_inv.Fecha) = 2023) 
# MAGIC group by year(saldo_inv.Fecha)  
# MAGIC order by Anno desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   year(saldo_inv.Fecha)                       Anno,
# MAGIC   count(distinct saldo_inv.Rut_Cabecera)       Numero_Clientes,
# MAGIC   SUM(saldo_inv.Suma)                         as Monto
# MAGIC from analytics_inversiones.t_pdlb_saldo_inv_hist_cabecera saldo_inv
# MAGIC where (month(saldo_inv.Fecha) = 12 and day(saldo_inv.Fecha) = 31 and year(saldo_inv.Fecha) < 2023) 
# MAGIC       or  (month(saldo_inv.Fecha) = 7 and day(saldo_inv.Fecha) = 31 and year(saldo_inv.Fecha) = 2023) 
# MAGIC group by year(saldo_inv.Fecha)  
# MAGIC order by Anno desc

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Año actual

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   saldo_inv.Tf_fecha                Fecha,
# MAGIC   cab.segmento                      Segmento,
# MAGIC   count(distinct cab.rut_cabecera)  Numero_Cabeceras,
# MAGIC   sum(saldo_inv.Te_monto)           as Suma
# MAGIC from pdlb_ALERTA_BP_SaldoInv saldo_inv
# MAGIC   join pdlb_ALERTA_BP_Cabeceras cab
# MAGIC     on cab.rut = saldo_inv.Te_rut
# MAGIC where saldo_inv.Tf_fecha between dateadd(year, -1, cast('2023-07-31' as date)) and cast('2023-07-31' as date)
# MAGIC group by Fecha, Segmento
# MAGIC having Suma > 0 and segmento in ('AFLUENTE', 'DIRECTO CORE', 'DIRECTO UPPER')
# MAGIC order by Fecha desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   saldo_inv.Tf_fecha                Fecha,
# MAGIC   cab.segmento                      Segmento,
# MAGIC   count(distinct cab.rut_cabecera)  Numero_Cabeceras,
# MAGIC   sum(saldo_inv.Te_monto)           as Suma
# MAGIC from pdlb_ALERTA_BP_SaldoInv saldo_inv
# MAGIC   join pdlb_ALERTA_BP_Cabeceras cab
# MAGIC     on cab.rut = saldo_inv.Te_rut
# MAGIC where saldo_inv.Tf_fecha between dateadd(year, -1, cast('2023-07-31' as date)) and cast('2023-07-31' as date)
# MAGIC group by Fecha, Segmento
# MAGIC having Suma > 0 and segmento in ('MFO', 'SFO')
# MAGIC order by Fecha desc

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Preguntas

# COMMAND ----------

# MAGIC %md
# MAGIC Público - Dimensionamiento
# MAGIC
# MAGIC Quiero entender el AUM de los clientes. 
# MAGIC
# MAGIC ¿Cuántos clientes tienen AUM en el último año? Cliente / Cabecera
# MAGIC
# MAGIC ¿Cuantos clientes hoy no tienen AUM?
# MAGIC
# MAGIC ¿Cuánto tiempo persiste el AUM?

# COMMAND ----------

# MAGIC %md
# MAGIC ###### a) Clientes con AUM en el Ultimo Año

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   count(distinct inv.Rut_Cabecera)
# MAGIC   ,count(distinct inv.Rut_Cliente)
# MAGIC from analytics_inversiones.t_pdlb_saldo_inv_hist inv
# MAGIC left join pdlb_ALERTA_BP_Cabeceras cab
# MAGIC   on cab.rut = inv.Rut_Cliente
# MAGIC where inv.Suma > 0 and inv.Fecha = cast('2023-07-31' as date)
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   cab.segmento
# MAGIC   ,count(distinct inv.Rut_Cabecera)
# MAGIC   ,count(distinct inv.Rut_Cliente)
# MAGIC from analytics_inversiones.t_pdlb_saldo_inv_hist inv
# MAGIC left join pdlb_ALERTA_BP_Cabeceras cab
# MAGIC   on cab.rut = inv.Rut_Cliente
# MAGIC where inv.Suma > 0 and inv.Fecha = cast('2023-07-31' as date)
# MAGIC group by cab.segmento;

# COMMAND ----------

# MAGIC %md
# MAGIC ###### b) Cliente sin AUM

# COMMAND ----------

# MAGIC %md
# MAGIC Total de Cabeceras

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count(distinct cab.rut_cabecera),
# MAGIC   count(distinct cab.rut)
# MAGIC from pdlb_ALERTA_BP_Cabeceras cab

# COMMAND ----------

# MAGIC %md
# MAGIC Cliente

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   cab.segmento,
# MAGIC   count(distinct cab.rut)
# MAGIC from pdlb_ALERTA_BP_Cabeceras cab
# MAGIC left join analytics_inversiones.t_pdlb_saldo_inv_hist saldo
# MAGIC   on saldo.Rut_Cliente = cab.rut
# MAGIC   and saldo.Suma > 0
# MAGIC   and saldo.Fecha = cast('2023-07-31' as date)
# MAGIC where saldo.suma is null
# MAGIC group by cab.segmento

# COMMAND ----------

# MAGIC %md
# MAGIC Cabecera

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   cab.segmento,
# MAGIC   count(distinct cab.rut_cabecera)
# MAGIC from pdlb_ALERTA_BP_Cabeceras cab
# MAGIC left join analytics_inversiones.t_pdlb_saldo_inv_hist_cabecera saldo
# MAGIC   on saldo.Rut_Cabecera = cab.rut_cabecera
# MAGIC   and saldo.Suma > 0
# MAGIC   and saldo.Fecha = cast('2023-07-31' as date)
# MAGIC where saldo.suma is null
# MAGIC group by cab.segmento

# COMMAND ----------

# MAGIC %md
# MAGIC ###### c) Persistencia AuM

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2. Analisis

# COMMAND ----------

# MAGIC %md
# MAGIC ¿Qué es un disminución relevante?
# MAGIC
# MAGIC ¿No explicado por el mercado?
# MAGIC
# MAGIC ¿Qué ventanas de tiempo se van a evaluar?
# MAGIC
# MAGIC ¿Cómo valoramos las caídas?
# MAGIC
# MAGIC El análisis hacerlo con promedios moviles (7d, 14 d, 30d, 60d, 180d, 360d)

# COMMAND ----------

# MAGIC %md
# MAGIC ##### 2.1 Que es una disminución relevante?

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv_cliente_aum as (
# MAGIC select 
# MAGIC     saldo_inv.rut_cabecera as Rut_Cabecera, 
# MAGIC     saldo_inv.segmento,
# MAGIC     saldo_inv.banquero,
# MAGIC     saldo_inv.rut_cliente,
# MAGIC     saldo_inv.Fecha        as Fecha,
# MAGIC     SUM(saldo_inv.Suma)    as AuM
# MAGIC   from analytics_inversiones.T_pdlb_Saldo_Inv_hist saldo_inv
# MAGIC   group by         saldo_inv.rut_cabecera , 
# MAGIC     saldo_inv.segmento,
# MAGIC     saldo_inv.banquero,
# MAGIC     saldo_inv.rut_cliente,
# MAGIC     saldo_inv.Fecha);

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv_cliente_aum as (
# MAGIC select 
# MAGIC     saldo_inv.rut_cabecera  as Rut_Cabecera, 
# MAGIC     saldo_inv.rut_cliente   as rut,
# MAGIC     saldo_inv.segmento,
# MAGIC     saldo_inv.banquero,
# MAGIC     saldo_inv.Fecha        as Fecha,
# MAGIC     SUM(saldo_inv.Suma)    as AuM
# MAGIC   from analytics_inversiones.T_pdlb_Saldo_Inv_hist saldo_inv
# MAGIC   group by         saldo_inv.rut_cabecera , 
# MAGIC     saldo_inv.segmento,
# MAGIC     saldo_inv.banquero,
# MAGIC     saldo_inv.rut_cliente,    saldo_inv.Fecha);

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv_cliente_aum_change as (
# MAGIC   select 
# MAGIC         saldo_inv.Rut_Cabecera as Rut_Cabecera, 
# MAGIC         saldo_inv.segmento,
# MAGIC         saldo_inv.banquero,
# MAGIC         saldo_inv.rut,
# MAGIC         saldo_inv.Fecha        as Fecha,
# MAGIC         (saldo_inv.AuM / LAG(saldo_inv.AuM, 1, 0) over (partition by saldo_inv.rut order by saldo_inv.Fecha) - 1)*100 as Percentage_change_1d,
# MAGIC         (saldo_inv.AuM / LAG(saldo_inv.AuM, 7, 0) over (partition by saldo_inv.rut order by saldo_inv.Fecha) - 1)*100 as Percentage_change_7d,
# MAGIC         (saldo_inv.AuM / LAG(saldo_inv.AuM, 14, 0) over (partition by saldo_inv.rut order by saldo_inv.Fecha) - 1)*100  as Percentage_change_14d,
# MAGIC         (saldo_inv.AuM / LAG(saldo_inv.AuM, 30, 0) over (partition by saldo_inv.rut order by saldo_inv.Fecha) - 1)*100  as Percentage_change_30d,
# MAGIC         (saldo_inv.AuM / LAG(saldo_inv.AuM, 60, 0) over (partition by saldo_inv.rut order by saldo_inv.Fecha) - 1)*100  as Percentage_change_60d,
# MAGIC         (saldo_inv.AuM / LAG(saldo_inv.AuM, 90, 0) over (partition by saldo_inv.rut order by saldo_inv.Fecha) - 1)*100  as Percentage_change_90d,
# MAGIC         (saldo_inv.AuM / LAG(saldo_inv.AuM, 180, 0) over (partition by saldo_inv.rut order by saldo_inv.Fecha) - 1)*100 as Percentage_change_180d,
# MAGIC         (saldo_inv.AuM / LAG(saldo_inv.AuM, 360, 0) over (partition by saldo_inv.rut order by saldo_inv.Fecha) - 1)*100  as Percentage_change_360d
# MAGIC       from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv_cliente_aum saldo_inv
# MAGIC     );

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv as(
# MAGIC Select
# MAGIC   Rut_cabecera,
# MAGIC   segmento,
# MAGIC   banquero, 
# MAGIC   perfil,
# MAGIC   fecha,
# MAGIC   AUM_t0,
# MAGIC   fecha_inicio,
# MAGIC   case when Percentage_change_1d > 100 then 100 when Percentage_change_1d < -100 then -100 else Percentage_change_1d end Percentage_change_1d,
# MAGIC   case when Percentage_change_7d > 100 then 100 when Percentage_change_1d < -100 then -100 else Percentage_change_7d end Percentage_change_7d,
# MAGIC   case when Percentage_change_14d > 100 then 100 when Percentage_change_1d < -100 then -100 else Percentage_change_14d end Percentage_change_14d,
# MAGIC   case when Percentage_change_30d > 100 then 100 when Percentage_change_1d < -100 then -100 else Percentage_change_30d end Percentage_change_30d,
# MAGIC   case when Percentage_change_60d > 100 then 100 when Percentage_change_1d < -100 then -100 else Percentage_change_60d end Percentage_change_60d,
# MAGIC   case when Percentage_change_90d > 100 then 100 when Percentage_change_1d < -100 then -100 else Percentage_change_90d end Percentage_change_90d,
# MAGIC   case when Percentage_change_180d > 100 then 100 when Percentage_change_1d < -100 then -100 else Percentage_change_180d end Percentage_change_180d,
# MAGIC   case when Percentage_change_360d > 100 then 100 when Percentage_change_1d < -100 then -100 else Percentage_change_360d end Percentage_change_360d
# MAGIC from(
# MAGIC       select 
# MAGIC         saldo_inv.rut_cabecera as Rut_Cabecera, 
# MAGIC         saldo_inv.segmento,
# MAGIC         saldo_inv.banquero,
# MAGIC         saldo_inv.perfil,
# MAGIC         saldo_inv.Fecha        as Fecha,
# MAGIC         saldo_inv.Suma         as AuM_t0,
# MAGIC         (select min(fecha) from analytics_inversiones.T_pdlb_Saldo_Inv_hist_cabecera saldo_inv where rut_cabecera = saldo_inv.rut_cabecera) Fecha_Inicio,
# MAGIC         (saldo_inv.Suma / LAG(saldo_inv.Suma, 1, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100 as Percentage_change_1d,
# MAGIC         (saldo_inv.Suma / LAG(saldo_inv.Suma, 7, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100 as Percentage_change_7d,
# MAGIC         (saldo_inv.Suma / LAG(saldo_inv.Suma, 14, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_14d,
# MAGIC         (saldo_inv.Suma / LAG(saldo_inv.Suma, 30, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_30d,
# MAGIC         (saldo_inv.Suma / LAG(saldo_inv.Suma, 60, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_60d,
# MAGIC         (saldo_inv.Suma / LAG(saldo_inv.Suma, 90, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_90d,
# MAGIC         (saldo_inv.Suma / LAG(saldo_inv.Suma, 180, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100 as Percentage_change_180d,
# MAGIC         (saldo_inv.Suma / LAG(saldo_inv.Suma, 360, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_360d
# MAGIC       from analytics_inversiones.T_pdlb_Saldo_Inv_hist_cabecera saldo_inv)A
# MAGIC where day(dateadd(day, 1, A.fecha)) = 1
# MAGIC order by Fecha desc);

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   * 
# MAGIC from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv_cliente_aum_change saldo_inv
# MAGIC where fecha = cast('2023-07-31' as date)
# MAGIC

# COMMAND ----------

df = spark.sql("""
                select 
                  * 
                from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv_cliente_aum_change saldo_inv
                where fecha = cast('2023-07-31' as date)""").toPandas()
df.stack(level = ["Percentage_change_30d", "Percentage_change_60d","Percentage_change_90d","Percentage_change_180d","Percentage_change_360d"])

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Distribucion Cliente

# COMMAND ----------

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

values = list()
df1 = spark.sql("""
                select 
                  * 
                from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv_cliente_aum_change 
                where fecha between cast('2022-07-31' as date) and cast('2023-07-31' as date) 
                """).toPandas()
               
for i in ["Percentage_change_30d","Percentage_change_60d", "Percentage_change_90d", "Percentage_change_180d", "Percentage_change_360d"]: 
  promedio = df1[i].astype('float').mean()
  median = df1[i].astype('float').median()
  std = df1[i].astype('float').std()

  means = [df1[i].astype(float).fillna(median)]
  means_sorted = sorted(means)
  lower = np.percentile(means_sorted, 2.5)
  upper = np.percentile(means_sorted, 97.5)

  print(f"95% Confidence Interval for the Mean in interval {i}: ({lower:.2f}, {upper:.2f})")
  print(f"95% Confidence Interval for the values in interval {i}: ({median-std*1.5}, {median+std*1.5})")

  values.append([i, promedio, median, std, promedio - 1*std, promedio - 2*std, lower, upper])


  # Plotting the actual distribution of the data
  plt.figure(figsize=(20,15))
  plt.xticks(fontsize = 10)

  g1 = sns.histplot(data=df1[i], kde=True, alpha=0.5, color = 'red', bins=50)
  g1.set(yticklabels=[])
  g1.set(ylabel=None)
  g1.tick_params(axis='both', which='major', labelsize=20)
  plt.show()
print(values)

# COMMAND ----------

# To have replacement in terms of the data and plotting aggregated values

df1['Percentage_change_30d'] = df1['Percentage_change_30d'].astype('float')
df1['Percentage_change_60d'] = df1['Percentage_change_60d'].astype('float')
df1['Percentage_change_90d'] = df1['Percentage_change_90d'].astype('float')
df1['Percentage_change_180d'] = df1['Percentage_change_180d'].astype('float')
df1['Percentage_change_360d'] = df1['Percentage_change_360d'].astype('float')

N = 10000
sample_size = 400
aggregated_sample = []
               
for i in ["Percentage_change_30d","Percentage_change_60d", "Percentage_change_90d", "Percentage_change_180d", "Percentage_change_360d"]: 
  for _ in range(N):
    sample = df1.sample(n=sample_size, replace= True)
    aggregated_sample.extend(sample[i].tolist())

  means = [df1.sample(n=sample_size, replace=True)[i].median() for _ in range(N)]
  std_desv = [df1.sample(n=sample_size, replace=True)[i].std() for _ in range(N)]
  means_sorted = sorted(means)
  std_desv_sorted = sorted(std_desv)
  # Get the t-critical value for a confidence level of 95% and a sample size of 400
  t_critical = 2.015

  # Calculate the confidence interval using the t-student distribution
  lower = np.mean(means_sorted) - t_critical * np.std(means_sorted) / np.sqrt(sample_size)
  upper = np.mean(means_sorted) + t_critical * np.std(means_sorted) / np.sqrt(sample_size)
  print(f"95% Confidence Interval for the Mean in interval {i}: ({lower:.2f}, {upper:.2f})")
  lower_std = np.mean(means_sorted) - t_critical * np.std(means_sorted) / np.sqrt(sample_size)
  upper_std = np.mean(std_desv_sorted) + t_critical * np.std(std_desv_sorted) / np.sqrt(sample_size)
  print(f"95% Confidence Interval for the STD in interval {i}: ({lower_std:.2f}, {upper_std:.2f})")
"""
# Description of the aggregated data
description = pd.Series(aggregated_sample).describe()
print(description)

# Plotting data with replacement
plt.figure(figsize=(20,15))
plt.xticks(fontsize = 10)
g2 = sns.histplot(data=aggregated_sample, kde=True, alpha=0.5, color = 'red')
g2.set(yticklabels=[])
g2.set(ylabel=None)
g2.set(xlabel=None)
g2.tick_params(axis='both', which='major', labelsize=20)
plt.show()"""

# COMMAND ----------

import math
from decimal import Decimal

for i in [-75, -50, -25, 0, 25, 50, 75]:
  print(i)
  count_values = sum(Decimal(i+25) >= value >= Decimal(i) for value in aggregated_sample if value is not None and not pd.isna(value))
  print(count_values / len(aggregated_sample))

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Distribucion Cabecera

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table analytics_inversiones.T_pdlb_Saldo_Inv_historia_cabecera as(
# MAGIC   select 
# MAGIC         saldo_inv.rut_cabecera as Rut_Cabecera, 
# MAGIC         saldo_inv.segmento,
# MAGIC         saldo_inv.banquero,
# MAGIC         saldo_inv.perfil,
# MAGIC         saldo_inv.Fecha           as Fecha,
# MAGIC         saldo_inv.AuM_t0          as AuM_t0,
# MAGIC         (select min(fecha) from analytics_inversiones.T_pdlb_Saldo_Inv_hist_cabecera saldo_inv where rut_cabecera = saldo_inv.rut_cabecera) Fecha_Inicio,
# MAGIC         (saldo_inv.AuM_t0 / LAG(saldo_inv.AuM_t0, 1, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100 as Percentage_change_1d,
# MAGIC         (saldo_inv.AuM_t0 / LAG(saldo_inv.AuM_t0, 7, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100 as Percentage_change_7d,
# MAGIC         (saldo_inv.AuM_t0 / LAG(saldo_inv.AuM_t0, 14, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_14d,
# MAGIC         (saldo_inv.AuM_t0 / LAG(saldo_inv.AuM_t0, 30, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_30d,
# MAGIC         (saldo_inv.AuM_t0 / LAG(saldo_inv.AuM_t0, 60, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_60d,
# MAGIC         (saldo_inv.AuM_t0 / LAG(saldo_inv.AuM_t0, 90, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_90d,
# MAGIC         (saldo_inv.AuM_t0 / LAG(saldo_inv.AuM_t0, 180, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100 as Percentage_change_180d,
# MAGIC         (saldo_inv.AuM_t0 / LAG(saldo_inv.AuM_t0, 360, 0) over (partition by saldo_inv.rut_cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_360d
# MAGIC       from analytics_inversiones.T_pdlb_Saldo_Inv_hist_cabecera saldo_inv
# MAGIC   order by Fecha desc
# MAGIC   );

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   *
# MAGIC from analytics_inversiones.T_pdlb_Saldo_Inv_historia_cabecera saldo_inv
# MAGIC where saldo_inv.Percentage_change_30d<100

# COMMAND ----------

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

values = list()
df1 = spark.sql("""
                select 
                  * 
                from analytics_inversiones.T_pdlb_Saldo_Inv_historia_cabecera 
                where fecha between cast('2023-01-31' as date) and cast('2023-07-31' as date) 
                """).toPandas()
               
for i in ["Percentage_change_30d"]: 
  promedio = df1[i].astype('float').mean()
  median = df1[i].astype('float').median()
  std = df1[i].astype('float').std()

  means = [df1[i].astype(float).fillna(median)]
  means_sorted = sorted(means)
  lower = np.percentile(means_sorted, 2.5)
  upper = np.percentile(means_sorted, 97.5)

  print(f"95% Confidence Interval for the Mean in interval {i}: ({lower:.2f}, {upper:.2f})")
  print(f"95% Confidence Interval for the values in interval {i}: ({median-std*1.5}, {median+std*1.5})")

  values.append([i, promedio, median, std, promedio - 1*std, promedio - 2*std, lower, upper])


  # Plotting the actual distribution of the data
  plt.figure(figsize=(20,15))
  plt.xticks(fontsize = 10)

  g1 = sns.histplot(data=df1[i], kde=True, alpha=0.5, color = 'red')
  g1.set(yticklabels=[])
  g1.set(ylabel=None)
  g1.tick_params(axis='both', which='major', labelsize=20)
  plt.show()
print(values)

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   * 
# MAGIC from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv saldo_inv
# MAGIC where saldo_inv.fecha = cast('2023-07-31' as date) 
# MAGIC       and abs(saldo_inv.Percentage_change_180d) < 100

# COMMAND ----------

# MAGIC %md
# MAGIC De las tablas se tiene que podemos definir los cortes como los siguientes:

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv where fecha = cast('2023-07-31' as date) 
# MAGIC                 and Percentage_change_30d < -75

# COMMAND ----------

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

values = list()

df = spark.sql(""" 
               select * from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv where fecha =cast('2023-07-31' as date)
               """).toPandas()
               
for i in ["Percentage_change_30d","Percentage_change_60d", "Percentage_change_90d", "Percentage_change_180d", "Percentage_change_360d"]: 
  promedio = df1[i].astype('float').mean()
  median = df1[i].astype('float').median()
  std = df1[i].astype('float').std()

  means_sorted = sorted(means)
  lower = np.percentile(means_sorted, 2.5)
  upper = np.percentile(means_sorted, 97.5)

  print(f"95% Confidence Interval for the Mean in interval {i}: ({lower:.2f}, {upper:.2f})")
  print(f"95% Confidence Interval for the values in interval {i}: ({median-std*1.5}, {median+std*1.5})")
  values.append([i, promedio, median, std, promedio - 1*std, promedio - 2*std, lower, upper])
"""

  # Plotting the actual distribution of the data
  plt.figure(figsize=(20,15))
  plt.xticks(fontsize = 10)

  g1 = sns.histplot(data=df1[i], kde=True, alpha=0.5, color = 'red', bins=50)
  g1.set(yticklabels=[])
  g1.set(ylabel=None)
  g1.tick_params(axis='both', which='major', labelsize=20)
  plt.show()"""
print(values)

# COMMAND ----------

# To have replacement in terms of the data and plotting aggregated values

df1['Percentage_change_30d'] = df1['Percentage_change_30d'].astype('float')
df1['Percentage_change_60d'] = df1['Percentage_change_60d'].astype('float')
df1['Percentage_change_90d'] = df1['Percentage_change_90d'].astype('float')
df1['Percentage_change_180d'] = df1['Percentage_change_180d'].astype('float')
df1['Percentage_change_360d'] = df1['Percentage_change_360d'].astype('float')

N = 10000
sample_size = 400
aggregated_sample = []
               
for i in ["Percentage_change_30d","Percentage_change_60d", "Percentage_change_90d", "Percentage_change_180d", "Percentage_change_360d"]: 
  for _ in range(N):
    sample = df1.sample(n=sample_size, replace= True)
    aggregated_sample.extend(sample[i].tolist())

  means = [df1.sample(n=sample_size, replace=True)[i].median() for _ in range(N)]
  averages = [df1.sample(n=sample_size, replace=True)[i].mean() for _ in range(N)]
  std_desv = [df1.sample(n=sample_size, replace=True)[i].std() for _ in range(N)]
  means_sorted = sorted(means)
  std_desv_sorted = sorted(std_desv)
  average_sorted = sorted(averages)
  # Get the t-critical value for a confidence level of 95% and a sample size of 400
  t_critical = 2.015

  # Calculate the confidence interval using the t-student distribution
  lower = np.mean(means_sorted) - t_critical * np.std(means_sorted) / np.sqrt(sample_size)
  upper = np.mean(means_sorted) + t_critical * np.std(means_sorted) / np.sqrt(sample_size)
  print(f"95% Confidence Interval for the median in interval {i}: ({lower:.2f}, {upper:.2f})")
  lower_std = np.mean(std_desv_sorted) - t_critical * np.std(std_desv_sorted) / np.sqrt(sample_size)
  upper_std = np.mean(std_desv_sorted) + t_critical * np.std(std_desv_sorted) / np.sqrt(sample_size)
  print(f"95% Confidence Interval for the STD in interval {i}: ({lower_std:.2f}, {upper_std:.2f})")
  lower_std = np.mean(average_sorted) - t_critical * np.std(average_sorted) / np.sqrt(sample_size)
  upper_std = np.mean(average_sorted) + t_critical * np.std(average_sorted) / np.sqrt(sample_size)
  print(f"95% Confidence Interval for the average in interval {i}: ({lower_std:.2f}, {upper_std:.2f})")
"""
# Description of the aggregated data
description = pd.Series(aggregated_sample).describe()
print(description)

# Plotting data with replacement
plt.figure(figsize=(20,15))
plt.xticks(fontsize = 10)
g2 = sns.histplot(data=aggregated_sample, kde=True, alpha=0.5, color = 'red')
g2.set(yticklabels=[])
g2.set(ylabel=None)
g2.set(xlabel=None)
g2.tick_params(axis='both', which='major', labelsize=20)
plt.show()"""

# COMMAND ----------

import math
from decimal import Decimal

count_values = sum(Decimal(25) >= value >= Decimal(-25) for value in aggregated_sample if value is not None and not pd.isna(value))
print(count_values / len(aggregated_sample))

# COMMAND ----------

# MAGIC %sql
# MAGIC select Rut_cabecera from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv where fecha = cast('2023-07-31' as date)
# MAGIC and percentage_change_30d = (select min(percentage_change_30d) from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv where fecha = cast('2023-07-31' as date))

# COMMAND ----------

sparkDF = spark.createDataFrame(df1) 
sparkDF.createOrReplaceTempView("hist_plot")

# COMMAND ----------

# MAGIC %sql select * from hist_plot

# COMMAND ----------

# MAGIC %sql
# MAGIC select count(*),
# MAGIC   SUm(case when abs(Percentage_change_30d) < 25 then 1 else 0 end) / count(*) ,
# MAGIC   SUm(case when abs(Percentage_change_30d) < 50 then 1 else 0 end)/ count(*),
# MAGIC   SUm(case when abs(Percentage_change_30d) < 75 then 1 else 0 end)/ count(*),
# MAGIC   SUm(case when Percentage_change_30d > 75 then 1 else 0 end),
# MAGIC   SUm(case when Percentage_change_30d < -75 then 1 else 0 end)
# MAGIC from hist_plot

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Estabilidad de la metrica X+STD

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Estabilidad del Corte 87% de los casos (1.5 STD)

# COMMAND ----------

# quiero ver la distribucion para cada fecha dentro de la data, y devolver el valor correspondiente a X - 1*std
import seaborn as sns
import pandas as pd

headers = (["Cambio", "Fecha", "Promedio","Median", "STD", "Promedio - 1*STD", "Promedio - 1.5 * STD"])
values = list()

df = spark.sql(""" 
               select * from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv where fecha > dateadd(year, -1, cast('2023-07-31' as date))
               """).toPandas()
print(df.head())

for j in ["Percentage_change_30d"]:
  for i in df['fecha'].unique():
    data_f = df[df['fecha'] == i]
    promedio = data_f[j].astype('float').mean()
    median = data_f[j].astype('float').median()
    std = data_f[j].astype('float').std()
    values.append([j, i, promedio, median, std, median-std, median - 1.5 * std])
df_values = pd.DataFrame(values, columns=headers)
sdf = spark.createDataFrame(df_values)
sdf.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Estabilidad del Corte 95% de los casos (2 STD)

# COMMAND ----------

# quiero ver la distribucion para cada fecha dentro de la data, y devolver el valor correspondiente a X - 1*std
import seaborn as sns
import pandas as pd

headers = (["Cambio", "Fecha", "Promedio","Median", "STD", "Promedio - 1*STD", "Promedio - 1.5 * STD"])
values = list()

df = spark.sql(""" 
               select * from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv  where fecha > dateadd(month, -12, cast('2023-07-31' as date))
               """).toPandas()
print(df.head())

for j in ["Percentage_change_30d"]:
  for i in df['fecha'].unique():
    data_f = df[df['fecha'] == i]
    #upper_bound = data_f[j].astype('float').mean() + 2 * data_f[j].astype('float').std() ## filtrando la data para un 95%
    #lower_bound = data_f[j].astype('float').mean() - 2 * data_f[j].astype('float').std() ## filtrando la data para un %
    #df_trimmed = data_f.loc[(data_f[j] > lower_bound) & (data_f[j] < upper_bound)]
    df_trimmed = data_f
    promedio = df_trimmed[j].astype('float').mean()
    median = df_trimmed[j].astype('float').median()
    std = df_trimmed[j].astype('float').std()
    values.append([j, i, promedio, median, std, promedio-std, promedio - 2 * std])
df_values = pd.DataFrame(values, columns=headers)
sdf = spark.createDataFrame(df_values)
sdf.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Por Segmento

# COMMAND ----------

# quiero ver la distribucion para cada fecha dentro de la data, y devolver el valor correspondiente a X - 1*std
import seaborn as sns

headers = (["Segmento", "Cambio", "Fecha", "Promedio","Median", "STD", "Promedio - 1*STD", "Promedio - 1.5 * STD"])
values = list()

df = spark.sql(""" 
               select * from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv
               """).toPandas()

for j in ["Percentage_change_1d","Percentage_change_30d", "Percentage_change_60d", "Percentage_change_90d", "Percentage_change_180d", "Percentage_change_360d"]:
  for i in df['fecha'].unique():
    data_f = df[df['fecha'] == i]
    upper_bound = data_f[j].astype('float').mean() + 2 * data_f[j].astype('float').std() ## filtrando la data para un 95%
    lower_bound = data_f[j].astype('float').mean() - 2 * data_f[j].astype('float').std() ## filtrando la data para un 95%
    df_trimmed = data_f.loc[(data_f[j] > lower_bound) & (data_f[j] < upper_bound)]
    #df_trimmed = data_f
    for k in df_trimmed['segmento'].unique():
      promedio = df_trimmed[j].astype('float').mean()
      median = df_trimmed[j].astype('float').median()
      std = df_trimmed[j].astype('float').std()
      values.append([k, j, i, promedio, median, std, promedio-std, promedio - 2 * std])
df_values = pd.DataFrame(values, columns=headers)
sdf = spark.createDataFrame(df_values)
sdf.display()

# COMMAND ----------

df_melted_segmento['Date'].value_counts()

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Por perfil

# COMMAND ----------

df_perfil = spark.sql("""
               SELECT
               perfil,
              case 
                when Percentage_change_1d > 100 then NULL
                when Percentage_change_1d < -100 then NULL
                else Percentage_change_1d End as `% 1D`,
              case 
                when Percentage_change_7d > 100 then NULL
                when Percentage_change_7d < -100 then NULL
                else Percentage_change_7d End as `% 7D`,
              case 
                when Percentage_change_14d > 100 then NULL
                when Percentage_change_14d < -100 then NULL
                else Percentage_change_14d End as `% 14D`,
              case 
                when Percentage_change_30d > 100 then NULL
                when Percentage_change_30d < -100 then NULL
                else Percentage_change_30d End as `% 30D`,
              case 
                when Percentage_change_60d > 100 then NULL
                when Percentage_change_60d < -100 then NULL
                else Percentage_change_60d End as `% 60D`,
                case 
                when Percentage_change_180d > 100 then NULL
                when Percentage_change_180d < -100 then NULL
                else Percentage_change_180d End as `% 180D`,
                case 
                when Percentage_change_180d > 100 then NULL
                when Percentage_change_180d < -100 then NULL
                else Percentage_change_180d End as `% 360D`
            from analytics_inversiones.t_pdlb_alerta_bp_delta_saldo_inv saldo_inv""").toPandas()

# COMMAND ----------

df_melted_perfil = df_perfil.melt(id_vars=['perfil'],
                             value_vars = ['% 1D','% 7D','% 14D','% 30D','% 60D','% 180D','% 360D'],
                             var_name = 'Date',
                             value_name = '% Change')

def custom_kdeplot(x, hue, **kwargs):
  sns.kdeplot(x, hue=hue, **kwargs)
  ax.legend(loc = 'upper rigth')

df_melted_perfil = df_melted_perfil.dropna(subset=['perfil', '% Change'])
g = sns.FacetGrid(df_melted_perfil, col = 'Date', col_wrap = 3, sharex=True, sharey=True, height = 4)
g.map_dataframe(custom_kdeplot, '% Change', hue = 'perfil', fill=True)
g.set(ylim = (0, 0.06), xlim=(-25, 25))
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3. Winrate

# COMMAND ----------

import scipy.stats as stats

# Calculate the percentage of values less than -30%
percentage = stats.norm.cdf(-30, loc=1, scale=28.3)

print(f"The percentage of values less than the number is {percentage:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ##### 3.1 Winrate

# COMMAND ----------

# MAGIC %sql 
# MAGIC select * from analytics_inversiones.T_pdlb_Saldo_Inv_hist_cabecera limit 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_alerta_bp_saldos_inv_winrate_delta as
# MAGIC select 
# MAGIC   saldo_inv.Rut_Cabecera as Rut_Cabecera, 
# MAGIC   saldo_inv.segmento,
# MAGIC   saldo_inv.banquero,
# MAGIC   saldo_inv.Fecha       as Fecha,
# MAGIC   saldo_inv.Suma        as AuM,
# MAGIC   LAG(saldo_inv.Suma, 30, 0) over (partition by saldo_inv.Rut_Cabecera order by saldo_inv.Fecha) as AuM_30,
# MAGIC   (saldo_inv.Suma / LAG(saldo_inv.Suma, 30, 0) over (partition by saldo_inv.Rut_Cabecera order by saldo_inv.Fecha) - 1)*100  as Percentage_change_30d
# MAGIC from  analytics_inversiones.T_pdlb_Saldo_Inv_hist_cabecera saldo_inv

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_alerta_bp_saldos_inv_winrate as
# MAGIC select 
# MAGIC   A.Rut_Cabecera,
# MAGIC   a.segmento,
# MAGIC   a.banquero,
# MAGIC   min(a.Fecha) as fecha_alerta
# MAGIC from analytics_inversiones.t_pdlb_alerta_bp_saldos_inv_winrate_delta A
# MAGIC       where A.Fecha > dateadd(year, -1 , cast('2023-07-31' as date))
# MAGIC       and A.Percentage_change_30d <= -30
# MAGIC group by 
# MAGIC   A.Rut_Cabecera,
# MAGIC   a.segmento,
# MAGIC   a.banquero;
# MAGIC
# MAGIC SELECT * FROM t_pdlb_alerta_bp_saldos_inv_winrate;

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct
# MAGIC   winrate.*,
# MAGIC   saldo_inv.Percentage_change_30d,
# MAGIC   saldo_inv.Aum,
# MAGIC   saldo_inv.AuM_30,
# MAGIC   saldo_inv.AuM_30 - saldo_inv.Aum Oportunidad
# MAGIC   from analytics_inversiones.t_pdlb_alerta_bp_saldos_inv_winrate winrate
# MAGIC   left join analytics_inversiones.t_pdlb_alerta_bp_saldos_inv_winrate_delta saldo_inv
# MAGIC     on winrate.Rut_Cabecera = saldo_inv.Rut_Cabecera
# MAGIC     and saldo_inv.Fecha = winrate.fecha_alerta

# COMMAND ----------

# MAGIC %md
# MAGIC ###### A) Reinvierte

# COMMAND ----------

fuga = """
      select 	
        td_rut_cabecera,
        tf_fecha,
        SUM(Td_Cargo_INV) as Td_Cargo_Inv
      from DL_BP_BPriv.T_ai_tablon_fuga_diaria_evento_flujo_event_analisis a
      group by td_rut_cabecera, tf_fecha
"""

df2 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", fuga) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df2.createOrReplaceTempView("t_pdlb_alerta_bp_fuga_inv")

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct
# MAGIC   winrate.Rut_Cabecera,
# MAGIC   winrate.segmento,
# MAGIC   winrate.banquero,
# MAGIC   winrate.fecha_alerta,
# MAGIC   saldo_inv.Percentage_change_30d,
# MAGIC   saldo_inv.Aum,
# MAGIC   saldo_inv.AuM_30,
# MAGIC   saldo_inv.AuM_30 - saldo_inv.Aum Oportunidad,
# MAGIC   -1 * SUM(re_invierte.Td_Cargo_Inv) as Reinversion
# MAGIC   from analytics_inversiones.t_pdlb_alerta_bp_saldos_inv_winrate winrate
# MAGIC   left join analytics_inversiones.t_pdlb_alerta_bp_saldos_inv_winrate_delta saldo_inv
# MAGIC     on winrate.Rut_Cabecera = saldo_inv.Rut_Cabecera
# MAGIC     and saldo_inv.Fecha = winrate.fecha_alerta
# MAGIC   left join t_pdlb_alerta_bp_fuga_inv re_invierte
# MAGIC     on re_invierte.td_rut_cabecera = saldo_inv.Rut_Cabecera
# MAGIC     and re_invierte.Tf_fecha between dateadd(day, 1, winrate.fecha_alerta) and dateadd(day, 16, winrate.fecha_alerta)
# MAGIC   group by 
# MAGIC     winrate.Rut_Cabecera,
# MAGIC     winrate.segmento,
# MAGIC     winrate.banquero,
# MAGIC     winrate.fecha_alerta,
# MAGIC     saldo_inv.Percentage_change_30d,
# MAGIC     saldo_inv.Aum,
# MAGIC     saldo_inv.AuM_30

# COMMAND ----------

# MAGIC %md
# MAGIC # A. Analisis Septiembre

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1. Definir RUT que entran

# COMMAND ----------

# MAGIC %md
# MAGIC ##### 1.1 Lectura de datos

# COMMAND ----------

q_rolling_cab = """
-- Varianza AUM c/r a Promedio -> ver los inestables
select
	aum.rut_cabecera,
	aum.tf_fecha,
  aum.AUM,
  aum.AUM_rolling_daily,
  aum.AUM_rolling_weekly,
  aum.AUM_rolling_monthly,
  aum.AUM_rolling_quarterly
from EDW_TEMPUSU.T_AI_SaldoInversion_BP_Cabecera_rolling aum
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_rolling_cab) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df_1.createOrReplaceTempView("pdlb_Alerta_BP_rolling")

# COMMAND ----------

q_cabeceras = """
select distinct 
	capra.rut_cabecera,
	capra.banquero,
	capra.consejero,
  cab.segmento
from DL_BP_BPriv.WM_CABECERAS_BPR_TEST capra
left join DL_BP_BPriv.AI_CABECERAS_BP cab 
    on cab.rut_cabecera = capra.rut_cabecera
	  and cab.periodo_ref = (select max(periodo_ref) from DL_BP_BPriv.AI_CABECERAS_BP cab)
"""

df_2 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df_2.createOrReplaceTempView("pdlb_Alerta_BP_cabeceras")

# COMMAND ----------

q_clientes = """
select 
  *
from EDW_TEMPUSU.T_AI_SaldoInversion_BP_cliente_rolling
"""

df_3 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_clientes) \
    .option("user", 'pdelabo') \
    .option("password", 'BB3XZpbd.') \
    .option("numPartitions", 4) \
    .load()

df_3.createOrReplaceTempView("pdlb_Alerta_BP_clientes_rolling")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_Alerta_BP_DeltaAUM as (
# MAGIC select
# MAGIC     aum.rut_cabecera,
# MAGIC     aum.tf_fecha,
# MAGIC     cab.banquero,
# MAGIC     cab.consejero,
# MAGIC     cab.segmento,
# MAGIC     aum.AUM,
# MAGIC     aum.AUM_rolling_daily,
# MAGIC     aum.AUM_rolling_weekly,
# MAGIC     case 
# MAGIC       when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
# MAGIC       (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
# MAGIC       else null 
# MAGIC     end as Variacion_Porcentual
# MAGIC   from pdlb_Alerta_BP_rolling aum
# MAGIC   left join  pdlb_Alerta_BP_cabeceras cab on cab.rut_cabecera = aum.rut_cabecera)

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_Alerta_BP_DeltaAUM_cliente as (
# MAGIC select
# MAGIC     aum.Te_rut,
# MAGIC     aum.te_rut_cabecera,
# MAGIC     aum.tf_fecha,
# MAGIC     cab.banquero,
# MAGIC     cab.consejero,
# MAGIC     cab.segmento,
# MAGIC     aum.AUM,
# MAGIC     aum.AUM_rolling_daily,
# MAGIC     aum.AUM_rolling_weekly
# MAGIC   from pdlb_Alerta_BP_clientes_rolling aum
# MAGIC   left join  pdlb_Alerta_BP_cabeceras cab on cab.rut_cabecera = aum.te_rut_cabecera)

# COMMAND ----------

# MAGIC %md
# MAGIC ##### 1.2 Analisis Poblacional

# COMMAND ----------

# MAGIC %md
# MAGIC ###### A) Cabecera

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df = spark.sql("""
      select
          aum.rut_cabecera,
          aum.tf_fecha,
          aum.banquero,
          aum.consejero,
          aum.segmento,
          aum.AUM,
          case 
            when LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM aum
      """)

# Lista de cortes
cortes = ["1d", "7d","30d", "60d", "90d", "180d", "360d"]

#df = df.filter(~col("segmento").isin(['SFO', 'MFO']))
df = df.filter(col("Tf_fecha") >= '2022-08-01')

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
    statistics_df = (
        df
        .agg(
            avg(f"Percentage_{corte}").alias("mean"),
            expr(f"percentile_approx(Percentage_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75,0.8, 0.9))").alias("percentiles"),
            expr(f"percentile_approx(Percentage_{corte}, 0.25) - 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("lower_fence"),
            expr(f"percentile_approx(Percentage_{corte}, 0.75) + 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("upper_fence")
        )
        .withColumn("corte", lit(corte))
        .select(
            "corte",
            "mean",

            expr("percentiles[0]").alias("percentile_10"),
            expr("percentiles[1]").alias("percentile_20"),
            expr("percentiles[2]").alias("percentile_25"),
            expr("percentiles[3]").alias("median"),
            expr("percentiles[4]").alias("percentile_75"),
            expr("percentiles[5]").alias("percentile_80"),
            expr("percentiles[6]").alias("percentile_80"),
            "lower_fence",
            "upper_fence"
        )
    )
    statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

cortes = ["30d", "60d", "90d", "180d"]

for corte in cortes:
    column_name = f"Percentage_{corte}"
    total_count = df.filter(df[column_name].isNotNull()).count()
    above_20_count = df.filter(df[column_name] > 20).count()
    percentage = (above_20_count / total_count) * 100
    print(f"Para el corte {corte}:")
    print(f"Cantidad de ocurrencias sobre 20% en cambio de AUM: {above_20_count}")
    print(f"Total de ocurrencias: {total_count}")
    print(f"Porcentaje de ocurrencias sobre 20% en cambio de AUM: {percentage}%")
    print("----------------------")

for corte in cortes:
    column_name = f"Percentage_{corte}"
    total_count = df.filter(df[column_name].isNotNull()).count()
    above_20_count = df.filter(df[column_name] < -20).count()
    percentage = (above_20_count / total_count) * 100
    print(f"Para el corte {corte}:")
    print(f"Cantidad de ocurrencias bajo -20% en cambio de AUM: {above_20_count}")
    print(f"Total de ocurrencias: {total_count}")
    print(f"Porcentaje de ocurrencias bajo -20% en cambio de AUM: {percentage}%")
    print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC ###### B) Segmento

# COMMAND ----------

# Lista de cortes
cortes = ["1d", "7d","30d", "60d", "90d", "180d", "360d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte y segmento
for segmento in df.select("segmento").distinct().rdd.flatMap(lambda x: x).collect():
    segmento_df = df.filter(df.segmento == segmento)  # Filtra el DataFrame por el segmento actual
    
    for corte in cortes:
        statistics_df = (
            segmento_df
            .agg(
                avg(f"Percentage_{corte}").alias("mean"),
                expr(f"percentile_approx(Percentage_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75, 0.9))").alias("percentiles"),
                expr(f"percentile_approx(Percentage_{corte}, 0.25) - 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("lower_fence"),
                expr(f"percentile_approx(Percentage_{corte}, 0.75) + 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("upper_fence")
            )
            .withColumn("corte", lit(corte))
            .withColumn("segmento", lit(segmento))
            .select(
                "segmento",
                "corte",
                "mean",
                expr("percentiles[0]").alias("percentile_10"),
                expr("percentiles[1]").alias("percentile_20"),
                expr("percentiles[2]").alias("percentile_25"),
                expr("percentiles[3]").alias("median"),
                expr("percentiles[4]").alias("percentile_75"),
                expr("percentiles[5]").alias("percentile_90"),
                "lower_fence",
                "upper_fence"
            )
        )
        statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

filtered_result_df_seg = result_df.filter(result_df.corte.isin(["30d","60d", "90d", "180d"]))
filtered_result_df_seg.display()

# COMMAND ----------

for segmento in df.select("segmento").distinct().rdd.flatMap(lambda x: x).collect():
  segmento_df = df.filter(df.segmento == segmento)  # Filtra el DataFrame por el segmento actual
  print(f'Segmento {segmento}')

  cortes = ["30d"]

  for corte in cortes:
      column_name = f"Percentage_{corte}"
      total_count = segmento_df.filter(segmento_df[column_name].isNotNull()).count()
      above_20_count = segmento_df.filter(segmento_df[column_name] < -20).count()
      if total_count != 0:
        percentage = (above_20_count / total_count) * 100
      else:
        percentage = 0
      print(f"Para el corte {corte}:")
      print(f"Cantidad de ocurrencias bajo 20% en cambio de AUM: {above_20_count}")
      print(f"Total de ocurrencias: {total_count}")
      print(f"Porcentaje de ocurrencias bajo 20% en cambio de AUM: {percentage}%")
      print("----------------------")

  for corte in cortes:
      column_name = f"Percentage_{corte}"
      total_count = segmento_df.filter(segmento_df[column_name].isNotNull()).count()
      above_20_count = segmento_df.filter(segmento_df[column_name] > 20).count()
      if total_count != 0:
        percentage = (above_20_count / total_count) * 100
      else:
        percentage = 0
      print(f"Para el corte {corte}:")
      print(f"Cantidad de ocurrencias sobre 20% en cambio de AUM: {above_20_count}")
      print(f"Total de ocurrencias: {total_count}")
      print(f"Porcentaje de ocurrencias sobre 20% en cambio de AUM: {percentage}%")
      print("----------------------")

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns

df = spark.sql("""
      select
          aum.rut_cabecera,
          aum.tf_fecha,
          aum.banquero,
          aum.consejero,
          aum.segmento,
          aum.AUM,
          case 
            when LAG(aum.AUM_rolling_weekly, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(aum.AUM_rolling_weekly, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from (select * from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM where tf_fecha >= cast('2021-08-01' as date)) aum
      where tf_fecha >= cast('2022-08-01' as date)""").toPandas()

#df1 = df[(df["Percentage_30d"] < 100) & (df["Percentage_30d"] > -100)]
df1 = df[(df["Percentage_30d"] < 100) & (df["Percentage_30d"] > -100)]


std = df1["Percentage_30d"].std()
median = df1["Percentage_30d"].median()
mean = df1["Percentage_30d"].mean()
list_gen = [mean, median, std, mean - std]

# filtrar los outliers con 2STD
list_filter = [df1["Percentage_30d"].mean(), df1["Percentage_30d"].median(), df1["Percentage_30d"].std()
               ]

# Plotting the actual distribution of the data
plt.figure(figsize=(20,15))
plt.xticks(fontsize = 10)
plt.xticks(ticks=[-100, -80, -60, -40, -20, 0, 20, 40, 60, 80 , 100], fontsize = 10)

g1 = sns.histplot(data=df1["Percentage_30d"], kde=True, alpha=0.5, color = 'red', bins=50)
g1.set(yticklabels=[])
g1.set(ylabel=None)
g1.set(xlabel=None)
g1.tick_params(axis='both', labelsize=20)
plt.show()
print(list_filter)
print(list_gen) 


# COMMAND ----------

# MAGIC %md
# MAGIC Mirando por segmento se observa alguna diferencia?

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns

df = spark.sql("""
      select
          aum.rut_cabecera,
          aum.tf_fecha,
          aum.banquero,
          aum.consejero,
          aum.segmento,
          aum.AUM,
          case 
            when LAG(aum.AUM_rolling_weekly, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(aum.AUM_rolling_weekly, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from (select * from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM where tf_fecha >= cast('2021-08-01' as date)) aum
      where tf_fecha >= cast('2022-08-01' as date)""").toPandas()

delta_aum = df[(df["Percentage_30d"] < 100) & (df["Percentage_30d"] > -100)]

std = delta_aum["Percentage_30d"].std()
median = delta_aum["Percentage_30d"].median()
mean = delta_aum["Percentage_30d"].mean()
list_gen = [mean, median, std, mean - std]

# Plotting the actual distribution of the data
plt.figure(figsize=(20,15))
plt.xticks(fontsize = 10)
plt.xticks(ticks=[-100, -80, -60, -40, -20, 0, 20, 40, 60, 80 , 100], fontsize = 10)

# Get unique "segmento" categories, remove None values and sort them alphabetically
segmento_values = delta_aum["segmento"].unique()
segmento_order = sorted(value for value in segmento_values if value is not None)

g1 = sns.kdeplot(
   data=delta_aum, x="Percentage_30d", hue="segmento", hue_order=segmento_order,
   fill=True, common_norm=False, 
   alpha=.25, linewidth=0
)
sns.move_legend(g1, "center right", fontsize = 20, title = None)
g1.set(yticklabels=[])
g1.set(ylabel=None)
g1.set(xlabel=None)

g1.tick_params(axis='both', labelsize=20)
plt.show()
print(list_filter)
print(list_gen)

# COMMAND ----------

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
fontManager.addfont(path)
prop = FontProperties(fname=path)
sns.set(font=prop.get_name())
sns.set_style(rc = {'axes.facecolor': '#f5f5f5'})

df = spark.sql("""
      select
          aum.rut_cabecera,
          aum.tf_fecha,
          aum.banquero,
          aum.consejero,
          aum.segmento,
          aum.AUM,
          case 
            when LAG(aum.AUM_rolling_weekly, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(aum.AUM_rolling_weekly, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from (select * from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM where tf_fecha >= cast('2021-08-01' as date)) aum
      where tf_fecha >= cast('2022-08-01' as date)""").toPandas()

delta_aum = df[(df["Percentage_30d"] < 100) & (df["Percentage_30d"] > -100)]

# Get unique "segmento" categories, remove None values and sort them alphabetically
segmento_values = delta_aum["segmento"].unique()
segmento_order = sorted(value for value in segmento_values if value is not None)

palette = {
    'DIRECTO CORE': "#7fb8e6", 
    'DIRECTO UPPER': "#016fb9",
    'AFLUENTE': "#ffbb00", 
    'SFO': "#00bb5e",
    'MFO': "#ff9800"
}

plt.figure(figsize=(20,8))
fig = sns.boxplot(data=delta_aum, y="Percentage_30d", x="segmento", palette=palette, order=segmento_order)

plt.xlabel('Segmento Midas')
plt.ylabel('Porcentaje de Variación Mensual \n Últimos 12m')
plt.ylim(-50, 50)

plt.show(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ###### C) Cliente

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df = spark.sql("""
      select
          aum.te_rut,
          aum.te_rut_cabecera,
          aum.tf_fecha,
          aum.banquero,
          aum.consejero,
          aum.segmento,
          aum.AUM,
          case 
            when LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from analytics_inversiones.t_pdlb_alerta_bp_deltaaum_cliente aum
      where tf_fecha >= cast('2022-08-01' as date)""")

df_estables = df_estables.filter(~col("segmento").isin(['SFO', 'MFO']))
df_estables = df_estables.filter(col("Tf_fecha") >= '2022-08-01')

# Lista de cortes
cortes = ["1d", "7d","30d", "60d", "90d", "180d", "360d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
    statistics_df = (
        df
        .agg(
            avg(f"Percentage_{corte}").alias("mean"),
            expr(f"percentile_approx(Percentage_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75, 0.9, 0.05))").alias("percentiles"),
            expr(f"percentile_approx(Percentage_{corte}, 0.25) - 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("lower_fence"),
            expr(f"percentile_approx(Percentage_{corte}, 0.75) + 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("upper_fence")
        )
        .withColumn("corte", lit(corte))
        .select(
            "corte",
            "mean",
            expr("percentiles[6]").alias("percentile_5"),
            expr("percentiles[0]").alias("percentile_10"),
            expr("percentiles[1]").alias("percentile_20"),
            expr("percentiles[2]").alias("percentile_25"),
            expr("percentiles[3]").alias("median"),
            expr("percentiles[4]").alias("percentile_75"),
            expr("percentiles[5]").alias("percentile_90"),
        )
    )
    statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

cortes = ["30d", "60d", "90d", "180d"]

for corte in cortes:
    column_name = f"Percentage_{corte}"
    total_count = df.filter(df[column_name].isNotNull()).count()
    above_20_count = df.filter(df[column_name] > 20).count()
    percentage = (above_20_count / total_count) * 100
    print(f"Para el corte {corte}:")
    print(f"Cantidad de ocurrencias sobre 20% en cambio de AUM: {above_20_count}")
    print(f"Total de ocurrencias: {total_count}")
    print(f"Porcentaje de ocurrencias sobre 20% en cambio de AUM: {percentage}%")
    print("----------------------")

for corte in cortes:
    column_name = f"Percentage_{corte}"
    total_count = df.filter(df[column_name].isNotNull()).count()
    above_20_count = df.filter(df[column_name] < -20).count()
    percentage = (above_20_count / total_count) * 100
    print(f"Para el corte {corte}:")
    print(f"Cantidad de ocurrencias bajo -20% en cambio de AUM: {above_20_count}")
    print(f"Total de ocurrencias: {total_count}")
    print(f"Porcentaje de ocurrencias bajo -20% en cambio de AUM: {percentage}%")
    print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC ###### D) Filtrar solo las caídas

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df = spark.sql("""
      select
          aum.rut_cabecera,
          aum.tf_fecha,
          aum.banquero,
          aum.consejero,
          aum.segmento,
          aum.AUM,
          case 
            when LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM aum
      """)

df = df.filter(~col("segmento").isin(['SFO', 'MFO']))
df = df.filter(col("Tf_fecha") >= '2022-08-01')
print()

# Lista de cortes
cortes = ["1d", "7d","30d", "60d", "90d", "180d", "360d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  df = df.filter(col("Percentage_{}".format(corte)) < 0)
  statistics_df = (
      df
      .agg(
          avg(f"Percentage_{corte}").alias("mean"),
          expr(f"percentile_approx(Percentage_{corte}, array( 0.1, 0.20, 0.50, 0.8, 0.9))").alias("percentiles"),
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "mean",
          expr("percentiles[0]").alias("percentile_10"),
          expr("percentiles[1]").alias("percentile_20"),
          expr("percentiles[2]").alias("median"),
          expr("percentiles[3]").alias("percentile_75"),
          expr("percentiles[4]").alias("percentile_90"),
      )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

# MAGIC %sql
# MAGIC select count (distinct rut_cabecera) from(
# MAGIC       select
# MAGIC           aum.rut_cabecera,
# MAGIC           aum.tf_fecha,
# MAGIC           aum.banquero,
# MAGIC           aum.consejero,
# MAGIC           aum.segmento,
# MAGIC           aum.AUM,
# MAGIC           case 
# MAGIC             when LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
# MAGIC             (aum.AUM / LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
# MAGIC             else null 
# MAGIC           end as Percentage_1d,
# MAGIC           case 
# MAGIC             when LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
# MAGIC             (aum.AUM / LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
# MAGIC             else null 
# MAGIC           end as Percentage_7d,
# MAGIC           case 
# MAGIC             when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
# MAGIC             (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
# MAGIC             else null 
# MAGIC           end as Percentage_30d,
# MAGIC           case 
# MAGIC             when LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
# MAGIC             (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
# MAGIC             else null 
# MAGIC           end as Percentage_60d,
# MAGIC           case 
# MAGIC             when LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
# MAGIC             (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
# MAGIC             else null 
# MAGIC           end as Percentage_90d,
# MAGIC           case 
# MAGIC             when LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
# MAGIC             (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
# MAGIC             else null 
# MAGIC           end as Percentage_180d,
# MAGIC           case 
# MAGIC             when LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
# MAGIC             (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
# MAGIC             else null 
# MAGIC           end as Percentage_360d
# MAGIC       from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM aum
# MAGIC )A where A.segmento not in ('SFO', 'MFO') and a.tf_fecha > cast('2022-08-01' as date)
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ###### E) Cliente sin MFO ni SFO

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df = spark.sql("""
      select
          aum.te_rut,
          aum.te_rut_cabecera,
          aum.tf_fecha,
          aum.banquero,
          aum.consejero,
          aum.segmento,
          aum.AUM,
          case 
            when LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.te_rut order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.te_rut order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from analytics_inversiones.t_pdlb_alerta_bp_deltaaum_cliente aum
      """)


df_estables = df_estables.filter(~col("segmento").isin(['SFO', 'MFO']))
df_estables = df_estables.filter(col("Tf_fecha") >= '2022-08-01')
# Lista de cortes
cortes = ["1d", "7d","30d", "60d", "90d", "180d", "360d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  df = df.filter(col("Percentage_{}".format(corte)) < 0)
  statistics_df = (
      df
      .agg(
          avg(f"Percentage_{corte}").alias("mean"),
          expr(f"percentile_approx(Percentage_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75, 0.9, 0.05))").alias("percentiles"),
          expr(f"percentile_approx(Percentage_{corte}, 0.25) - 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("lower_fence"),
          expr(f"percentile_approx(Percentage_{corte}, 0.75) + 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("upper_fence")
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "mean",
          expr("percentiles[6]").alias("percentile_5"),
          expr("percentiles[0]").alias("percentile_10"),
          expr("percentiles[1]").alias("percentile_20"),
          expr("percentiles[2]").alias("percentile_25"),
          expr("percentiles[3]").alias("median"),
          expr("percentiles[4]").alias("percentile_75"),
          expr("percentiles[5]").alias("percentile_90"),
          "lower_fence",
          "upper_fence"
      )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ######F) Cabecera sin MFO ni SFO

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df = spark.sql("""
      select
          aum.rut_cabecera,
          aum.tf_fecha,
          aum.banquero,
          aum.consejero,
          aum.segmento,
          aum.AUM,
          case 
            when LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 1, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM_rolling_daily, 7, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 60, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 90, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 180, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM_rolling_weekly / LAG(aum.AUM_rolling_weekly, 360, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM aum
      """)


df_estables = df.filter(~col("segmento").isin(['SFO', 'MFO']))
df_estables = df.filter(col("Tf_fecha") >= '2022-08-01')
# Lista de cortes
cortes = ["1d", "7d","30d", "60d", "90d", "180d", "360d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  statistics_df = (
      df
      .agg(
          avg(f"Percentage_{corte}").alias("mean"),
          expr(f"percentile_approx(Percentage_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75, 0.9))").alias("percentiles"),
          expr(f"percentile_approx(Percentage_{corte}, 0.25) - 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("lower_fence"),
          expr(f"percentile_approx(Percentage_{corte}, 0.75) + 1.5 * (percentile_approx(Percentage_{corte}, 0.75) - percentile_approx(Percentage_{corte}, 0.25))").alias("upper_fence")
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "mean",

          expr("percentiles[0]").alias("percentile_10"),
          expr("percentiles[1]").alias("percentile_20"),
          expr("percentiles[2]").alias("percentile_25"),
          expr("percentiles[3]").alias("median"),
          expr("percentiles[4]").alias("percentile_75"),
          expr("percentiles[5]").alias("percentile_90"),
          "lower_fence",
          "upper_fence"
      )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Definicion del publico objetivo

# COMMAND ----------

# MAGIC %md
# MAGIC ####2.1 AuM

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC         * 
# MAGIC       from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM 
# MAGIC where tf_fecha > cast('2022-08-01' as date) limit 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_Alerta_BP_FugaAUM_PO as (
# MAGIC select
# MAGIC   aum.rut_cabecera as te_rut_cabecera,
# MAGIC   aum.tf_fecha,
# MAGIC   aum.banquero,
# MAGIC   aum.consejero,
# MAGIC   aum.segmento,
# MAGIC   aum.AUM,
# MAGIC   case 
# MAGIC     when LAG(aum.aum, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) <> 0 then 
# MAGIC     (aum.aum / LAG(aum.aum, 30, 0) over (partition by aum.rut_cabecera order by aum.tf_fecha) - 1)*100 
# MAGIC     else null 
# MAGIC   end as Percentage
# MAGIC from (select * from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM where tf_fecha >= cast('2021-08-01' as date))aum
# MAGIC where tf_fecha >= cast('2022-08-01' as date)
# MAGIC )

# COMMAND ----------

# MAGIC %md
# MAGIC ####2.2 Funnel

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC --  count(distinct aum.te_rut),
# MAGIC   count(distinct aum.te_rut_cabecera)
# MAGIC from analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO aum
# MAGIC where 
# MAGIC   aum.AUM > 0
# MAGIC   and aum.tf_fecha = cast('2023-07-31' as date)

# COMMAND ----------

# MAGIC %md
# MAGIC ####2.3 Filtro por Porcentaje X

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_Alerta_BP_FugaAUM_PO_cumple as (
# MAGIC SELECT 
# MAGIC   Te_rut_cabecera,
# MAGIC --  Te_rut, 
# MAGIC   PERCENTILE_CONT(0.2) WITHIN GROUP (ORDER BY percentage) AS percentil_10,
# MAGIC   case when PERCENTILE_CONT(0.2) WITHIN GROUP (ORDER BY percentage) <= -18.5 THEN 0 ELSE 1 END Flag_estable
# MAGIC /*
# MAGIC FROM (
# MAGIC   SELECT Te_rut_cabecera, /*Te_rut,*/ tf_fecha, percentage
# MAGIC   FROM analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO
# MAGIC ) subquery
# MAGIC */
# MAGIC FROM analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO
# MAGIC GROUP BY Te_rut_cabecera/*, Te_rut*/)
# MAGIC

# COMMAND ----------

# MAGIC %sql 
# MAGIC select * from t_pdlb_Alerta_BP_FugaAUM_PO_cumple filtro02 where filtro02.flag_estable = 1

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_Alerta_BP_FugaAUM_PO_tablon as (
# MAGIC SELECT 
# MAGIC   cast(aum.te_rut as bigint),
# MAGIC   cast(aum.te_rut_cabecera as bigint),
# MAGIC   aum.tf_fecha,
# MAGIC   aum.banquero,
# MAGIC   aum.consejero,
# MAGIC   aum.segmento,
# MAGIC   cast(aum.AUM as bigint),
# MAGIC   cast(AVG(aum.AUM) OVER (PARTITION BY aum.Te_rut ORDER BY aum.Tf_fecha ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) as bigint) AUM_rolling_daily
# MAGIC from analytics_inversiones.t_pdlb_alerta_bp_deltaaum_cliente aum
# MAGIC   join t_pdlb_Alerta_BP_FugaAUM_PO_cumple filtro02
# MAGIC     on filtro02.te_rut_cabecera = aum.te_rut_cabecera
# MAGIC     and filtro02.flag_estable = 1
# MAGIC     and filtro02.percentil_10 is not null
# MAGIC   where aum.aum > 0
# MAGIC     and aum.tf_fecha = cast('2023-07-31' as date)
# MAGIC
# MAGIC --where aum.tf_fecha >= cast('2022-08-01' as date)
# MAGIC )

# COMMAND ----------

# MAGIC %md
# MAGIC ####2.4 Filtrados

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count(distinct te_rut_cabecera),
# MAGIC   count(distinct te_rut),
# MAGIC   count(distinct tf_Fecha)
# MAGIC from analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO_tablon

# COMMAND ----------

# MAGIC %md 
# MAGIC ## 3. Analisis y Simulacion

# COMMAND ----------

# MAGIC %md 
# MAGIC ### A) Tablon cabeceras estables

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_Alerta_BP_FugaAUM_PO_tablon_cabecera as (
# MAGIC     select
# MAGIC         delta_aum.rut_cabecera as te_rut_cabecera,
# MAGIC         delta_aum.tf_fecha,
# MAGIC         delta_aum.banquero,
# MAGIC         delta_aum.consejero,
# MAGIC         delta_aum.segmento,
# MAGIC         SUM(delta_aum.AUM) AUM,
# MAGIC         SUM(delta_aum.AUM_rolling_daily) AUM_rolling_daily
# MAGIC     from t_pdlb_Alerta_BP_DeltaAUM delta_aum
# MAGIC     join(select distinct 
# MAGIC             te_rut_cabecera 
# MAGIC         from  
# MAGIC             analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO_tablon) aux
# MAGIC             on aux.te_rut_cabecera = delta_aum.rut_cabecera
# MAGIC     group by           
# MAGIC         rut_cabecera,
# MAGIC         tf_fecha,
# MAGIC         banquero,
# MAGIC         consejero,
# MAGIC         segmento)

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count(distinct te_rut_cabecera),
# MAGIC   count(distinct tf_fecha)
# MAGIC from analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO_tablon_cabecera

# COMMAND ----------

# MAGIC %md 
# MAGIC ### B) Distribucion Clientes estables

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df_estables = spark.sql("""
      select
          te_rut_cabecera,
          tf_fecha,
          banquero,
          consejero,
          segmento,
          AUM,
          case 
            when LAG(Aum, 1, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 1, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(Aum, 7, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 7, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(Aum, 30, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 30, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(Aum, 60, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 60, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(Aum, 90, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 90, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(Aum, 180, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 180, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(Aum, 360, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 360, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO_tablon_cabecera
      """)

df_estables = df_estables.filter(~col("segmento").isin(['SFO', 'MFO']))
df_estables = df_estables.filter(col("Tf_fecha") >= '2022-08-01')

# Lista de cortes
cortes = ["1d", "7d","30d", "60d", "90d", "180d", "360d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
    df_estables_aux = df_estables.filter(col("Percentage_{}".format(corte)) < 0)
    statistics_df = (
        df_estables_aux
        .agg(
            avg(f"Percentage_{corte}").alias("mean"),
            count(f"Percentage_{corte}").alias("count"),
            expr(f"percentile_approx(Percentage_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.80, 0.9, 0.05))").alias("percentiles"),
        )
        .withColumn("corte", lit(corte))
        .select(
            "corte",
            "count",
            expr("percentiles[6]").alias("percentile_5"),
            expr("percentiles[0]").alias("percentile_10"),
            expr("percentiles[1]").alias("percentile_20"),
            expr("percentiles[2]").alias("percentile_25"),
            expr("percentiles[3]").alias("median"),
            expr("percentiles[4]").alias("percentile_80"),
            expr("percentiles[5]").alias("percentile_90"),
        )
    )
    statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

import pandas as pd
import numpy as np
import seaborn as sns
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.distributions.empirical_distribution import ECDF

# Para este ejemplo, vamos a asumir que df_estables es un DataFrame de pandas
# Si todavía es un DataFrame de Spark, puedes convertirlo a pandas usando df_estables.toPandas()

df_estables = spark.sql("""
      select
          te_rut_cabecera,
          tf_fecha,
          banquero,
          consejero,
          segmento,
          AUM,
          case 
            when LAG(Aum, 1, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 1, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(Aum, 7, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 7, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(Aum, 30, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 30, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(Aum, 60, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 60, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(Aum, 90, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 90, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(Aum, 180, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 180, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(Aum, 360, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 360, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO_tablon_cabecera
      """)

df_estables = df_estables.filter(~col("segmento").isin(['SFO', 'MFO']))
df_estables = df_estables.filter(col("Tf_fecha") >= '2022-08-01').toPandas()

cortes = ["60d", "90d"]

for corte in cortes:
    data_corte = df_estables[(df_estables["Percentage_{}".format(corte)] > -100) & 
                       (df_estables["Percentage_{}".format(corte)] < 0)]
    data = data_corte["Percentage_{}".format(corte)]
    if not data.empty:  
        plt.figure(figsize=(8, 7.5))  # Crea una nueva figura
        ecdf = sm.distributions.ECDF(data)
        plt.plot(ecdf.y, ecdf.x, label="Porcentaje {}".format(corte))  # Intercambia las variables x e y
        plt.ylabel('Porcentaje de Variación')  # Intercambia las etiquetas del eje
        plt.xlabel('Probabilidad Acumulada')
        plt.legend(loc='upper right')  # Cambia la ubicación de la leyenda para que se ajuste a los nuevos ejes
        plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.1 Simulacion

# COMMAND ----------

# MAGIC %md
# MAGIC #### A. Solo clientes estables

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr, lit
from pyspark.sql.functions import approx_count_distinct, avg, col, collect_list, collect_set, corr, count
from pyspark.sql.functions import first, kurtosis, last, max, mean, min, skewness, stddev, stddev_pop, stddev_samp
from pyspark.sql.functions import sum, sumDistinct, var_pop, var_samp, variance
from pyspark.sql import Window

df = spark.sql("""
      select
          aum.te_rut_cabecera,
          aum.tf_fecha,
          aum.banquero,
          aum.consejero,
          aum.segmento,
          aum.AUM,
          case 
            when LAG(aum.AUM, 1, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM, 1, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_1d,
          case 
            when LAG(aum.AUM, 7, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM, 7, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_7d,
          case 
            when LAG(aum.AUM, 30, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM, 30, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(aum.AUM, 60, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM, 60, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(aum.AUM, 90, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM, 90, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(aum.AUM, 180, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM, 180, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(aum.AUM, 360, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) <> 0 then 
            (aum.AUM / LAG(aum.AUM, 360, 0) over (partition by aum.te_rut_cabecera order by aum.tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO_tablon_cabecera aum
      """)


df = df.filter(~col("segmento").isin(['SFO', 'MFO']))
df = df.filter(col("Tf_fecha") >= '2022-08-01')

# Lista de cortes
cortes = ["1d", "7d","30d", "60d", "90d", "180d", "360d"]

# Lista para almacenar los DataFrames de estadísticas
statistics_dfs = []

# Calcula las estadísticas deseadas para cada corte
for corte in cortes:
  df = df.filter(col("Percentage_{}".format(corte)) < 0)
  statistics_df = (
      df
      .agg(
          count(f"Percentage_{corte}").alias("count"),
          avg(f"Percentage_{corte}").alias("mean"),
          expr(f"percentile_approx(Percentage_{corte}, array(0.1, 0.20, 0.25, 0.50, 0.75, 0.9, 0.05))").alias("percentiles"),
      )
      .withColumn("corte", lit(corte))
      .select(
          "corte",
          "count",
          "mean",
          expr("percentiles[6]").alias("percentile_5"),
          expr("percentiles[0]").alias("percentile_10"),
          expr("percentiles[1]").alias("percentile_20"),
          expr("percentiles[2]").alias("percentile_25"),
          expr("percentiles[3]").alias("median"),
          expr("percentiles[4]").alias("percentile_75"),
          expr("percentiles[5]").alias("percentile_90"),
      )
  )
  statistics_dfs.append(statistics_df)

# Combina los DataFrame de estadísticas en uno solo
result_df = statistics_dfs[0]
for i in range(1, len(statistics_dfs)):
    result_df = result_df.union(statistics_dfs[i])

result_df.display()

# COMMAND ----------

from pyspark.sql.window import Window
from pyspark.sql.functions import col, when, lag, count, sum, datediff, lit, last, asc, min, max, expr
from pyspark.sql import functions as F
from functools import reduce

data = spark.sql("""
    select
        te_rut_cabecera,
        tf_fecha,
        banquero,
        consejero,
        segmento,
        AUM,
        case 
          when LAG(Aum, 30, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
          (AUM / LAG(Aum, 30, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
          else null 
        end as Percentage_30d,
        case 
          when LAG(Aum, 60, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
          (AUM / LAG(Aum, 60, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
          else null 
        end as Percentage_60d,
        case 
          when LAG(Aum, 90, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
          (AUM / LAG(Aum, 90, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
          else null 
        end as Percentage_90d,
        case 
          when LAG(Aum, 180, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
          (AUM / LAG(Aum, 180, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
          else null 
        end as Percentage_180d,
        case 
          when LAG(Aum, 360, 0) over (partition by te_rut_cabecera order by tf_fecha) <> 0 then 
          (AUM / LAG(Aum, 360, 0) over (partition by te_rut_cabecera order by tf_fecha) - 1)*100 
          else null 
        end as Percentage_360d
    from analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO_tablon_cabecera""")

data = data.filter(~col("segmento").isin(['SFO', 'MFO']))
data = data.filter(col("Tf_fecha") >= '2022-08-01')

df_alerta = spark.createDataFrame([], 'i INT, ventana INT, te_rut_cabecera INT, Caida FLOAT, Fecha_Alerta DATE, Oportunidad FLOAT')

windowSpec = Window.partitionBy("te_rut_cabecera").orderBy("tf_fecha")
alertas_list = list()

for ventana in [60, 90]:
  df_aux1 = data.withColumn(f"Percentage_{ventana}d_nozero", when(col(f"Percentage_{ventana}d") != 0, col(f"Percentage_{ventana}d")).otherwise(float('nan')))
  df_aux1 = df_aux1.withColumn(f"AUM_{ventana}d", col("AUM") / (col(f"Percentage_{ventana}d_nozero") / 100 + 1))

  for i in range(-50, -20):
    df_aux2 = df_aux1.withColumn("alerta", when(col(f"Percentage_{ventana}d") <= i, lit(1)).otherwise(0))
    df_aux2 = df_aux2.withColumn(f"Fecha_Alerta_{ventana}_{i}", when(col("alerta") == 1, col("tf_fecha")))
    df_aux2 = df_aux2.filter(col("alerta") == 1)
    df_aux4 = df_aux2.select(lit(i).alias("i"), 
                            lit(ventana).alias("ventana"), 
                            "te_rut_cabecera", 
                            col(f"Percentage_{ventana}d").alias("Caida"),
                            col(f"Fecha_Alerta_{ventana}_{i}").alias("Fecha_Alerta"),
                            col(f"AUM_{ventana}d").alias("AUM_prev"),
                            col(f"AUM").alias("AUM"),
                            (col(f"AUM_{ventana}d") - col("AUM")).alias("suma_oportunidad"))  
    alertas_list.append(df_aux4)
        

df_alerta = reduce(lambda a,b: a.union(b), alertas_list)
df_alerta.createOrReplaceTempView('df_alerta')

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from functools import reduce

# Ordenamos por te_rut_cabecera, ventana, i y Fecha_Alerta
windowSpec = Window.partitionBy("te_rut_cabecera", "ventana", "i").orderBy("Fecha_Alerta")

# Creamos el DataFrame con la primera Fecha_Alerta
data_first = df_alerta.withColumn("First_Fecha_Alerta", F.first("Fecha_Alerta").over(windowSpec))

# Creamos una columna que indique si la Fecha_Alerta actual es igual a la inicial o si pasaron más de 90 días desde la inicial
data_first = data_first.withColumn("Condicion", ((F.col("Fecha_Alerta") == F.col("First_Fecha_Alerta")) | (F.datediff(F.col("Fecha_Alerta"), F.lag("Fecha_Alerta").over(windowSpec)) >= 60)))

# Filter rows that meet conditions and update "First_Fecha_Alerta" column
data_final = data_first.filter(F.col("Condicion") == True).withColumn("First_Fecha_Alerta", F.col("Fecha_Alerta"))
data_final = data_final.dropDuplicates()
data_final.createOrReplaceTempView('data_final')
data_final.display()

# COMMAND ----------

# MAGIC %sql
# MAGIC select count (distinct te_rut_cabecera) from data_final where ventana = 60

# COMMAND ----------

# MAGIC %md
# MAGIC #####Resultados

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from data_final where te_rut_cabecera = 2034544 order by ventana, i

# COMMAND ----------

# MAGIC %md
# MAGIC Fuga Efectiva

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   ventana,
# MAGIC   i,
# MAGIC   count(*) N_Alertas,
# MAGIC   count(distinct te_rut_cabecera) N_cabeceras,
# MAGIC   sum(suma_oportunidad) / 1000000 Oportunidad_MM
# MAGIC from  data_final 
# MAGIC   where  1=1
# MAGIC   and caida > -90
# MAGIC group by ventana, i
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct 
# MAGIC   cab.banquero,
# MAGIC   cab.segmento,
# MAGIC   fuga.i,
# MAGIC   fuga.ventana,
# MAGIC   fuga.te_rut_cabecera,
# MAGIC   fuga.fecha_alerta,
# MAGIC   fuga.suma_oportunidad / 1000000
# MAGIC from  data_final fuga
# MAGIC left join pdlb_Alerta_BP_cabeceras cab 
# MAGIC   on cab.rut_cabecera = fuga.te_rut_cabecera
# MAGIC     where  fuga.caida > -90
# MAGIC     and fuga.i =-50
# MAGIC     and fuga.ventana = 90
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC Fuga total

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   ventana,
# MAGIC   i,
# MAGIC   count(distinct te_rut_cabecera) N_cabeceras,
# MAGIC   sum(suma_oportunidad) / 1000000 Oportunidad_MM
# MAGIC from  data_final 
# MAGIC   where  1=1
# MAGIC   and caida < -90
# MAGIC group by ventana, i
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   ventana,
# MAGIC   i,
# MAGIC   count(distinct *)               N_alertas,
# MAGIC   count(distinct te_rut_cabecera) N_cabeceras,
# MAGIC   sum(suma_oportunidad) / 1000000 Oportunidad_MM,
# MAGIC   
# MAGIC from data_final
# MAGIC where ventana = 60
# MAGIC  and caida > -50
# MAGIC group by ventana, i
# MAGIC ;
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #### B. Todos los Cabecera

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM limit 10;

# COMMAND ----------

from pyspark.sql.window import Window
from pyspark.sql.functions import col, when, lag, count, sum, datediff, lit

df_aux = spark.sql("""
      select
          rut_cabecera as te_rut_cabecera,
          tf_fecha,
          banquero,
          consejero,
          segmento,
          AUM,
          case 
            when LAG(Aum, 30, 0) over (partition by rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 30, 0) over (partition by rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_30d,
          case 
            when LAG(Aum, 60, 0) over (partition by rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 60, 0) over (partition by rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_60d,
          case 
            when LAG(Aum, 90, 0) over (partition by rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 90, 0) over (partition by rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_90d,
          case 
            when LAG(Aum, 180, 0) over (partition by rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 180, 0) over (partition by rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_180d,
          case 
            when LAG(Aum, 360, 0) over (partition by rut_cabecera order by tf_fecha) <> 0 then 
            (AUM / LAG(Aum, 360, 0) over (partition by rut_cabecera order by tf_fecha) - 1)*100 
            else null 
          end as Percentage_360d
      from analytics_inversiones.t_pdlb_Alerta_BP_DeltaAUM
      where segmento not in ('SFO', 'MFO')""")

df_aux = df_aux.filter(~col("segmento").isin(['SFO', 'MFO']))
df_aux = df_aux.filter(col("Tf_fecha") >= '2022-08-01')

df_oportunidad = spark.createDataFrame([], 'i INT, ventana INT, segmento STRING, te_rut_cabecera INT, n_alertas INT, n_clientes INT, suma_oportunidad FLOAT')

df_banqueros = spark.createDataFrame([], 'i INT, ventana INT, banquero STRING, te_rut_cabecera INT, n_alertas INT, n_clientes INT, suma_oportunidad FLOAT')

for ventana in [30, 60, 90, 180]:

    df_aux = df_aux.withColumn(f"Percentage_{ventana}d_nozero", when(col(f"Percentage_{ventana}d") != 0, col(f"Percentage_{ventana}d")).otherwise(float('nan')))
    df_aux = df_aux.withColumn(f"AUM_{ventana}d", col("AUM") / col(f"Percentage_{ventana}d_nozero"))
    
    for i in range(-25, -5):
        
        df_aux = df_aux.withColumn("alerta", when(col(f"Percentage_{ventana}d") <= i, lit(1)).otherwise(lit(0)))
        df_aux = df_aux.withColumn("Fecha_Alerta_Previa", lag(when(col("alerta") == 1, col("tf_fecha"))).over(windowSpec))
        df_aux = df_aux.withColumn("Dias_Despues_Alerta", when(col("alerta") == 1, datediff(col("tf_fecha"), col("Fecha_Alerta_Previa"))))
        df_aux = df_aux.withColumn("new_alert", when((col("Dias_Despues_Alerta") > 30) & (col("alerta") == 1), lit(1)).otherwise(lit(0)))

        df_op = df_aux.filter("new_alert = 1").groupBy("te_rut_cabecera","segmento")\
            .agg(count(lit(1)).alias("n_alertas"), countDistinct("te_rut_cabecera").alias("n_clientes"), sum(col(f"AUM_{ventana}d") - col("AUM")).alias("suma_oportunidad"))
        df_op = df_op.select(lit(i).alias("i"), lit(ventana).alias("ventana"), "te_rut_cabecera", "segmento", "n_alertas", "n_clientes", "suma_oportunidad")

        df_banq = df_aux.filter("new_alert = 1").groupBy("te_rut_cabecera","banquero")\
            .agg(count(lit(1)).alias("n_alertas"), countDistinct("te_rut_cabecera").alias("n_clientes"), sum(col(f"AUM_{ventana}d") - col("AUM")).alias("suma_oportunidad"))
        df_banq = df_banq.select(lit(i).alias("i"), lit(ventana).alias("ventana"), "te_rut_cabecera", "banquero", "n_alertas", "n_clientes", "suma_oportunidad")


        df_oportunidad = df_oportunidad.union(df_op)
        df_banqueros = df_banqueros.union(df_banq)

df_banqueros.display()
df_oportunidad.display()

# COMMAND ----------

df_banqueros.createOrReplaceTempView('df_banqueros')
df_oportunidad.createOrReplaceTempView('df_oportunidad')

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   ventana,
# MAGIC   i, 
# MAGIC   sum(n_alertas)                as N_Alertas,
# MAGIC   sum(n_clientes)               as N_Clientes,
# MAGIC   -1* SUM(suma_oportunidad)/1000000 as Monto_Gatillo
# MAGIC from df_banqueros
# MAGIC group by ventana,i
# MAGIC order by Monto_Gatillo desc
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   ventana,
# MAGIC   banquero,
# MAGIC   i, 
# MAGIC   sum(n_alertas),
# MAGIC   sum(n_clientes),
# MAGIC   SUM(suma_oportunidad)
# MAGIC from df_banqueros
# MAGIC group by banquero, i;

# COMMAND ----------

# MAGIC %md
# MAGIC #### C. Clientes estables, AuM Spot vs Rolling 90D

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table T_pdlb_Alerta_BP_FugaAUM_Cabecera_Rolling as(
# MAGIC     select
# MAGIC       te_rut_cabecera,
# MAGIC       tf_fecha,
# MAGIC       banquero,
# MAGIC       consejero,
# MAGIC       segmento,
# MAGIC       AUM,
# MAGIC       AVG(AUM) OVER (PARTITION BY te_rut_cabecera ORDER BY Tf_fecha ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING) AUM_rolling_30,
# MAGIC       AVG(AUM) OVER (PARTITION BY te_rut_cabecera ORDER BY Tf_fecha ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING) AUM_rolling_60,
# MAGIC       AVG(AUM) OVER (PARTITION BY te_rut_cabecera ORDER BY Tf_fecha ROWS BETWEEN 90 PRECEDING AND 1 PRECEDING) AUM_rolling_90,
# MAGIC       AVG(AUM) OVER (PARTITION BY te_rut_cabecera ORDER BY Tf_fecha ROWS BETWEEN 180 PRECEDING AND 1 PRECEDING) AUM_rolling_180
# MAGIC     from analytics_inversiones.t_pdlb_Alerta_BP_FugaAUM_PO_tablon_cabecera
# MAGIC )

# COMMAND ----------

from pyspark.sql.window import Window
from pyspark.sql.functions import col, when, lag, count, sum, datediff, lit

df_aux = spark.sql("""
      select
          te_rut_cabecera,
          tf_fecha,
          banquero,
          consejero,
          segmento,
          AUM,
          (AUM / AUM_rolling_30) - 1    as Spot_30d,
          (AUM / AUM_rolling_60) - 1    as Spot_60d,
          (AUM / AUM_rolling_90) - 1    as Spot_90d,
          (AUM / AUM_rolling_180) -1    as Spot_180d
      from analytics_inversiones.T_pdlb_Alerta_BP_FugaAUM_Cabecera_Rolling""")

df_oportunidad = spark.createDataFrame([], 'i INT, ventana INT, segmento STRING, n_alertas INT, n_clientes INT, suma_oportunidad FLOAT')
df_banqueros = spark.createDataFrame([], 'i INT, ventana INT, banquero STRING, n_alertas INT, n_clientes INT, suma_oportunidad FLOAT')

for ventana in [30, 60, 90, 180]:

    df_aux = df_aux.withColumn(f"Percentage_{ventana}d_nozero", when(col(f"Spot_{ventana}d") != 0, col(f"Spot_{ventana}d")).otherwise(float('nan')))
    df_aux = df_aux.withColumn(f"AUM_{ventana}d", col("AUM") / col(f"Percentage_{ventana}d_nozero"))

    for i in range(-25, -5):
        
        df_aux = df_aux.withColumn("alerta", when(col(f"Spot_{ventana}d") <= i/100, lit(1)).otherwise(lit(0)))
        df_aux = df_aux.withColumn("Fecha_Alerta_Previa", lag(when(col("alerta") == 1, col("tf_fecha"))).over(windowSpec))
        df_aux = df_aux.withColumn("Dias_Despues_Alerta", when(col("alerta") == 1, datediff(col("tf_fecha"), col("Fecha_Alerta_Previa"))))
        df_aux = df_aux.withColumn("new_alert", when((col("Dias_Despues_Alerta") > 30) & (col("alerta") == 1), lit(1)).otherwise(lit(0)))

        df_op = df_aux.filter("new_alert = 1").groupBy("segmento")\
            .agg(count(lit(1)).alias("n_alertas"), countDistinct("te_rut_cabecera").alias("n_clientes"), sum(col(f"AUM_{ventana}d") - col("AUM")).alias("suma_oportunidad"))
        
        df_op = df_op.select(lit(i).alias("i"), lit(ventana).alias("ventana"), "segmento", "n_alertas", "n_clientes", "suma_oportunidad")

        df_banq = df_aux.filter("new_alert = 1").groupBy("banquero")\
            .agg(count(lit(1)).alias("n_alertas"), countDistinct("te_rut_cabecera").alias("n_clientes"), sum(col(f"AUM_{ventana}d") - col("AUM")).alias("suma_oportunidad"))
        
        df_banq = df_banq.select(lit(i).alias("i"), lit(ventana).alias("ventana"), "banquero", "n_alertas", "n_clientes", "suma_oportunidad")

        df_oportunidad = df_oportunidad.union(df_op)
        df_banqueros = df_banqueros.union(df_banq)

df_banqueros.display()
df_oportunidad.display()