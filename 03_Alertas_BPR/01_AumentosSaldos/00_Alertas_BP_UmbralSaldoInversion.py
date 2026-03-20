# Databricks notebook source
# MAGIC %md
# MAGIC ## Calculo de Saldo Promedio de Inversiones Banca Privada
# MAGIC Calcular el saldo promedio diario que tienen a nivel de cabecera los clientes dentro del segmento de la banca privada. Esto para generar filtro higienico de cuanto es el umbral.
# MAGIC 1. Creamos el tablon de saldos de inversion consolidado para la Banca Privada
# MAGIC 2. Agrupamos a Nivel de Cabecera
# MAGIC 3. Calculamos el AuM diario en el periodo (SUM(CDB + FFMM + DAP) / COUNT(Days))
# MAGIC 4. Evaluamos el valor

# COMMAND ----------

# MAGIC %md
# MAGIC #### 0. Inicializacion 

# COMMAND ----------

!pip install teradatasql
!pip install numpy
!pip install -U seaborn

# COMMAND ----------

import pandas as pd
import teradatasql
import seaborn as sns
import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.pyplot import axvline

## Usando Pandas y teradatasql para extraer la data
def query_to_df(query):
  with teradatasql.connect(host='teraprod.bci.cl',
                          database='DL_BP_BPriv',
                          user='pdelabo', 
                          password='Banco3094', 
                          logmech='LDAP') as connect:
    df = pd.read_sql(query, connect)
  return df

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1. Leyendo los datos 

# COMMAND ----------

## consulta en teradata que trae los saldos de forma agregada
q1_saldo_cuenta_cons = """
  SELECT 
    cab.rut_cabecera				  AS	Te_rut_cabecera
    , rutero.ie_rut  				  AS 	Te_rut
    , rutero.ie_party_id			AS 	Te_party_id
    , saldo_cmx.Fec_Saldo  	  AS 	Tf_fecha
    , SUM(saldo.Saldo) 				AS Td_saldo
    , SUM(saldo_cmx.Saldo) * ROUND(AVG(global_to_source_currency_rate))	AS Td_saldo_mx
    , Td_saldo + Td_saldo_mx  AS Saldo
  FROM DL_BP_BPriv.I_AE_RUTERO_BP_HIST rutero
  LEFT JOIN DL_BP_BPriv.AI_CABECERAS_BP cab 
    ON cab.rut = rutero.ie_rut
  JOIN DL_BP_BPriv.SALDOS_VISTAS_CTAS_CMX_BP saldo_cmx
    ON saldo_cmx.Cli_Rut = rutero.ie_rut
  JOIN EDW_VW.CURRENCY_TRANSLATION_RATE_HIST tc
    ON	tc.source_currency_cd LIKE '%999%'
    AND tc.global_currency_cd LIKE '1013%'
    AND tc.currency_trans_start_dt = saldo_cmx.Fec_Saldo
  JOIN DL_BP_BPriv.SALDOS_VISTAS_CTAS_BP saldo
    ON saldo.Cli_Rut = rutero.ie_rut
    AND saldo_cmx.Fec_Saldo = saldo.Fec_Saldo 
  WHERE rutero.ie_anomes_ref = (SELECT MAX(ie_anomes_ref) FROM I_AE_RUTERO_BP_HIST)
        AND saldo_cmx.Fec_Saldo between cast('{0}' as date) AND cast('{1}' as date)
  GROUP BY Te_rut_cabecera, Te_rut, Te_party_id, Tf_fecha
  """

q2_saldo_inversiones = """
  SELECT 
    te_rut
    ,tf_Fecha
    ,SUM(CASE WHEN tc_origen = 'DAP' THEN Te_Monto ELSE 0 END) as Monto_DAP
    ,SUM(CASE WHEN tc_origen = 'FFMM' THEN Te_Monto ELSE 0 END) as Monto_FFMM
    ,SUM(CASE WHEN tc_origen = 'CDB' THEN Te_Monto ELSE 0 END) as Monto_CDB
    , Monto_DAP + Monto_FFMM + Monto_CDB as AuM
  FROM(
    -- Monto en CdB
    SELECT
      sdab.customer_rut				         AS Te_rut,
      cast(sdab.Valuation_Dt as date)	AS Tf_fecha,
      'CDB'							              AS Tc_origen,
      SUM(sdab.custodian_value_clp) 	AS Te_monto
    FROM DL_BP_BPriv.Saldo_Diario_ACC_BP sdab
    GROUP by sdab.customer_rut, sdab.Valuation_Dt

    UNION ALL 

    -- Monto en DAP
    SELECT
      sddb.customer_rut					          AS Te_rut,
      cast(sddb.Dap_Balance_Dt as date)		AS Tf_fecha,
      'DAP'								                AS Tc_origen,
      SUM(sddb.Dap_Balance_Amt) 			    AS Te_monto
    FROM DL_BP_BPriv.Saldo_Diario_Dap_BP sddb 
    GROUP by sddb.customer_rut, sddb.Dap_Balance_Dt

    UNION ALL 

    -- Monto en FFMM
    SELECT
      sdfb.customer_rut				        AS Te_rut,
      cast(sdfb.Balance_Dt as date) 	AS Tf_fecha,
      'FFMM',
      SUM(sdfb.Balance_Amt) 			    AS Te_monto
    FROM DL_BP_BPriv.Saldo_Diario_Ffmm_BP sdfb

    GROUP by sdfb.customer_rut, sdfb.Balance_Dt)A
    WHERE A.Tf_fecha  between cast('{0}' as date) AND cast('{1}' as date)
    GROUP BY A.Te_rut, A.Tf_fecha
  """


# COMMAND ----------

df_saldo = query_to_df(q1_saldo_cuenta_cons.format('2022-07-01', '2023-07-13'))
df_inversiones = query_to_df(q2_saldo_inversiones.format('2022-07-01', '2023-07-13'))

print(df_saldo.head(10))
print(df_inversiones.head(10))

# COMMAND ----------

## Luego quiero sacar el saldo promedio en inversiones por cada uno de los clientes
## Para ello se juntan los dataframe a nivel de rut y luego se hacen un groupby a nivel de cabecera
df_cons = df_saldo.merge(df_inversiones, left_on = ['Te_rut', 'Tf_fecha'], right_on =['Te_rut', 'Tf_fecha'])
df_cons['Tf_fecha'] = pd.to_datetime(df_cons['Tf_fecha'])

## Luego quitamos los null de los datos
df_rut_cab = df_cons.dropna(subset=['Te_rut_cabecera'])

## Agrupamos por los cabecera y la fecha
df_cons_rut_cabecera = df_rut_cab.groupby(['Te_rut_cabecera','Te_rut', 'Tf_fecha']).agg({
                                                                                        'Td_saldo_mx': 'sum', 
                                                                                        'Td_saldo':'sum', 
                                                                                        'Monto_DAP':'sum', 
                                                                                        'Monto_FFMM':'mean', 
                                                                                        'Monto_CDB':'sum', 
                                                                                        'AuM':'sum', 
                                                                                        'Saldo': 'sum'})

df_cons_cabecera = df_rut_cab.groupby(['Te_rut_cabecera','Tf_fecha']).agg({
                                                                            'Td_saldo_mx': 'sum', 
                                                                            'Td_saldo':'sum', 
                                                                            'Monto_DAP':'sum', 
                                                                            'Monto_FFMM':'mean', 
                                                                            'Monto_CDB':'sum', 
                                                                            'AuM':'sum', 
                                                                            'Saldo': 'sum'})
df_cons_rut_cabecera = df_cons_rut_cabecera.reset_index()
df_cons_cabecera = df_cons_cabecera.reset_index()
print(df_cons_rut_cabecera.head())
print(df_cons_cabecera.head())                                                                            

# COMMAND ----------

## chequeo que sea distinto a nivel de rut_cabecera y de rut_cabecera+rut

df_cons_cabecera[(df_cons_cabecera['Te_rut_cabecera'] == 5220100) & (df_cons_cabecera['Tf_fecha'] == '2022-07-02')]

# COMMAND ----------

df_cons_rut_cabecera[(df_cons_rut_cabecera['Te_rut_cabecera'] == 5220100) & (df_cons_rut_cabecera['Tf_fecha'] == '2022-07-02')]

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2. Calculo

# COMMAND ----------

## luego calculamos la cantidad de dias que tiene saldo mayor a 0 y medias como la mediana, promedio

dias_saldo = df_cons_cabecera[df_cons_cabecera['AuM'] != 0].groupby('Te_rut_cabecera')['Tf_fecha'].count()
median_saldo = df_cons_cabecera.groupby('Te_rut_cabecera')['AuM'].median()
mean_saldo = df_cons_cabecera.groupby('Te_rut_cabecera')['AuM'].mean()
sum_saldo = df_cons_cabecera.groupby('Te_rut_cabecera')['AuM'].sum()

output = pd.DataFrame({'dias_saldo': dias_saldo, 'median_saldo': median_saldo, 'mean_saldo': mean_saldo, 'sum_saldo': sum_saldo})
output['dias_saldo'].fillna(0)
output['saldo_normalizado'] =  output['sum_saldo'] / output['dias_saldo']
output['saldo_normalizado'].fillna(0)
output = output.reset_index()
output.head()

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3. Ploteo

# COMMAND ----------

# MAGIC %md
# MAGIC ##### a. Saldo Normalizado

# COMMAND ----------

output.dropna(inplace=True)

# COMMAND ----------

## plotear saldo normalizado
sns.histplot(data=output, x="saldo_normalizado", kde=True)
# Set the start and end of the x-axis
plt.figure()

# COMMAND ----------

## plotear saldo normalizado en LOG
output['saldo_normalizado_log'] = np.log10(output['saldo_normalizado'])
sns.histplot(data=output, x="saldo_normalizado_log", kde=True)
percentiles = np.percentile(output['median_saldo_log'], [5, 25, 50, 75, 100])

# Add the percentiles to the histplot
for p in percentiles:
    plt.axvline(p, color='blue')

# Set the start and end of the x-axis
plt.figure()

# COMMAND ----------

## retornar el valor promedio y de la mediana respecto a la distribución
mean_log = output["saldo_normalizado_log"].mean()
median_log = output["saldo_normalizado_log"].median()
mean = output["saldo_normalizado"].mean()
median = output["saldo_normalizado"].median()

print("Valores de la distribucion ajustada por log son: \n Promedio = {0}; Mediana {1}".format(mean_log, median_log))
print("Valores de la distribucion: \n Promedio = {0}; Mediana {1}".format(mean, median))

# COMMAND ----------

# MAGIC %md
# MAGIC ##### b. Promedio

# COMMAND ----------

## plotear saldo normalizado
sns.histplot(data=output, x="mean_saldo", kde=True)
percentiles = np.percentile(output['median_saldo_log'], [5, 25, 50, 75, 100])

# Add the percentiles to the histplot
for p in percentiles:
    plt.axvline(p, color='blue')

# Set the start and end of the x-axis
plt.figure()

# COMMAND ----------

## plotear saldo normalizado en LOG
output['mean_saldo_log'] = np.log10(output['mean_saldo'])
sns.histplot(data=output, x="mean_saldo_log", kde=True)
percentiles = np.percentile(output['median_saldo_log'], [5, 25, 50, 75, 100])

# Add the percentiles to the histplot
for p in percentiles:
    plt.axvline(p, color='blue')

# Set the start and end of the x-axis
plt.figure()

# COMMAND ----------

# MAGIC %md
# MAGIC ##### c. Mediana

# COMMAND ----------

sns.histplot(data=output, x="median_saldo", kde=True)
# Set the start and end of the x-axis
plt.figure()

# COMMAND ----------

## plotear saldo normalizado en LOG
output['median_saldo_log'] = np.log10(output['median_saldo'])
data_plot = output[output['dias_saldo'] > 0]
sns.histplot(data=data_plot, x="median_saldo_log", kde=True)
percentiles = np.percentile(data_plot['median_saldo_log'], [5, 25, 50, 75, 100])

# Add the percentiles to the histplot
for p in percentiles:
    plt.axvline(p, color='blue')

# Set the start and end of the x-axis
plt.figure()

# COMMAND ----------

plot = data_plot[data_plot['median_saldo_log'] > 0 ]
percentiles = np.percentile(plot['median_saldo_log'], [5, 25, 50, 75, 100])

# Add the percentiles to the histplot
print(percentiles)


# COMMAND ----------

print(data_plot['median_saldo_log'].head())
print(data_plot['median_saldo_log'].min())
##percentiles = np.percentile(data_plot['median_saldo_log'], [5, 25, 50, 75, 100])

# COMMAND ----------

output.dropna(subset='dias_saldo	')