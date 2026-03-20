# Databricks notebook source
# MAGIC %md
# MAGIC # Ejercicio de metricas de error
# MAGIC Calcular el saldo promedio diario que tienen a nivel de cabecera los clientes dentro del segmento de la banca privada. Esto para generar filtro higienico de cuanto es el umbral.
# MAGIC 1. Metrica de error agregado
# MAGIC 2. Numero de dias con error mayor al parametro
# MAGIC 3. Error a nivel de cliente
# MAGIC 4. Error a nivel de cabecera
# MAGIC 5. Error a nivel de banquero

# COMMAND ----------

# MAGIC %md
# MAGIC Comentarios:
# MAGIC 1. Filtrar por 10% 
# MAGIC 2. Filtrar saldos menores a 100k - ojo con los saldos bajo, control de magnitud - error escalonado: Saldo sobre 1mclp para la Banca Privada 

# COMMAND ----------

# MAGIC %md
# MAGIC #### 0. Inicializacion 

# COMMAND ----------

## instalar teradatasql en el cluster
!pip install teradatasql

# COMMAND ----------

## EJERCICIO: Métricas de error en términos de flujos diarios de BP

import pandas as pd
import teradatasql
import seaborn as sns
import datetime
import numpy as np

## Usando Pandas y teradatasql para extraer la data
def query_to_df(query):
  """
  Funcion que se conecta a teradata y devuelve el resultado de una consulta como DataFrame
  """
  with teradatasql.connect(host='teraprod.bci.cl',
                          database='DL_BP_BPriv',
                          user='pdelabo', 
                          password='Banco3094', 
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

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1. Leyendo los datos 

# COMMAND ----------

## consulta en teradata que extra los clientes por segmento
## la tabla esta cargada con información de los últimos 6 meses acorde a la data del rutero de Banca Privada

query = """
        select * from DL_BP_BPriv.T_ai_tablon_fuga_diaria_evento_flujo_event
        """
df = query_to_df(query)

# COMMAND ----------

## métrica de cuantos días el error es +5%
## S_(t+1) = St + SUM(F_entrada) + SUM(F_salida * -1) -> pareciera por defecto
## St = S_(t-1) + SUM(F_entrada_t) + SUM(F_salida_t * -1) -> disminuye el error segun el excel

# partimos por ordenar el dataframe, a nivel de rut y fecha
df_sorted = df.reset_index()
df['SALDO_CONS'] = df['Td_SALDO_VISTA'] + df['Td_SALDO_VISTA_MX']
df['CARGOS_CONS'] = df['Td_CARGO_OTROS'] + df['Td_CARGO_CREDITOS'] + df['Td_CARGO_INV']+df['Td_CARGO_TEF']
df['ABONOS_CONS'] = df['Td_ABONO_OTROS'] + df['Td_ABONO_CREDITOS'] + df['Td_ABONO_INV']+df['Td_ABONO_TEF']
df_sorted = df_sorted.sort_values(['Td_RUT', 'Td_rut_cabecera', 'Tf_FECHA'], ascending = [True, True, True])

# Veamos la data
df_sorted.head(19)

# COMMAND ----------

# MAGIC %md
# MAGIC #### 3. Calculo

# COMMAND ----------

data = df_sorted[['Td_RUT', 'Td_rut_cabecera', 'Tf_FECHA', 'SALDO_CONS', 'ABONOS_CONS', 'CARGOS_CONS']]
data_agg = df_sorted.groupby('Tf_FECHA').sum().reset_index()

def calculate_error(df):
    mask = ((df['SALDO_CONS'] == 0) | df['Saldo_(t-1)'].isnull() | df['SALDO_CONS'].isnull())
    not_mask = ~mask
    return np.where(mask, 0, abs(df['SALDO_CONS'] - df['Saldo_esperado']) / df['SALDO_CONS'] * not_mask)

def check_saldo_individual(df):
    df = df.sort_values(['Td_RUT', 'Tf_FECHA'])
    df['Saldo_(t-1)'] = df.groupby('Td_RUT')['SALDO_CONS'].shift(-1)
    df['Saldo_esperado'] = df['Saldo_(t-1)'] + df['ABONOS_CONS'] + df['CARGOS_CONS']
    df['Error_porcentual'] = calculate_error(df)
    df['Check_Error'] = (df['Error_porcentual'] > 0.05).astype(int)
    return df

df_ind = check_saldo_individual(data)
df_ind.head()

# COMMAND ----------

## NO CONSIDERAR
## Funcion que chequea si el saldo del dia t1 se condice con los flujos de t0 a nivel individual
def calculate_error(row):
  if ((row['SALDO_CONS'] == 0) or pd.isnull(row['Saldo_(t-1)']) or pd.isnull(row['SALDO_CONS'])):
    return 0
  else:
    return abs(row['SALDO_CONS'] - row['Saldo_esperado']) / row['SALDO_CONS']

## para cada cliente y cada dia, vemos si el porcentaje de error es mayor al threshold definido, que actualmente se usa en 5%
## Ojo con esto que se me demora en promedio 16 minutos
def check_saldo_individual(df):
  df = df.sort_values(['Td_RUT', 'Tf_FECHA'])
  result = None
  clients = df.groupby('Td_RUT')
  for name, client  in clients:
    client = client.copy()
    client['Saldo_(t-1)'] = client['SALDO_CONS'].shift(-1)
    client['Saldo_esperado'] = client['Saldo_(t-1)'] + client['ABONOS_CONS'] + client['CARGOS_CONS']
    ## aplicamos funcion para calcular el error porcentual
    client['Error_porcentual'] = client.apply(calculate_error, axis=1)
    
    ## devuelve 0 en caso que el error sea menor a 5% sino 1
    client['Check_Error'] = (client['Error_porcentual'] > 0.05).astype(int)
    
    ## concatenamos el dataframe
    if result is None:
      result = client
    else:
      result= pd.concat([result, client])
  return result

df_ind = check_saldo_individual(data)
df_ind.head(10)

# COMMAND ----------

## Funcion que chequea si el saldo del dia t1 se condice a nivel de flujos a nivel consolidado
## es una aproximación simple, dado que mueve todo uno hacia abajo (ya esta ordenado)

def check_saldo_agg(df):
  df['Saldo_(t-1)'] = df['SALDO_CONS'].shift(-1)
  df['Saldo_esperado'] = df['Saldo_(t-1)'] + df['ABONOS_CONS'] + df['CARGOS_CONS']
  df['Error_porcentual'] = abs(df['Saldo_esperado'] - df['SALDO_CONS']) / df['SALDO_CONS']
  ## devuelve 0 en caso que el error sea menor a 5% sino 1
  df['Check_Error'] = (df['Error_porcentual'] > 0.05).astype(int) 
  return df
  
df_agg_error = check_saldo_agg(data_agg)
df_agg_error.head()

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Comparar con resultados del Excel:
# MAGIC     - Rut 99596570
# MAGIC 1. Métricas individuales:
# MAGIC     - Número de días con error sobre el 5% de forma individual por cada cliente
# MAGIC     - % de error los días que presentan desviación
# MAGIC     - Persona que registra el mayor error porcentual promedio
# MAGIC     - Error promedio en desviacion
# MAGIC     
# MAGIC 2. Métricas agregadas:
# MAGIC     - Número de días con error sobre el 5% de forma agregada por conjunto de clientes
# MAGIC     - % de error los días que presentan desviación
# MAGIC     - Causas de las principales desviaciones, a modo general 

# COMMAND ----------

## Comparando que los resultados sean iguales que el Excel: 
# https://docs.google.com/spreadsheets/d/1Q9ddn1Y7m8zzGYHkIU4bhFVCVDSeYnNjcols1yn5ykE/edit#gid=1527945156
df_excel = df_ind[df_ind['Td_RUT'] == 17090140].sort_values('Tf_FECHA', ascending = True)
print(df_excel.head(10))
contar = df_excel["Check_Error"].apply(lambda x: x > 0).sum()
print("Cantidad de dias sobre: {0}".format(contar))

# COMMAND ----------

## chequeo de valores individuales
print("="*20+"Individuales"+"="*20)
errores_ind =  df_ind[df_ind['Check_Error'] == 1]
porcentaje_dias_ind = (errores_ind.shape[0]) / df_ind.shape[0]
print(errores_ind.head(10))
print("La cantidad de registros que hay son: {0}".format(df_ind.shape[0]))
print("El numero de veces que hay errores son: {0}".format((errores_ind.shape[0])))
print("El porcentaje del total de dias que hay error sobre el 5% de forma individual es: {0}".format(porcentaje_dias_ind))

## chequeo de valores agregados
print("="*20+"Consolidado"+"="*20)
print(df_agg_error.head(10))
porcentaje_dias_agg = (errores_agg.shape[0]) / df_agg_error.shape[0]
print("El porcentaje del total de dias que hay error sobre el 5% de forma agregada es: {0}".format(porcentaje_dias_agg))
print("La cantidad de registros que hay son: {0}".format(df_agg_error.shape[0]))


# COMMAND ----------

## Error por cada persona y el que registra el mayor error
ruts = df_ind.nunique()
print("Numero de ruts de BP en Databricks: {0}".format(ruts)) ## contar rut unicos

# COMMAND ----------

# assuming df_ind is your DataFrame
client_grouped = df_ind[['Td_RUT','Error_porcentual', 'Check_Error']].groupby('Td_RUT').agg({'Check_Error':'sum', 'Error_porcentual': 'mean'}).reset_index()  ## mediana en vez del error promedio, por outliers
client_grouped.head(10)

# COMMAND ----------

