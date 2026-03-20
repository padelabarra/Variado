# Databricks notebook source
# MAGIC %md
# MAGIC ## Ejercicio de hacer seguimiento a las alertas que se desplegaron y no se atendieron
# MAGIC La logica es identificar que paso con los flujos monetarios de las alertas que se desplegaron, a nivel de cabecera/rut y entender que paso con aquellas no gestionadas
# MAGIC 1. Parto por recrear el funnel de CRM (finalmente no se uso y se hizo uso del Funnel directo desde CRM)
# MAGIC 2. Indentificar las alertas que no se gestionaron:
# MAGIC     1. Recrear la malla de seguimiento de flujo monetario: se realiza en SQL
# MAGIC     2. Calculo de la data
# MAGIC     3. Analisis

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0. Inicializacion

# COMMAND ----------



# COMMAND ----------

!pip install pandas
!pip install teradatasql
!pip install seaborn
!pip install numpy
!pip install matplotlib 

# COMMAND ----------

# DBTITLE 1,Inicializacion
## importando la data y creando la conexion
import pandas as pd
import teradatasql
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import datetime

## Usando Pandas y teradatasql para extraer la data
def query_to_df(query):
  with teradatasql.connect(host='teraprod.bci.cl',
                          database='DL_BP_BPriv',
                          user='pdelabo', 
                          password='3094Banco', 
                          logmech='LDAP') as connect:
    df = pd.read_sql(query, connect)
  connection.close()
  return df

def df_to_table(df, name):
  connection = teradatasql.connect(host='teraprod.bci.cl',
                                   database='DL_BP_BPriv',
                                   user='pdelabo', 
                                   password='3094Banco', 
                                   logmech='LDAP')
  df.to_sql(name, connection, index=False)
  connection.close()
  return 'table created'

def open_connection(query):
  df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", query) \
    .option("user", 'pdelabo') \
    .option("password", '3094Banco') \
    .option("numPartitions", 4) \
    .load()
  return df



# COMMAND ----------

## Consulta de Alertas historicas

date = '2023-05-01'
q_alertas = """
  select  
    * 
  from DL_BP_BPriv.I_AI_sistema_alerta_BP_hist 
  where If_fecha_ref > cast('{0}' as date) 
  order by Ie_periodo_ref, Ie_rut , If_fecha_ref;
  """

alertas = query_to_df(q_alertas.format(date))
alertas['Flag_alerta_analytics'] = np.where(alertas["Ie_op_alerta_clp"] > 200000000, 1, 0)
alertas.head(10)

# COMMAND ----------

## solo desplegamos los banqueros que nos interesan
banqueros_piloto = ('fblanco','aramori','fdeves','cbeth','rleiton','dsanchl','ebertel','vergara','fmorris')

# COMMAND ----------

# MAGIC %md
# MAGIC ### I. Ejercicio de Alertas Desplegadas y Winrate del proyecto
# MAGIC Calcular el winrate desde las alertas y desplegadas en el Funnel por parte de CRM
# MAGIC https://docs.google.com/spreadsheets/d/1wQJNUAcHd0UGLImk9QD88gOhT-VCFE_v2If8VXJmozM/edit#gid=1159171483

# COMMAND ----------

# MAGIC %md 
# MAGIC #### a. Lectura de los datos

# COMMAND ----------

## data de funnel de CRM
q4_funnel = """
  SELECT 
    * 
  FROM EDW_TEMPUSU.FUNNEL_ALERTAS_BP 
  where Flag_alerta_desplegado = 1
"""

df_funnel = query_to_df(q4_funnel)
df_funnel = df_funnel.dropna(subset = ['Id_rut'])
df_funnel.head()

# COMMAND ----------

## chequeando que cuadren los numeros
df_funnel_desplegado = df_funnel[df_funnel["Flag_alerta_desplegado"] == 1].groupby('Id_periodo_ref').agg({
                                                                            'Flag_alerta_analytics':'sum', 
                                                                            'Flag_alerta_desplegado':'sum', 
                                                                            'Flag_alerta_asignacion':'sum', 
                                                                            'Flag_vencida_sin_gestion':'sum',  
                                                                            'flag_alerta_gestionada': 'sum', 
                                                                            'Flag_alerta_convertida': 'sum', 
                                                                            'Flag_nuevo_inversionista': 'sum',})
df_funnel_desplegado.head()

# COMMAND ----------

## tablon de fuga de construcción propia
q5_fuga = """
  Select 
    Td_rut_cabecera,
    Tf_FECHA, 
    SUM(Td_INVERSION),  
    SUM(Td_RESCATE),
    SUM(Td_RESCATE_LAG1),
    SUM(Td_SALDO_VISTA),
    SUM(Td_SALDO_VISTA_MX),
    SUM(Td_CARGO_OTROS),
    SUM(Td_CARGO_CREDITOS),
    SUM(Td_CARGO_INV),
    SUM(Td_CARGO_TEF),
    SUM(Td_CARGO_MONEX),
    SUM(Td_ABONO_OTROS),
    SUM(Td_ABONO_CREDITOS),
    SUM(Td_ABONO_INV),
    SUM(Td_ABONO_TEF),
    SUM(Td_ABONO_MONEX),
    SUM(Td_TEF_S_EMP),
    SUM(Td_TEF_S_PER),
    SUM(Td_TEF_S_SIMISMO),
    SUM(Td_TEF_S_EEFF)
    from DL_BP_BPRIV.T_ai_tablon_fuga_diaria_evento_flujo_event
    group by Td_rut_cabecera, Tf_FECHA
"""

df_fuga = query_to_df(q5_fuga)
df_fuga.head()

# COMMAND ----------

df_fuga[(df_fuga['Td_rut_cabecera'] == 10301924) & (df_fuga['Tf_FECHA'] >= pd.to_datetime("2023-06-20"))].display()

# COMMAND ----------

## merge de los datos y filtro por banquero
alertas_banquero = alertas[alertas['Ic_banquero'].isin(banqueros_piloto)]
data_alertas = alertas_banquero.merge(df_funnel, how = 'inner', left_on = ['Ie_rut', 'If_fecha_ref'], 
                             right_on = ['Id_rut', 'If_fecha_ref'])
data_alertas.head()

# COMMAND ----------

print("Numero de alertas: {0}".format(len(data_alertas)))
print("Numero de cabeceras en alertas: {0}".format(data_alertas['Ie_rut'].nunique()))
print("Numero de cabeceras en fuga: {0}".format(df_fuga['Td_rut_cabecera'].nunique()))

# COMMAND ----------

# MAGIC %md 
# MAGIC #### b. Calculo

# COMMAND ----------

delta_days = 15 ##  supuesto igual a retail
data_alertas['start_date'] = data_alertas['If_fecha_ref']
data_alertas['end_date'] = data_alertas['If_fecha_ref'] + pd.DateOffset(days = 15)
df_merged = pd.merge(data_alertas, df_fuga, how= 'left', left_on = 'Ie_rut', right_on = 'Td_rut_cabecera')
df_merged.head()

# COMMAND ----------

print("Numero de cabeceras en merged: {0}".format(df_merged['Td_rut_cabecera'].nunique()))
# Drop duplicates considering only the selected columns
df_dropped_duplicates = df_merged.loc[(df_merged[['If_fecha_ref', 'Ie_rut', 'Ie_op_alerta_clp']].drop_duplicates(keep='last')).index]
print("Numero de alertas en merged: {0}".format(df_dropped_duplicates.shape[0]))
df_funnel_desplegado.head()

# COMMAND ----------

## chequear al cabecera que no esta
rut_alertas = data_alertas['Ie_rut'].values.tolist()
rut_fuga = df_fuga['Td_rut_cabecera'].values.tolist()
rut_alertas_int = [int(member) for member in rut_alertas]

rut_fuga_int = [int(member) for member in rut_fuga]

pendiente = list()
for i in rut_alertas_int:
  if i not in rut_fuga_int:
    pendiente.append(['Pendiente en Fuga', i])
print(pendiente)

# COMMAND ----------

df_merged = df_merged[(df_merged['Tf_FECHA']>= df_merged['start_date']) & (df_merged['Tf_FECHA']<= df_merged['end_date'])]

# COMMAND ----------

df_analisis_v0 = df_merged[['Ic_banquero', 'Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp',	'Id_score_alerta_x',	'start_date', 'end_date', 'Tf_FECHA', 'Flag_alerta_analytics_x','Flag_alerta_desplegado',	'Flag_alerta_asignacion',	'Flag_vencida_sin_gestion',	'flag_alerta_gestionada',	'Flag_alerta_convertida',	'Flag_nuevo_inversionista',	'Td_CARGO_OTROS',	'Td_CARGO_CREDITOS', 'Td_CARGO_TEF', 'Td_CARGO_INV','Td_CARGO_MONEX', 	'Td_INVERSION', 'Td_RESCATE', 'Td_ABONO_INV']]
df_analisis_v0 = df_analisis_v0.sort_values(by = ['Ic_banquero', 'Td_rut_cabecera','If_fecha_ref', 'Tf_FECHA'])
df_analisis_v0.head()

# COMMAND ----------

print("Numero de alertas: {0}".format(len(df_analisis)))
print(15*69) ## correspondiente a 32 alertas y m15 dias 

# COMMAND ----------

## creamos el acumulado de los flujos para ir restando a la pila
df_analisis = df_analisis_v0
df_analisis['Td_CARGO_TEF_acc'] = df_analisis.groupby(['Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp'])['Td_CARGO_TEF'].cumsum()
df_analisis['Td_CARGO_OTROS_acc'] = df_analisis.groupby(['Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp'])['Td_CARGO_OTROS'].cumsum()
df_analisis['Td_CARGO_CREDITOS_acc'] = df_analisis.groupby(['Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp'])['Td_CARGO_CREDITOS'].cumsum()
df_analisis['Td_CARGO_MONEX_acc'] = df_analisis.groupby(['Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp'])['Td_CARGO_MONEX'].cumsum()
df_analisis['Td_CARGO_INV_acc'] = df_analisis.groupby(['Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp'])['Td_CARGO_INV'].cumsum()
df_analisis['Td_INVERSION_acc'] = df_analisis.groupby(['Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp'])['Td_INVERSION'].cumsum()
df_analisis['Td_RESCATE_acc'] = df_analisis.groupby(['Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp'])['Td_RESCATE'].cumsum()
df_analisis['Td_ABONO_INV_acc'] = df_analisis.groupby(['Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp'])['Td_ABONO_INV'].cumsum()

# COMMAND ----------

df_analisis['Remanente'] = df_analisis['Ie_op_alerta_clp'] + (df_analisis['Td_CARGO_TEF_acc'] 
                                                                                + df_analisis['Td_CARGO_OTROS_acc'] 
                                                                                + df_analisis['Td_CARGO_INV_acc'] 
                                                                                + df_analisis['Td_CARGO_CREDITOS_acc'] 
                                                                                + df_analisis['Td_CARGO_MONEX_acc']
                                                                                - df_analisis['Td_INVERSION_acc'])


# COMMAND ----------

df_analisis['Remanente'] = df_analisis['Ie_op_alerta_clp']    + df_analisis['Td_RESCATE_acc'] + df_analisis['Td_ABONO_INV_acc'] - df_analisis['Td_INVERSION_acc'] + (df_analisis['Td_CARGO_TEF_acc'] 
+ df_analisis['Td_CARGO_OTROS_acc'] 
+ df_analisis['Td_CARGO_INV_acc'] 
+ df_analisis['Td_CARGO_MONEX_acc']
+ df_analisis['Td_CARGO_CREDITOS_acc'])

# COMMAND ----------

## Creamos los filtros para devolver el dia que cambia de operacion o que se llega a una pila menor a 0
df_analisis_v1 = df_analisis
df_analisis_v1['Filtro01'] = np.where(df_analisis['Remanente'] < 0, False, True) ## condicion 1 que el monto remanente sea menor a 0
df_analisis_v1['Filtro02'] = df_analisis['If_fecha_ref'] == df_analisis['If_fecha_ref'].shift(-1) ## que cambie de alerta
df_analisis_v1['Filtro'] = np.where((df_analisis['Filtro01'] == False) | (df_analisis['Filtro02'] == False), 1, 0)

# COMMAND ----------

## Recuperamos el dia anterior a cuando se filtra
df_analisis_v2 = df_analisis_v1
df_analisis_v2['Tf_FECHA'] = pd.to_datetime(df_analisis['Tf_FECHA'])
df_analisis_v2['If_fecha_ref'] = pd.to_datetime(df_analisis['If_fecha_ref'])
df_analisis_v2['Tf_fecha_time'] = (df_analisis['Tf_FECHA'] - pd.Timestamp("1970-01-01")) // pd.Timedelta('1s')

filtro_1_shifted = df_analisis_v2[df_analisis_v2['Filtro'] == 1].groupby(['Ic_banquero', 'Td_rut_cabecera', 'If_fecha_ref', 'Ie_op_alerta_clp'])['Tf_fecha_time'].idxmin()
df_prepared = df_analisis_v2.loc[filtro_1_shifted]
df_prepared.head()

# COMMAND ----------

df_prepared[df_prepared['Td_rut_cabecera'] == 10301924].display()

# COMMAND ----------

print("Numero de alertas: {0}".format(len(df_prepared)))

# COMMAND ----------

df_final = df_prepared[['Ic_banquero',	'Td_rut_cabecera',	'If_fecha_ref','end_date', 'Tf_FECHA',	'Ie_op_alerta_clp',	'Id_score_alerta_x',	'Flag_alerta_desplegado',	'Flag_alerta_asignacion', 'Flag_vencida_sin_gestion', 'flag_alerta_gestionada', 	'Flag_alerta_convertida', 	'Flag_nuevo_inversionista', 'Td_CARGO_OTROS_acc',	'Td_CARGO_CREDITOS_acc',	'Td_CARGO_TEF_acc', 'Td_CARGO_INV_acc', 'Td_INVERSION_acc', 'Td_ABONO_INV_acc', 'Td_RESCATE_acc', 'Remanente']]
df_final['Td_CARGO_TEF_por'] = abs(df_final['Td_CARGO_TEF_acc'] / df_final['Ie_op_alerta_clp'])
df_final['Td_CARGO_OTROS_por'] = abs(df_final['Td_CARGO_OTROS_acc'] / df_final['Ie_op_alerta_clp'])
df_final['Td_CARGO_CREDITOS_por'] = abs(df_final['Td_CARGO_CREDITOS_acc'] / df_final['Ie_op_alerta_clp'])
df_final['Td_CARGO_INV_por'] = abs(df_final['Td_INVERSION_acc'] - df_final['Td_CARGO_INV_acc']) / df_final['Ie_op_alerta_clp']
df_final['Dias'] = pd.to_timedelta(df_final['Tf_FECHA'] - df_final['If_fecha_ref']).dt.days
df_final.display()

# COMMAND ----------

df_final[df_final['Td_rut_cabecera'] == 10301924].display()

# COMMAND ----------

df_final[df_final['Td_rut_cabecera'] == 13831084].display()

# COMMAND ----------

print("Numero de alertas: {0}".format(len(df_final)))
print("Numero de alertas: {0}".format(len(data_alertas)))
## existe una duplicada

# COMMAND ----------

# MAGIC %md 
# MAGIC #### c. Analisis

# COMMAND ----------

distinct_alertas = df_final[['Ic_banquero',	'Td_rut_cabecera','Id_score_alerta_x', 
                             'Ie_op_alerta_clp', 'If_fecha_ref']].drop_duplicates().shape[0]
cabeceras = df_final[['Td_rut_cabecera']].nunique()
banqueros = df_final[['Ic_banquero']].nunique()
print("Registros segun dias : {0}".format(distinct_alertas))
print("Registros distintos correspondientes a : {0}".format(distinct_alertas))
print("\nRegistros correspondientes a :\ncabeceras: {0} \nbanqueros: {1}".format(cabeceras[0], banqueros[0]))

# COMMAND ----------

## Graficos por banquero
df_plot = df_final
sns.boxplot(data=df_plot, x='Ic_banquero', y='Ie_op_alerta_clp')
plt.figure()
sns.boxplot(data=df_plot, x='Ic_banquero', y='Id_score_alerta_x')
plt.figure()
sns.boxplot(data=df_plot, x='Ic_banquero', y='Dias')
plt.figure()


# COMMAND ----------

# MAGIC %md
# MAGIC #### d. Preguntas a Responder:
# MAGIC 1. Tiempo en que se consume: promedio, por banquero y gestionado/no gestionado
# MAGIC 2. En que se consumen: cargos, inversiones, que tipo de cargos?, donde se inviertieron?
# MAGIC 3. Distribución de montos a nivel agregado
# MAGIC 4. Como es el win-rate de las gestionadas: cual es la tasa de conversión de una gestión con respecto a la tasa natural
# MAGIC 5. Cuanto se gestiona por banquero

# COMMAND ----------

## Graficos por cabecera
sns.countplot(data=df_plot, x='Dias')
plt.figure()
sum_flags = df_plot[['Flag_alerta_asignacion',	'Flag_vencida_sin_gestion',	'flag_alerta_gestionada',	'Flag_alerta_convertida',	'Flag_nuevo_inversionista']].sum(axis=0)
print(sum_flags)

# COMMAND ----------

df_asignado = df_plot[df_plot['Flag_alerta_asignacion'] == 1]
sns.countplot(data=df_asignado, x='Dias')
plt.title('Flag_alerta_asignacion')
plt.figure()
df_vencido = df_plot[df_plot['Flag_vencida_sin_gestion'] == 1]
sns.countplot(data=df_vencido, x='Dias')
plt.title('Flag_vencida_sin_gestion')
plt.figure()
df_gestionado = df_plot[df_plot['flag_alerta_gestionada'] == 1]
sns.countplot(data=df_gestionado, x='Dias')
plt.title('flag_alerta_gestionada')
plt.figure()
df_convertido = df_plot[df_plot['Flag_alerta_convertida'] == 1]
sns.countplot(data=df_convertido, x='Dias')
plt.title('Flag_alerta_convertida')
plt.figure()
df_nuevo_inv = df_plot[df_plot['Flag_nuevo_inversionista'] == 1]
sns.countplot(data=df_nuevo_inv, x='Dias')
plt.title('Flag_nuevo_inversionista')
plt.figure()

# COMMAND ----------

## tabla para porcentajes
df_final.display()

# COMMAND ----------

q4_movimientos_inversiones = """
select * from DL_BP_BPriv.T_ai_eventos_inv_agg_fuga
"""
mov_inversiones = query_to_df(q4_movimientos_inversiones)
mov_inversiones.head()

q5_movimientos_cuentas_corrientes = """
select * from DL_BP_BPriv.T_ai_tablon_trans_cct_flujo
"""
mov_ctas_corrientes = query_to_df(q5_movimientos_cuentas_corrientes)
mov_ctas_corrientes.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ### II. Alertas 2022
# MAGIC Calcular el winrate natural de recaptación a nivel de ejecutivo y cliente para 2022 de las alertas y compararlo con lo de Sebastian Chace:
# MAGIC a. Sebastian: https://docs.google.com/spreadsheets/d/10aFzYMN61m09K_m9J8WX7KPQ81ULH82D9Eali8RF3Ls/edit#gid=0
# MAGIC b. Pedro:
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #### 1. Lectura de los datos

# COMMAND ----------

q_fuga = """
    SELECT 
      *
    from DL_BP_BPriv.T_ai_tablon_fuga_diaria_evento_flujo_event
"""

df_fuga = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_fuga) \
    .option("user", 'pdelabo') \
    .option("password", '3094Banco') \
    .option("numPartitions", 4) \
    .load()
df_fuga.createOrReplaceTempView("pdlb_ALERTA_BP_fuga")

# COMMAND ----------

q_cabeceras = """
  select 
    * 
  from DL_BP_BPriv.AI_CABECERAS_BP_HIST acb 
  where periodo_ref = 202212
"""

df_fuga = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", q_cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", '3094Banco') \
    .option("numPartitions", 4) \
    .load()
df_fuga.createOrReplaceTempView("pdlb_ALERTA_BP_cabeceras")

# COMMAND ----------

# MAGIC %sql 
# MAGIC use analytics_inversiones;
# MAGIC --drop table t_pdlb_tablon_fuga_diaria ;
# MAGIC create table t_pdlb_tablon_fuga_diaria as (select * from pdlb_ALERTA_BP_fuga);
# MAGIC select * from analytics_inversiones.t_pdlb_tablon_fuga_diaria where abs(Td_CARGO_INV) > 0  limit 10;

# COMMAND ----------

# MAGIC %md
# MAGIC #### 2. Lectura de los datos

# COMMAND ----------

# MAGIC %sql 
# MAGIC drop table analytics_inversiones.t_pdlb_tablon_fuga_diaria_sum;
# MAGIC create table analytics_inversiones.t_pdlb_tablon_fuga_diaria_sum as (
# MAGIC select 
# MAGIC    COALESCE(fuga.Td_rut_cabecera, fuga.Td_RUT) as Td_rut_cabecera,
# MAGIC    fuga.Td_RUT,
# MAGIC    fuga.Tf_FECHA,
# MAGIC    fuga.Td_SALDO_VISTA + fuga.Td_SALDO_VISTA_MX as Td_Saldo,
# MAGIC    fuga.Td_CARGO_CREDITOS + fuga.Td_CARGO_MONEX + fuga.Td_CARGO_TEF + fuga.Td_CARGO_OTROS as Td_Cargos,
# MAGIC    fuga.Td_ABONO_CREDITOS + fuga.Td_ABONO_MONEX + fuga.Td_ABONO_TEF + fuga.Td_ABONO_OTROS as Td_Abono,
# MAGIC    fuga.Td_CARGO_INV    as Td_Inversion,
# MAGIC    fuga.Td_ABONO_INV    as Td_Rescate
# MAGIC from analytics_inversiones.t_pdlb_tablon_fuga_diaria fuga
# MAGIC order by    
# MAGIC   fuga.Td_rut_cabecera,
# MAGIC   fuga.Td_RUT,
# MAGIC   fuga.Tf_FECHA);
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_tablon_fuga_diaria_sum where abs(Td_Inversion) > 0  limit 10;

# COMMAND ----------

# MAGIC %sql 
# MAGIC use analytics_inversiones;
# MAGIC
# MAGIC drop table analytics_inversiones.t_pdlb_tablon_fuga_cabecera;
# MAGIC create table analytics_inversiones.t_pdlb_tablon_fuga_cabecera as(
# MAGIC select 
# MAGIC    fuga.Td_rut_cabecera,
# MAGIC    fuga.Tf_FECHA,
# MAGIC    SUM(fuga.Td_Saldo)   as Saldo_Consolidado,
# MAGIC    SUM(fuga.Td_Cargos)  as Cargos,
# MAGIC    SUM(fuga.Td_Abono)   as Abonos, 
# MAGIC    SUM(fuga.Td_Inversion) as Inversion,
# MAGIC    SUM(fuga.Td_Rescate)   as Rescates
# MAGIC from analytics_inversiones.t_pdlb_tablon_fuga_diaria_sum fuga
# MAGIC group by fuga.Td_rut_cabecera, fuga.Tf_FECHA
# MAGIC order by    
# MAGIC   fuga.Td_rut_cabecera,
# MAGIC    fuga.Tf_FECHA);

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC select 
# MAGIC   *
# MAGIC from analytics_inversiones.t_pdlb_tablon_fuga_cabecera
# MAGIC where abs(Cargos) > 0
# MAGIC limit 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC
# MAGIC drop table analytics_inversiones.t_pdlb_saldo_prev;
# MAGIC create table t_pdlb_saldo_prev as(
# MAGIC Select 
# MAGIC   cabecera.Td_rut_cabecera    as Rut_Cabecera,
# MAGIC   cabecera.Tf_FECHA           as Fecha,
# MAGIC   cabecera.Saldo_Consolidado  as Saldo_Consolidado,
# MAGIC   LAG(cabecera.Saldo_Consolidado, 1, 0) over (partition by cabecera.td_rut_cabecera order by tf_fecha) as Saldo_Previo
# MAGIC from analytics_inversiones.t_pdlb_tablon_fuga_cabecera cabecera);
# MAGIC select * from t_pdlb_saldo_prev limit 10;
# MAGIC
# MAGIC

# COMMAND ----------

df_cabeceras_aum = spark.sql("""
select
  saldos.Rut_Cabecera,
  saldos.Fecha,
  saldos.Saldo_Consolidado,
  saldos.Saldo_Previo,
  saldos.Saldo_Consolidado - saldos.Saldo_Previo as Oportunidad,
  SUM(fuga.Abonos)    as Monto_Abonos,
  SUM(fuga.Cargos)    as Monto_Cargos,
  SUM(fuga.Inversion) as Monto_Inversion,
  SUM(fuga.Rescates)  as Monto_Rescate,
  saldos.Saldo_Consolidado - saldos.Saldo_Previo + SUM(fuga.Cargos) + SUM(fuga.Abonos) + SUM(fuga.Rescates) + SUM(fuga.Inversion) as Remanente
from analytics_inversiones.t_pdlb_saldo_prev saldos
left join analytics_inversiones.t_pdlb_tablon_fuga_cabecera fuga
  on fuga.Td_rut_cabecera = saldos.Rut_Cabecera
  and fuga.Tf_FECHA between dateadd(day, 1, saldos.Fecha) and dateadd(day, 16, saldos.Fecha)
where (saldos.Saldo_Consolidado - saldos.Saldo_Previo) > 200000000
group by   
  saldos.Rut_Cabecera,
  saldos.Fecha,
  saldos.Saldo_Consolidado,
  saldos.Saldo_Previo""")
df_cabeceras_aum.createOrReplaceTempView("pdlb_ALERTA_BP_Saldos_2022_200mclp")

df_cabeceras_aum_50 = spark.sql("""
select
  saldos.Rut_Cabecera,
  saldos.Fecha,
  saldos.Saldo_Consolidado,
  saldos.Saldo_Previo,
  saldos.Saldo_Consolidado - saldos.Saldo_Previo as Oportunidad,
  SUM(fuga.Abonos)    as Monto_Abonos,
  SUM(fuga.Cargos)    as Monto_Cargos,
  SUM(fuga.Inversion) as Monto_Inversion,
  SUM(fuga.Rescates)  as Monto_Rescate,
  saldos.Saldo_Consolidado - saldos.Saldo_Previo + SUM(fuga.Cargos) + SUM(fuga.Abonos) + SUM(fuga.Rescates) - SUM(fuga.Inversion) as Remanente
from analytics_inversiones.t_pdlb_saldo_prev saldos
left join analytics_inversiones.t_pdlb_tablon_fuga_cabecera fuga
  on fuga.Td_rut_cabecera = saldos.Rut_Cabecera
  and fuga.Tf_FECHA between dateadd(day, 1, saldos.Fecha) and dateadd(day, 16, saldos.Fecha)
where (saldos.Saldo_Consolidado - saldos.Saldo_Previo) > 50000000
group by   
  saldos.Rut_Cabecera,
  saldos.Fecha,
  saldos.Saldo_Consolidado,
  saldos.Saldo_Previo""")
df_cabeceras_aum_50.createOrReplaceTempView("pdlb_ALERTA_BP_Saldos_2022_50mclp")


# COMMAND ----------


df_cabeceras_fuga_winrate = spark.sql("""
SELECT
  alerta.Rut_Cabecera,
  alerta.Fecha,
  alerta.Saldo_Consolidado,
  alerta.Saldo_Previo,
  alerta.Oportunidad,
  alerta.remanente,
  CASE WHEN 0 > Remanente THEN alerta.Oportunidad 
           ELSE CASE WHEN Remanente < alerta.Oportunidad THEN alerta.Oportunidad - Remanente  ELSE 0 END 
  END   as Monto_Invertido
FROM pdlb_ALERTA_BP_Saldos_2022_200mclp alerta
""")
df_cabeceras_fuga_winrate.createOrReplaceTempView("pdlb_ALERTA_BP_Saldos_2022_200mclp_v1")

df_cabeceras_fuga_winrate_v2 = spark.sql("""
SELECT
  alerta.Rut_Cabecera,
  alerta.Fecha,
  alerta.Saldo_Consolidado,
  alerta.Saldo_Previo,
  alerta.Oportunidad,
  alerta.remanente,
  CASE WHEN 0 > Remanente THEN alerta.Oportunidad 
           ELSE CASE WHEN Remanente < alerta.Oportunidad THEN alerta.Oportunidad - Remanente  ELSE 0 END 
  END   as Monto_Invertido
FROM pdlb_ALERTA_BP_Saldos_2022_50mclp alerta
""")
df_cabeceras_fuga_winrate_v2.createOrReplaceTempView("pdlb_ALERTA_BP_Saldos_2022_50mclp_v1")

# COMMAND ----------

# MAGIC %sql
# MAGIC create
# MAGIC or replace temporary view pdlb_ALERTA_BP_Saldos_2022_50mclp_v2 as 
# MAGIC SELECT
# MAGIC   alerta.Rut_Cabecera,
# MAGIC   alerta.Fecha,
# MAGIC   alerta.Saldo_Consolidado,
# MAGIC   alerta.Saldo_Previo,
# MAGIC   alerta.Oportunidad,
# MAGIC   alerta.remanente,
# MAGIC   CASE WHEN 0 > Remanente THEN alerta.Oportunidad 
# MAGIC            ELSE CASE WHEN Remanente < alerta.Oportunidad THEN alerta.Oportunidad - Remanente  ELSE 0 END 
# MAGIC   END   as Monto_Invertido
# MAGIC FROM pdlb_ALERTA_BP_Saldos_2022_50mclp_v1 alerta;
# MAGIC
# MAGIC create
# MAGIC or replace temporary view pdlb_ALERTA_BP_Saldos_2022_200mclp_v2 as 
# MAGIC SELECT
# MAGIC   alerta.Rut_Cabecera,
# MAGIC   alerta.Fecha,
# MAGIC   alerta.Saldo_Consolidado,
# MAGIC   alerta.Saldo_Previo,
# MAGIC   alerta.Oportunidad,
# MAGIC   alerta.remanente,
# MAGIC   CASE WHEN 0 > Remanente THEN alerta.Oportunidad 
# MAGIC            ELSE CASE WHEN Remanente < alerta.Oportunidad THEN alerta.Oportunidad - Remanente  ELSE 0 END 
# MAGIC   END   as Monto_Invertido
# MAGIC FROM pdlb_ALERTA_BP_Saldos_2022_200mclp_v1 alerta;
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Winrate

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Monto

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 200 MCLP
# MAGIC select
# MAGIC   cabeceras.gerente,
# MAGIC   cabeceras.segmento,
# MAGIC   COUNT(DISTINCT winrate.rut_cabecera, winrate.fecha, winrate.oportunidad) as Nro_Alertas,
# MAGIC   COUNT(DISTINCT winrate.rut_cabecera) as Nro_Clientes,
# MAGIC   SUM(winrate.Oportunidad)      as Oportunidad,
# MAGIC   SUM(winrate.Monto_Invertido)  as Inversion,
# MAGIC   SUM(winrate.Monto_Invertido) / SUM(winrate.Oportunidad) as Winrate_Monto_200MCLP
# MAGIC from pdlb_ALERTA_BP_Saldos_2022_200mclp_v1 winrate
# MAGIC join pdlb_ALERTA_BP_cabeceras cabeceras
# MAGIC   on winrate.rut_cabecera = cabeceras.rut_cabecera
# MAGIC   and cabeceras.rut_cabecera is not null
# MAGIC where cabeceras.segmento is not null and winrate.rut_cabecera is not null
# MAGIC group by cabeceras.segmento, cabeceras.gerente
# MAGIC   ;

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 50 MCLP
# MAGIC select
# MAGIC   cabeceras.gerente,
# MAGIC   cabeceras.segmento,
# MAGIC   COUNT(DISTINCT winrate.rut_cabecera, winrate.fecha, winrate.oportunidad) as Nro_Alertas,
# MAGIC   COUNT(DISTINCT winrate.rut_cabecera) as Nro_Clientes,
# MAGIC   SUM(winrate.Oportunidad)      as Oportunidad,
# MAGIC   SUM(winrate.Monto_Invertido)  as Inversion,
# MAGIC   SUM(winrate.Monto_Invertido) / SUM(winrate.Oportunidad) as Winrate_Monto_50MCLP
# MAGIC from pdlb_ALERTA_BP_Saldos_2022_50mclp_v1 winrate
# MAGIC join pdlb_ALERTA_BP_cabeceras cabeceras
# MAGIC   on winrate.rut_cabecera = cabeceras.rut_cabecera
# MAGIC   and cabeceras.rut_cabecera is not null
# MAGIC where cabeceras.segmento is not null and winrate.rut_cabecera is not null
# MAGIC group by cabeceras.segmento, cabeceras.gerente
# MAGIC   ;

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Alertas

# COMMAND ----------

# MAGIC %sql
# MAGIC create
# MAGIC or replace temporary view pdlb_ALERTA_BP_Saldos_2022_200mclp_v2 as
# MAGIC select
# MAGIC   cabeceras.gerente,
# MAGIC   cabeceras.segmento,
# MAGIC   winrate.rut_cabecera, winrate.fecha, winrate.oportunidad 
# MAGIC from pdlb_ALERTA_BP_Saldos_2022_200mclp_v1 winrate
# MAGIC join pdlb_ALERTA_BP_cabeceras cabeceras
# MAGIC   on winrate.rut_cabecera = cabeceras.rut_cabecera
# MAGIC where monto_invertido > 0
# MAGIC
# MAGIC ;
# MAGIC create
# MAGIC or replace temporary view pdlb_ALERTA_BP_Saldos_2022_50mclp_v2 as
# MAGIC select
# MAGIC   cabeceras.gerente,
# MAGIC   cabeceras.segmento,
# MAGIC   winrate.rut_cabecera, winrate.fecha, winrate.oportunidad
# MAGIC from pdlb_ALERTA_BP_Saldos_2022_50mclp_v1 winrate
# MAGIC join pdlb_ALERTA_BP_cabeceras cabeceras
# MAGIC   on winrate.rut_cabecera = cabeceras.rut_cabecera
# MAGIC where monto_invertido > 0;

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   cabeceras.gerente,
# MAGIC   cabeceras.segmento,
# MAGIC   COUNT( DISTINCT winrate.rut_cabecera, winrate.fecha, winrate.oportunidad) as Numero_Alertas_Total,
# MAGIC   COUNT( DISTINCT v2.rut_cabecera, v2.fecha, v2.oportunidad) as Alertas_Convertidas
# MAGIC from pdlb_ALERTA_BP_Saldos_2022_200mclp_v1 winrate
# MAGIC join pdlb_ALERTA_BP_cabeceras cabeceras
# MAGIC   on winrate.rut_cabecera = cabeceras.rut_cabecera
# MAGIC left join pdlb_ALERTA_BP_Saldos_2022_200mclp_v2 v2
# MAGIC   on v2.gerente = cabeceras.gerente
# MAGIC   and v2.segmento = cabeceras.segmento
# MAGIC group by cabeceras.gerente,
# MAGIC   cabeceras.segmento;

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   cabeceras.gerente,
# MAGIC   cabeceras.segmento,
# MAGIC   COUNT( DISTINCT winrate.rut_cabecera, winrate.fecha, winrate.oportunidad) as Numero_Alertas_Total,
# MAGIC   COUNT( DISTINCT v2.rut_cabecera, v2.fecha, v2.oportunidad) as Alertas_Convertidas
# MAGIC from pdlb_ALERTA_BP_Saldos_2022_50mclp_v1 winrate
# MAGIC join pdlb_ALERTA_BP_cabeceras cabeceras
# MAGIC   on winrate.rut_cabecera = cabeceras.rut_cabecera
# MAGIC left join pdlb_ALERTA_BP_Saldos_2022_50mclp_v2 v2
# MAGIC   on v2.gerente = cabeceras.gerente
# MAGIC   and v2.segmento = cabeceras.segmento
# MAGIC group by cabeceras.gerente,
# MAGIC   cabeceras.segmento;