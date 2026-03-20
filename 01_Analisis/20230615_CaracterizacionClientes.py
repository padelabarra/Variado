# Databricks notebook source
import pandas as pd
import teradatasql
import seaborn as sns

## consulta en teradata que extra los clientes por segmento
query = '''
        select 
          rut.anomes_ref 	as Ano_mes
          ,rut.banca 		as Codigo_banca
          ,rut.sub_banca	as Codigo_sub_banca
          ,rut.segmento 	as Segmento 
          ,rut.tipo_cliente 			as Tipo
          ,asig.Tc_segmento_midas 	as Segmento_midas -- no traerlo
          ,COUNT(DISTINCT rut.rut) 	as Cantidad_clientes
          ,SUM(rut.monto_ffmm)		as Monto_ffmm
          ,SUM(rut.monto_dap)			as Monto_dap
          ,SUM(rut.monto_acc)			as Monto_acc
          ,SUM(rut.aum_bci)			as AuM
        from ai_rutero_integrado_inv_hist rut
        left join T_AI_CONTROL_def asig
          on asig.Te_cli_rut = rut.rut 
        group by 
          rut.anomes_ref
          ,rut.banca
          ,rut.sub_banca
          ,rut.segmento
          ,rut.tipo_cliente
          ,asig.Tc_segmento_midas 
        '''

## conexión a Base de datos
user = 'pdelabo'
password = 'Bci3094,'

## Usando Pandas y teradatasql para extraer la data
with teradatasql.connect(host='teraprod.bci.cl',
                         database='mkt_analytics_per_tb',
                         user=user, 
                         password=password, 
                         logmech='LDAP') as connect:
  df = pd.read_sql(query, connect)


# COMMAND ----------

df.head(5)

# COMMAND ----------

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Convertir año-mes en fecha
df['date'] = pd.to_datetime(df['Ano_mes'].astype(str), format='%Y%m')
df['date'] = df['date'].dt.strftime('%Y-%m-01')
df['date'] = pd.to_datetime(df['date'])

# Creando los valores agrupados para AuM
df_aum = df.groupby(df['date'])['AuM'].sum().reset_index()
df_midas = df.groupby(['Segmento_midas', 'date'])['AuM'].sum().reset_index()
df_Segmento = df.groupby(['Segmento', 'date'])['AuM'].sum().reset_index()
df_Codigo_sub_banca = df.groupby(['Codigo_sub_banca', 'date'])['AuM'].sum().reset_index()
df_Codigo_banca = df.groupby(['Codigo_banca', 'date'])['AuM'].sum().reset_index()
df_tipo = df.groupby(['Tipo', 'date'])['AuM'].sum().reset_index()

# Creando los valores agrupados para Cantidad_clientes
df_aum_cli = df.groupby(df['date'])['Cantidad_clientes'].sum().reset_index()
df_midas_cli = df.groupby(['Segmento_midas', 'date'])['Cantidad_clientes'].sum().reset_index()
df_Segmento_cli = df.groupby(['Segmento', 'date'])['Cantidad_clientes'].sum().reset_index()
df_Codigo_sub_banca_cli = df.groupby(['Codigo_sub_banca', 'date'])['Cantidad_clientes'].sum().reset_index()
df_Codigo_banca_cli = df.groupby(['Codigo_banca', 'date'])['Cantidad_clientes'].sum().reset_index()
df_tipo_cli = df.groupby(['Tipo', 'date'])['Cantidad_clientes'].sum().reset_index()

# Ploteando el AUM total de los clientes
sns.lineplot(data=df_aum, x='date', y='AuM')
plt.figure()
sns.lineplot(data=df_aum_cli, x='date', y='Cantidad_clientes')
plt.figure()

# COMMAND ----------

# MAGIC %md
# MAGIC ### ¿Por que se cae 400.000 clientes? que paso?
# MAGIC ### Al observar por segmento midas esto se condice con el aumento FULL Digital?
# MAGIC

# COMMAND ----------

sns.lineplot(data=df_midas, x='date', y='AuM', hue='Segmento_midas')
plt.figure()
sns.lineplot(data=df_Segmento, x='date', y='AuM', hue='Segmento')
plt.figure()
sns.lineplot(data=df_Codigo_sub_banca, x='date', y='AuM', hue='Codigo_sub_banca')
plt.figure()
sns.lineplot(data=df_Codigo_banca, x='date', y='AuM', hue='Codigo_banca')
plt.figure()
sns.lineplot(data=df_tipo, x='date', y='AuM', hue='Tipo')
plt.figure()

# COMMAND ----------

sns.lineplot(data=df_midas_cli, x='date', y='Cantidad_clientes', hue='Segmento_midas')
plt.figure()
sns.lineplot(data=df_Segmento_cli, x='date', y='Cantidad_clientes', hue='Segmento')
plt.figure()
sns.lineplot(data=df_Codigo_sub_banca_cli, x='date', y='Cantidad_clientes', hue='Codigo_sub_banca')
plt.figure()
sns.lineplot(data=df_Codigo_banca_cli, x='date', y='Cantidad_clientes', hue='Codigo_banca')
plt.figure()
sns.lineplot(data=df_tipo_cli, x='date', y='Cantidad_clientes', hue='Tipo')
plt.figure()

# COMMAND ----------

# MAGIC %md
# MAGIC ## CONCLUSIONES:
# MAGIC 1. Full Digital ha crecido de forma exponencial con la entrada de la pandemia
# MAGIC 2. Preguntar que es WSL en sub_banca?
# MAGIC 3. Que es PJ en tipo de producto?
# MAGIC 4. ¿Cual es el AuM promedio de cada partida?
# MAGIC

# COMMAND ----------



# COMMAND ----------

# MAGIC %pip install tensorflow

# COMMAND ----------

import pandas as pd
import teradatasql
import seaborn as sns

## consulta en teradata que extra los clientes por segmento
query = '''
        SELECT count(*)
FROM edw_semlay_vw.cli a
LEFT JOIN edw_semlay_vw.cli_atb b ON a.cli_cic = b.cli_cic
WHERE b.atb_bnc = 'PR'
        '''

## conexión a Base de datos
user = 'pdelabo'
password = 'Bci3094,'

## Usando Pandas y teradatasql para extraer la data
with teradatasql.connect(host='teraprod.bci.cl',
                         database='mkt_analytics_per_tb',
                         user=user, 
                         password=password, 
                         logmech='LDAP') as connect:
  df = pd.read_sql(query, connect)

# COMMAND ----------

print(df.head(10))
print(df.columns)