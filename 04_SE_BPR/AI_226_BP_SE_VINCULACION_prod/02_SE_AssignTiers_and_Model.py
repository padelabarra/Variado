# Databricks notebook source
# MAGIC %md
# MAGIC #Segmentación Estratégica BPR
# MAGIC Activo que toma el tablon de características a nivel household y con ello crea un **INR Potencial** para cada cliente dado su segmento. <br>
# MAGIC **Consideraciones:**<br>
# MAGIC 1. Clientes **sin segmento** se consideran como **afluentes**.
# MAGIC 2. Se generan tiers para cada variable por segmento **una única vez en el año**, y con ello se generaran los potenciales por variable para cada segmento.
# MAGIC 3. El modelo se usa para predecir un único **INR Potencial** (al igual que potenciales por variable) para cada año. Es una sola vez en el año, para no variar potenciales mes-a-mes y por ende hacer que la métrica de medición se auto-ajuste.
# MAGIC 4. Se entrena el modelo con data una ventana de 6 meses.
# MAGIC 5. El modelo se entrena con los clientes **principales**.
# MAGIC
# MAGIC **Este es el proceso que corresponde a asginar los tiers a los clientes en sus variables**
# MAGIC

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC # Librerias

# COMMAND ----------

!pip install teradataml

# COMMAND ----------

# MAGIC %md
# MAGIC ### Import

# COMMAND ----------

from pyspark.sql.types import DecimalType
from datetime import datetime, timedelta
from pyspark.sql.functions import col, when
import pandas as pd
#import pyspark.pandas as spd
import numpy as np
import statsmodels.api as sm
from datetime import datetime as dt
import teradataml as tdml
from teradataml import execute_sql

# COMMAND ----------

# MAGIC %md
# MAGIC # Funciones

# COMMAND ----------

# MAGIC %run ../MLOps/Custom_functions

# COMMAND ----------

# MAGIC %md
# MAGIC # Parámetros

# COMMAND ----------

# Parametro desde el Airflow
dbutils.widgets.removeAll()
dbutils.widgets.text("BD_BP", "")
dbutils.widgets.text("BD_TEMP_BP", "")
dbutils.widgets.text("DB_DATE", "")
dbutils.widgets.text("databricks_gld_db", "")

# COMMAND ----------

bd_analytics = dbutils.widgets.get("BD_BP").upper()
bd_temp_analytics = dbutils.widgets.get("BD_TEMP_BP").upper()
fecha_db = dbutils.widgets.get("DB_DATE").upper()
databricks_slv_db ="prd_slv_da_analytics_inversiones"
databricks_gld_db = "prd_gld_da_analytics_inversiones"

print(bd_analytics)
print(bd_temp_analytics)

# Periodo ref
if fecha_db != "":
    fecha = dt.strptime(fecha_db, '%Y-%m-%d')
    periodo_ref = int(fecha.strftime('%Y%m'))
print(fecha)
print(periodo_ref)
print(databricks_gld_db)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Validación

# COMMAND ----------

if(isEmptyParamV2(bd_analytics)) :
  raise Exception(f"Parámetro BD_BP")
if(isEmptyParamV2(bd_temp_analytics)) :
  raise Exception(f"Parámetro BD_TEMP_BP")
if(isEmptyParamV2(fecha_db)) :
  raise Exception(f"Parámetro DB_DATE")
if(isEmptyParamV2(databricks_gld_db)) :
  raise Exception(f"Parámetro databricks_gld_db")

# COMMAND ----------

# MAGIC %md
# MAGIC # Teradata

# COMMAND ----------

# MAGIC %md
# MAGIC ### Credenciales

# COMMAND ----------

user_td = dbutils.secrets.get('teradata_pro','user') 
pass_td = dbutils.secrets.get('teradata_pro','password')

# COMMAND ----------

# MAGIC %md
# MAGIC ### Conexión

# COMMAND ----------

teradata = tdml.create_context(host = "teraprod.bci.cl", username=user_td, password = pass_td)

# COMMAND ----------

# MAGIC %md
# MAGIC # Proceso

# COMMAND ----------

# MAGIC %md
# MAGIC ### Funciones customizadas

# COMMAND ----------

def asignar_tier(row, col_tier, df_tiers):
  """
  Funcion para asignar tiers a los datos
  """
  tiers_col = df_tiers[(df_tiers['Ic_variable'] == col_tier) & (df_tiers['Ic_segmento'] == row['Ic_segmento'])]
  for (index, tier_row) in tiers_col.sort_values(by='Id_max_val').iterrows():
      if (row[col_tier] <= 0):
          return 0
      elif (row[col_tier] > tier_row['Id_min_val']) and (row[col_tier] <= tier_row['Id_max_val']):
          return tier_row['Ie_tier']
  return 5

def one_level(valor):
    """
    Funcion para subir el tier en un nivel
    """
    if valor < 5:
        return valor + 1
    else:
        return 5

def max_tier(valor):
    """
    Llevar al maximo el tier cada variable
    """
    return 5

def adjust_principalidad(df):
    """
    Funcion para ajustar el valor de la columna 'Principalidad' en caso que no sea principal
    """
    df['Ie_principalidad'] = df['Ie_principalidad'].apply(lambda valor: 1 if valor == 0 else valor)
    return df

def power_of_ten(x):
    """
    Elevar a la 10 la variable
    """
    return 10**x

def dummificator(df, dummy_columns, drop_first=True):
    """
    Funcion para dummificar variables categoricas
    """
    df_dummy = df.copy()
    for i in df_dummy.columns:
        if i in dummy_columns:
            dummy = pd.get_dummies(df_dummy[i], prefix= i + '_categoria_', drop_first=drop_first)
            df_dummy = pd.concat([df_dummy, dummy], axis=1)
    return df_dummy

def convert_to_tier(df, bins_variables, grouped_columns, tier_columns, label_bins):
    """
    Convierte las variables de "tier_columns" de un dataframe a tiers acorde a la agrupacion dada por "grouped_columns", con cortes equivalentes a "bins_variables"
    """
    df_copy = df.copy()
    for col in tier_columns:
        df_non_zero = df_copy.loc[df_copy[col] > 0]
        df_copy[f'Tier_{col}'] = df_non_zero.groupby(grouped_columns)[col].transform(
                                      lambda x: pd.qcut(
                                                        x.rank(method='first')/len(df_non_zero)*100, 
                                                        bins_variables, 
                                                        labels=label_bins, duplicates='drop'
                                                        )
                                      )
        df_copy[f'Tier_{col}'] = df_copy[f'Tier_{col}'].cat.add_categories([0]).fillna(0)
        
        # Actualiza el orden de las categorías usando la nueva lista
        new_categories = [0] + [i for i in df_copy[f'Tier_{col}'].cat.categories if i != 0]        
        df_copy[f'Tier_{col}'] = df_copy[f'Tier_{col}'].cat.set_categories(new_categories, ordered=True)
    return df_copy

# COMMAND ----------

# MAGIC %md
# MAGIC ### Entrenamiento

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Creando los Tiers por Variable y Periodo

# COMMAND ----------

# Clientes Principales para entrenar
dataframe_features = spark.sql(f"""
                SELECT 
                    * 
                FROM {databricks_gld_db}.I_AI_BPR_SE_VINCULACION_FEATURES_HIST 
                WHERE   1=1
                        and Ic_segmento <> 'SIN SEGMENTO'
                        and Id_cabecera is not null
                        and Ie_principalidad = 1
                        and Ie_periodo_ref < {fecha.year}*100+1 -- todo anterior a este año
               """)

# COMMAND ----------

print(dataframe_features.count())

# COMMAND ----------

# 5 tiers para cada variable acorde a las segmentaciones definidas
bins_variables = [0, .2, .4, .6, .8, 1] 
bins_labels = [1, 2, 3, 4, 5]

# COMMAND ----------

# Colapsando los segmentos FO
dataframe_features = dataframe_features.withColumn(
    "Ic_segmento",
    when(dataframe_features["Ic_segmento"] == "SFO", "FO")
    .when(dataframe_features["Ic_segmento"] == "MFO", "FO")
    .otherwise(dataframe_features["Ic_segmento"])
)

# COMMAND ----------

dataframe_pandas = dataframe_features.toPandas()

# COMMAND ----------

# Creando los tiers a nivel agregado
grouped_columns = ['Ie_periodo_ref', 'Ic_segmento']
tier_columns = ['Id_porc_pn', 'Id_deuda_sf_avg3m', 'Id_porc_sow', 'Id_aum_bci', 'Id_volumen_mesa_12m', 'Id_patrimonio', 'Ie_n_hh', 'Id_saldo_vista', 'Id_n_inter', 'Id_mto_trx_p_bci', 'Id_mto_trx_r_bci', 'Id_n_prod_fin']
df_transformed = convert_to_tier(dataframe_pandas, bins_variables, grouped_columns, tier_columns, bins_labels)

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Guardando cortes en tabla

# COMMAND ----------

# Estructura del output
cols_originales = [col for col in df_transformed.columns if not col.startswith('Tier_')]
df_tiers = pd.DataFrame(columns=['Ic_segmento', 'Ie_periodo_ref', 'Ic_variable', 'Ie_tier', 'Id_min_val', 'Id_max_val', 'Id_min'])

# Lista de variables que deben estar en potencia de 10
power_columns = ['Id_deuda_sf_avg3m', 'Id_aum_bci', 'Id_saldo_vista','Id_mto_trx_p_bci', 'Id_mto_trx_r_bci']

# Iteracion sobre los valores para ver los cortes
for col in df_transformed:
  for seg in df_transformed['Ic_segmento'].unique():
    for p in df_transformed['Ie_periodo_ref'].unique():
      col_tier = 'Tier_' + col
      df_aux = df_transformed[(df_transformed['Ic_segmento'] == seg) & (df_transformed['Ie_periodo_ref'] == p)]
      df_aux = df_transformed[(df_transformed['Ic_segmento'] == seg)]
      if col_tier in df_aux.columns:
        for tier in df_aux[col_tier].unique():
            min_val = df_aux.loc[df_aux[col_tier] == tier, col].min()
            max_val = df_aux.loc[df_aux[col_tier] == tier, col].max()
            max_all = df_aux[col].max()
            if col in power_columns:              
              df_tiers = df_tiers.append({
                  'Ic_segmento': seg,
                  'Ie_periodo_ref': p,
                  'Ic_variable': col,
                  'Ie_tier': tier, 
                  'Id_min_val': float(min_val), 
                  'Id_max_val': float(max_val),
                  'Id_min': 10**float(min_val)}, ignore_index=True)
            else:
              df_tiers = df_tiers.append({
                  'Ie_periodo_ref': p,
                  'Ic_segmento': seg,
                  'Ic_variable': col,
                  'Ie_tier': tier, 
                  'Id_min_val': float(min_val), 
                  'Id_max_val': float(max_val),
                  'Id_min': float(min_val)}, ignore_index=True)

# COMMAND ----------

df_tiers.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Entrenamiento
# MAGIC 1. El modelo se entrena con todos los clientes **principales** 
# MAGIC 2. Se usa toda la data de variables disponibles al cierre del año anterior al calculo

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Creacion del conjunto de entrenamiento

# COMMAND ----------

df_train = spark.sql(f"""SELECT 
                        * 
                      FROM {databricks_gld_db}.I_AI_BPR_SE_VINCULACION_FEATURES_HIST tablon
                      WHERE 1=1
                        -- eliminar a los datos negativos por Gasto en Riesgo
                        and ((Id_inr_12m < 0 and Id_mb_12m < 0) or (Id_inr_12m > 0 and Id_mb_12m > 0))

                        -- todos los datos hasta el fin de año anterior
                        and Ie_periodo_ref < {fecha.year}*100+1
                        
                        -- solo clientes principales
                        and Ie_principalidad = 1
                    """)

# COMMAND ----------

df_train = df_train.toPandas()

# COMMAND ----------

print(df_train.count())

# COMMAND ----------

# Colapsando los segmentos SFO y MFO
df_train.loc[df_train['Ic_segmento'] == 'SFO', 'Ic_segmento'] = 'FO'
df_train.loc[df_train['Ic_segmento'] == 'MFO', 'Ic_segmento'] = 'FO'

# Variables del modelo
tier_columns = ['Id_deuda_sf_avg3m', 'Id_porc_sow', 'Id_aum_bci','Ie_patrimonio', 'Ie_n_hh', 'Id_saldo_vista', 'Id_n_inter', 'Id_mto_trx_r_bci', 'Id_mto_trx_p_bci']

# Creando los tiers usando la segmentacion de principalidad
df_transformed = df_train.copy()
for col in tier_columns:
  df_transformed['Tier_' + col] = df_transformed.apply(lambda row: asignar_tier(row, col, df_tiers), axis=1)

# Dumificamos las variables
not_dummy_drop_first = ['Id_saldo_vista', 'Id_mto_trx_p_bci', 'Id_mto_trx_r_bci']
df_dummy = dummificator(df_transformed, ['Ic_segmento'] + ['Tier_'+ i for i in tier_columns if i not in not_dummy_drop_first])
df_dummy_train = dummificator(df_dummy, ['Tier_'+ i for i in not_dummy_drop_first], drop_first=False)
train_cols = [i for i in df_dummy_train if 'categoria' in i]

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Entrenamiento del Modelo

# COMMAND ----------

# Resumen del modelo a corroborar
y = np.abs(df_dummy_train['Id_inr_12m'])
x = df_dummy_train[train_cols]
x = sm.add_constant(x)
model = sm.OLS(y, x).fit()
print(model.summary())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Predicción

# COMMAND ----------

# MAGIC %md
# MAGIC ##### PO que entra al modelo

# COMMAND ----------

# Todos los clientes
df_test = spark.sql(f"""SELECT 
                        * 
                      FROM 
                        {databricks_gld_db}.I_AI_BPR_SE_VINCULACION_FEATURES_HIST
                      WHERE 1=1
                        and Ie_periodo_ref = {periodo_ref}
                        and Ie_principalidad is not null
                    """)

# COMMAND ----------

print(df_test.count())

# COMMAND ----------

df_test = df_test.toPandas()

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Feature Engineering

# COMMAND ----------

# Colapsando los segmentos FO, y si no tiene segmento considerarlo como AFLUENTE
df_test.loc[df_test['Ic_segmento'] == 'SFO', 'Ic_segmento'] = 'FO'
df_test.loc[df_test['Ic_segmento'] == 'MFO', 'Ic_segmento'] = 'FO'
df_test.loc[df_test['Ic_segmento'] == 'SIN SEGMENTO', 'Ic_segmento'] = 'AFLUENTE'

# Variables del modelo
tier_columns = ['Id_deuda_sf_avg3m', 'Id_porc_sow', 'Id_aum_bci','Ie_patrimonio', 'Ie_n_hh', 'Id_saldo_vista', 'Id_n_inter', 'Id_mto_trx_r_bci', 'Id_mto_trx_p_bci']

# Creando los tiers usando la segmentacion de principalidad
df_transformed_test = df_test.copy()
for col in tier_columns:
  df_transformed_test['Tier_' + col] = df_transformed_test.apply(lambda row: asignar_tier(row, col, df_tiers), axis=1)

var_accionables = ['Tier_Id_porc_sow', 'Tier_Id_aum_bci', 'Tier_Id_saldo_vista', 'Tier_Id_n_inter', 'Tier_Id_mto_trx_p_bci', 'Tier_Id_mto_trx_p_bci']

# Creando el DF que sube todo en 1 nivel y considera cortes de principal
df_transformed_one = df_transformed_test.copy() 
for i in df_transformed_one.columns:
  if i in var_accionables:
    df_transformed_one[i] = df_transformed_one[i].apply(one_level)

# Creando el DF que sube todo al 5
df_transformed_potential = df_transformed_test.copy() 
for i in df_transformed_potential.columns:
  if i in var_accionables:
    df_transformed_potential[i] = df_transformed_potential[i].apply(max_tier)

# COMMAND ----------

# Creando las dummy de las macro-categorias
df_dummy_test = df_transformed_test.copy()
df_dummy_test = dummificator(df_dummy_test, ['Ic_segmento', 'Ie_principalidad'] + ['Tier_'+ i for i in tier_columns])
df_dummy_one = dummificator(df_transformed_one, ['Ic_segmento', 'Ie_principalidad'])
df_dummy_one = dummificator(df_dummy_one, ['Tier_'+ i for i in tier_columns], drop_first=False)
df_dummy_potential = dummificator(df_transformed_potential, ['Ic_segmento', 'Ie_principalidad'])
df_dummy_potential = dummificator(df_dummy_potential, ['Tier_'+ i for i in tier_columns], drop_first=False)

def transformar_nombre_columna(nombre):
    partes_nombre = nombre.split('__')
    try:
        num = float(partes_nombre[-1])
        # Verificamos si el número es entero
        if num.is_integer():
            # Si es entero, transformamos a entero y reemplazamos en el nombre
            partes_nombre[-1] = str(int(num))
            return '__'.join(partes_nombre)
        else:
            return nombre
    except ValueError:
        return nombre

# Iteramos sobre las columnas y aplicamos la función de transformación
df_dummy_test.columns = [transformar_nombre_columna(col) for col in df_dummy_test.columns]
df_dummy_one.columns = [transformar_nombre_columna(col) for col in df_dummy_one.columns]
df_dummy_potential.columns = [transformar_nombre_columna(col) for col in df_dummy_potential.columns]

# Creando todas las columnas que estan en entrenamiento y no en las predcciones
for i in train_cols:
  if i not in df_dummy_one.columns:
    df_dummy_one[i] = 0
  if i not in df_dummy_test.columns:
    df_dummy_test[i] = 0
  if i not in df_dummy_potential.columns:
    df_dummy_potential[i] = 0

# COMMAND ----------

# test
y_test_model = np.abs(df_dummy_test['Id_inr_12m'])
x_test = df_dummy_test[train_cols]
x_test = sm.add_constant(x_test)

# potencial de un nivel 
x_one = df_dummy_one[train_cols]
x_one['const'] = 1

# potencial de 80%
x_potential = df_dummy_potential[train_cols] 
x_potential['const'] = 1

# predict 
y_pred_model = model.predict(x_test)
y_one_model = model.predict(x_one[[i for i in x_test.columns]])
y_potential_model = model.predict(x_potential[[i for i in x_test.columns]])

# COMMAND ----------

# MAGIC %md
# MAGIC ##### Factores de Corrección por Principalidad

# COMMAND ----------

output = df_dummy_test[[col for col in df_dummy_test.columns if 'categoria' not in col]].copy()
output['Ie_INR'] = power_of_ten(output['Id_inr_12m'])
grouped = output.groupby(['Ic_segmento', 'Ie_principalidad'])['Ie_INR'].median().reset_index()

# Separa los dos grupos por 'Principalidad'.
grouped_0 = grouped[grouped['Ie_principalidad'] == 0].set_index('Ic_segmento')
grouped_1 = grouped[grouped['Ie_principalidad'] == 1].set_index('Ic_segmento')

Factor_Correcion = grouped_1.div(grouped_0, fill_value=0).reset_index().rename(columns={'Ie_INR':'Ie_factor_inr_principalidad'})

# Se añade el Factor de Corrección a 'output'
output = pd.merge(output, pd.DataFrame(Factor_Correcion[['Ic_segmento','Ie_factor_inr_principalidad']]).reset_index().rename(columns={'Ie_INR':'Ie_factor_inr_principalidad'}), on='Ic_segmento', how='left')

# COMMAND ----------

# MAGIC %md
# MAGIC ##### INR dado por el modelo

# COMMAND ----------

output['Ie_inr_pred_log'] = y_pred_model
output['Ie_inr_potencial_log'] = y_potential_model
output['Ie_error_pred'] = output['Id_inr_12m'] - output['Ie_inr_pred_log']
output['Ie_INR'] = power_of_ten(output['Id_inr_12m'])
output['Ie_INR_pred'] = power_of_ten(output['Ie_inr_pred_log'])
output['Ie_INR_potencial'] =  np.where(output['Ie_principalidad'] == 0, power_of_ten(output['Ie_inr_potencial_log']) * output['Ie_factor_inr_principalidad'],power_of_ten(output['Ie_inr_potencial_log']))
output['Ie_INR_potencial_corregido'] = np.maximum(output['Ie_INR_potencial'], output['Ie_INR'])
output['Id_vinculacion'] = np.minimum(output['Ie_INR'] / output['Ie_INR_potencial_corregido'], 1)
output = output.drop('index', axis=1)

# COMMAND ----------

output = output.rename(columns={'Tier_Id_deuda_sf_avg3m': 'Id_tier_deuda_sf_avg3m'
                                , 'Tier_Id_porc_sow': 'Id_tier_porc_sow'
                                , 'Tier_Id_aum_bci': 'Id_tier_aum_bci'
                                , 'Tier_Ie_patrimonio': 'Ie_tier_patrimonio'
                                , 'Tier_Ie_n_hh': 'Ie_tier_n_hh'
                                , 'Tier_Id_saldo_vista': 'Id_tier_saldo_vista'
                                , 'Tier_Id_n_inter': 'Id_tier_n_inter'
                                , 'Tier_Id_mto_trx_r_bci': 'Id_tier_mto_trx_r_bci'
                                , 'Tier_Id_mto_trx_p_bci': 'Id_tier_mto_trx_p_bci'})


# COMMAND ----------

output.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Guardar Teradata y Delta

# COMMAND ----------

# MAGIC %md
# MAGIC ##### I_AI_BP_SE_TIERS_HIST

# COMMAND ----------

# Salida de los Tiers
max_periodo = max(df_tiers.Ie_periodo_ref)
df_tiers_td = df_tiers[(df_tiers["Ie_periodo_ref"] == max_periodo)]

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Delta

# COMMAND ----------

tabla_delta_tiers = f"{databricks_gld_db}.I_AI_BP_SE_TIERS_HIST"
print(tabla_delta_tiers)

# COMMAND ----------

df_tiers_pyspark = spark.createDataFrame(df_tiers_td)

# COMMAND ----------

replaceWhere = f"Ie_Periodo_Ref = '{max_periodo}'"
print(replaceWhere)

# COMMAND ----------

df_tiers_pyspark.write.mode("overwrite").option("replaceWhere", replaceWhere).option("overwriteSchema", "true").format("delta").saveAsTable(tabla_delta_tiers)

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Teradata

# COMMAND ----------

query_delete_teradata = f"""delete from {bd_temp_analytics}.I_AI_BP_SE_TIERS_HIST
where Ie_periodo_ref = {max_periodo};"""
print(query_delete_teradata)

# COMMAND ----------

execute_sql(query_delete_teradata)

# COMMAND ----------

# Teradatasql - copy_to_sql
tdml.copy_to_sql(df = df_tiers_td, table_name = 'I_AI_BP_SE_TIERS_HIST', schema_name = bd_temp_analytics,if_exists = 'append')

# COMMAND ----------

# MAGIC %md
# MAGIC ##### I_AI_BP_SE_OUTPUT_HIST

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Delta

# COMMAND ----------

tabla_delta_modelo = f"{databricks_gld_db}.I_AI_BP_SE_OUTPUT_HIST"
print(tabla_delta_tiers)

# COMMAND ----------

replaceWhere = f"Ie_Periodo_Ref = '{periodo_ref}'"
print(replaceWhere)

# COMMAND ----------

output_pyspark = spark.createDataFrame(output)

# COMMAND ----------

tabla_delta_output = f"{databricks_gld_db}.I_AI_BP_SE_OUTPUT_HIST"
print(tabla_delta_output)

# COMMAND ----------

# Delta
output_pyspark.write.mode("overwrite").option("replaceWhere", replaceWhere).option("overwriteSchema", "true").format("delta").saveAsTable(tabla_delta_output)

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW CREATE TABLE prd_gld_da_analytics_inversiones.i_ai_bp_se_output_hist

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Teradata

# COMMAND ----------

query_delete_teradata = f"""delete from {bd_temp_analytics}.I_AI_BP_SE_OUTPUT_HIST
where Ie_periodo_ref = {periodo_ref};"""
print(query_delete_teradata)

# COMMAND ----------

execute_sql(query_delete_teradata)

# COMMAND ----------

# Teradatasql - copy_to_sql
tdml.copy_to_sql(df = output, table_name = 'I_AI_BP_SE_OUTPUT_HIST', schema_name = bd_temp_analytics,if_exists = 'append')

# COMMAND ----------

# MAGIC %md
# MAGIC # Salida

# COMMAND ----------

dbutils.notebook.exit("{\"code\": null, \"status\":\"success\"}")