# Databricks notebook source
# MAGIC %md
# MAGIC #A) Inicializacion

# COMMAND ----------

# MAGIC %md
# MAGIC ##1. Librerias

# COMMAND ----------

import numpy as np
import matplotlib as plt
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import statsmodels.api as sm
import xgboost as xgb
import seaborn as sns
from matplotlib import font_manager as fm
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR

# COMMAND ----------

# MAGIC %md
# MAGIC ##2. Funciones

# COMMAND ----------

def convert_to_tier(df, bins_variables, grouped_columns, tier_columns):
    """
    Convierte las variables de "tier_columns" de un dataframe a tiers acorde a la agrupacion dada por "grouped_columns", con cortes equivalentes a "bins_variables"
    """
    df_copy = df.copy()
    
    for col in tier_columns:
        df_copy[f'Tier_{col}'] = df_copy.groupby(grouped_columns)[col].transform(
        lambda x: pd.qcut(x.rank(method='first')/len(df_copy)*100, bins_variables, labels=[i for i in range(1, len(bins_variables))], duplicates='drop'))
                
    return df_copy

def assign_tier(df, column, n):
    """
    Funcion para crear los tiers asociados al N de grupos que se quiere usar en terminos de cortes de tamaño
    """
    quantiles = np.linspace(0, 1, n+1)
    conditions = [ (df[column] >= df[column].quantile(quantiles[i])) & 
                   (df[column] <= df[column].quantile(quantiles[i+1])) for i in range(n) ]
    choices = list(range(1, n+1))
    df[column] = np.select(conditions, choices, default=np.nan)
    return df

# Go to max level each tier
def one_level(valor):
    """
    Funcion para subir el tier en un nivel
    """
    if valor < 5:
        return valor + 1
    else:
        return 5

# Go to max level each tier
def max_tier(valor):
    """
    Llevar al maximo el Tier
    """
    return 5

# Go to max level each tier
def potential_level(valor):
    """
    Funcion para subir todo al tier 4 (percentil 80)
    """
    if valor < 4:
        return 4
    else:
        return valor
    
# Go to max level each tier
def potential_level_2(valor):
    """
    Funcion para subir todo al tier 5 (percentil 100)
    """
    if valor < 5:
        return 5
    else:
        return valor
    
# Funcion para ajustar la principalidad
def adjust_principalidad(df):
    """
    Funcion para ajustar el valor de la columna 'Principalidad'
    """
    df['Principalidad'] = df['Principalidad'].apply(lambda valor: 1 if valor == 0 else valor)
    return df

# Eleveta 10 to a power of X
def power_of_ten(x):
    """
    Elevar a la 10 la variable
    """
    return 10**x

def check_number(n):
    """
    Funcion para chequear un numero
    """
    if n > 1:
        return 1
    else:
        return 0

# Create dummie's
def dummificator(df, dummy_columns, drop_first=True):
    """
    Funcion para dummificar las variables
    """
    df_dummy = df.copy()
    for i in df_dummy.columns:
        if i in dummy_columns:
            dummy = pd.get_dummies(df_dummy[i], prefix= i + '_categoria_', drop_first=drop_first)
            df_dummy = pd.concat([df_dummy, dummy], axis=1)
    return df_dummy

def convert_to_tier_2(df, bins_variables, grouped_columns, tier_columns, label_bins):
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

def plot_errors(y_pred, errores, cuadricula, size, test):
    """
    Funcion para graficar los errores de los modelos 
    """
    # Estilo de la fuente
    path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
    prop = fm.FontProperties(fname=path)
    new_font = fm.FontEntry(fname=path, name=prop.get_name())
    sns.set(font=prop.get_name(), style = 'white')
    fm.fontManager.ttflist.append(new_font)

    # Plotear los datos
    fig, axs = plt.subplots(cuadricula[0], cuadricula[1], figsize=size)
    sm.qqplot(errores, line='s', ax=axs[0])
    axs[0].set_title(f'Gráfico Q-Q de los residuos: {test}')

    # Gráfico de residuos contra valores ajustados para comprobar la homocedasticidad
    sns.residplot(x=y_pred, y=errores, lowess=True, ax=axs[1])
    axs[1].axhline(0, color='r', linestyle='-')
    axs[1].set_title(f'Residuos vs Valores Ajustados: {test}')
    axs[1].set_ylabel('Residuos')
    axs[1].set_xlabel('Valores Ajustados')

    # Histograma de los residuos
    sns.histplot(errores, kde=True, ax=axs[2])
    axs[2].set_title(f'Histograma de los residuos: {test}')
    axs[2].set_xlabel('Residuos')

    # Ajustar el layout
    plt.tight_layout()
    plt.show()

def create_boxplots(df, target):
    """
    Funcion para graficar boxplots
    """
    path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
    prop = fm.FontProperties(fname=path)
    new_font = fm.FontEntry(fname=path, name=prop.get_name())
    sns.set(font=prop.get_name(), style = 'white')
    fm.fontManager.ttflist.append(new_font)

    # Filtrar las columnas que contienen 'Tier_'
    columns = [col for col in df.columns if 'Tier_' in col]

    # Crear un boxplot para cada una de estas columnas
    for column in columns:
        plt.figure(figsize=(10, 8))
        sns.boxplot(x=df[column], y=target)
        plt.title('Boxplot de ' + column + ' vs INR')
        display(plt.show())

def create_barplots(df, target):
    """
    Funcion para graficar graficos de barras
    """
    path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
    prop = fm.FontProperties(fname=path)
    new_font = fm.FontEntry(fname=path, name=prop.get_name())
    sns.set(font=prop.get_name(), style='white')
    fm.fontManager.ttflist.append(new_font)

    # Crear un barplot para cada una de estas columnas
    for column in columns:
        plt.figure(figsize=(10, 8))
        # Aquí cambiamos boxplot por barplot
        sns.barplot(x=df[column], y=target)
        plt.title('Barplot de ' + column + ' vs INR')
        display(plt.show())
    
def asignar_tier(row, col_tier, df_tiers):
    """
    Funcion para asignarle los tiers a las distinta la base de clientes
    """
    tiers_col = df_tiers[(df_tiers['col_original'] == col_tier) 
                         & (df_tiers['periodo'] == row['Target_Periodo'])
                         & (df_tiers['segmento'] == row['Target_Segmento'])]
    for (index, tier_row) in tiers_col.sort_values(by='max_val').iterrows():
        if (row[col_tier] <= 0):
            return 0
        elif (row[col_tier] > tier_row['min_val']) and (row[col_tier] <= tier_row['max_val']):
            return tier_row['tier']
    return 5

def transformar_nombre_columna(nombre):
    """
    Funcion para cambiar el nombre de las columnas
    """
    # Separamos el nombre por '__'
    partes_nombre = nombre.split('__')
    # Si la última parte se puede transformar a float, entonces podría ser un decimal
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

# COMMAND ----------

# MAGIC %md
# MAGIC #B) Modelo

# COMMAND ----------

# MAGIC %md
# MAGIC ##1. Entrenamiento

# COMMAND ----------

# MAGIC %md
# MAGIC ###i. Create Tiers

# COMMAND ----------

# Clientes Principales
df = spark.sql("""
                SELECT 
                    * 
                FROM analytics_inversiones.T_AI_BP_SE_VINCULACION
                WHERE   1=1
                        and Target_Segmento <> 'SIN SEGMENTO'
                        and Target_Cabecera is not null
                        and Principalidad = 1
                """).toPandas()

# 5 tiers para cada variable acorde a las segmentaciones definidas
bins_variables = [0, .2, .4, .6, .8, 1] 
bins_labels = [1, 2, 3, 4, 5]

# Colapsando los segmentos FO
df.loc[df['Target_Segmento'] == 'SFO', 'Target_Segmento'] = 'FO'
df.loc[df['Target_Segmento'] == 'MFO', 'Target_Segmento'] = 'FO'

# Creando los tiers a nivel agregado
grouped_columns = ['Target_Periodo', 'Target_Segmento']
tier_columns = ['Td_porc_pn', 'Td_deuda_sf_avg3m', 'Td_porc_sow', 'Td_aum_bci', 'Td_volumen_mesa_12m', 'Te_patrimonio', 'Te_n_hh', 'Td_saldo_vista', 'Td_n_inter', 'Td_mto_trx_p_bci', 'Td_mto_trx_r_bci', 'Td_n_prod_fin']
df_transformed = convert_to_tier_2(df, bins_variables, grouped_columns, tier_columns, bins_labels)

# COMMAND ----------

cols_originales = [col for col in df_transformed.columns if not col.startswith('Tier_')]

# Crear un DataFrame vacío para almacenar los resultados
df_tiers = pd.DataFrame(columns=['Ic_segmento', 'Ic_periodo', 'col_original', 'tier', 'min_val', 'max_val'])

for col in df_transformed:
  for seg in df_transformed['Target_Segmento'].unique():
    for p in df_transformed['Target_Periodo'].unique():
      col_tier = 'Tier_' + col
      df_aux = df_transformed[(df_transformed['Target_Segmento'] == seg) & (df_transformed['Target_Periodo'] == p)]
      df_aux = df_transformed[(df_transformed['Target_Segmento'] == seg)]
      if col_tier in df_aux.columns:
        for tier in df_aux[col_tier].unique():
            min_val = df_aux.loc[df_aux[col_tier] == tier, col].min()
            max_val = df_aux.loc[df_aux[col_tier] == tier, col].max()
            max_all = df_aux[col].max()
            
            # Agregar la fila al DataFrame de resultados
            df_tiers = df_tiers.append({
                'segmento': seg,
                'periodo': p,
                'col_original': col,
                'tier': tier, 
                'min_val': float(min_val), 
                'max_val': float(max_val),
                'median': 0.5 * float(max_val)  + 0.5 * float(min_val),
                'max_variable': float(max_all)
            }, ignore_index=True)

# Lista de valores a elever
power_columns = ['Td_deuda_sf_avg3m', 'Td_aum_bci', 'Td_saldo_vista','Td_mto_trx_p_bci', 'Td_mto_trx_r_bci']

# Inicializacion
df_tiers['Valor_min'] = df_tiers['min_val']
df_tiers['Valor_max'] = df_tiers['max_val']
df_tiers['Valor_median'] = df_tiers['median']
df_tiers['Valor_max_variable'] = df_tiers['max_variable']

# Actualizacion
df_tiers.loc[df_tiers['col_original'].isin(power_columns), 'Valor_min'] = df_tiers[df_tiers['col_original'].isin(power_columns)]['min_val'].apply(power_of_ten)
df_tiers.loc[df_tiers['col_original'].isin(power_columns), 'Valor_max'] = df_tiers[df_tiers['col_original'].isin(power_columns)]['max_val'].apply(power_of_ten)
df_tiers.loc[df_tiers['col_original'].isin(power_columns), 'Valor_median'] = df_tiers[df_tiers['col_original'].isin(power_columns)]['median'].apply(power_of_ten)
df_tiers.loc[df_tiers['col_original'].isin(power_columns), 'Valor_max_variable'] = df_tiers[df_tiers['col_original'].isin(power_columns)]['max_variable'].apply(power_of_ten)

# COMMAND ----------

# MAGIC %md
# MAGIC ###ii. Create Train

# COMMAND ----------

# Todos los clientes
df_train = spark.sql("""SELECT 
                        * 
                      FROM analytics_inversiones.T_AI_BP_SE_VINCULACION tablon
                      WHERE 1=1
                        and ((Target_INR < 0 and Target_MB < 0) or (Target_INR > 0 and Target_MB > 0))
                        and Target_Cabecera is not null
                        and Target_periodo > 202307
                        and tablon.Principalidad = 1
                        and tablon.Target_Segmento <> 'SIN SEGMENTO'
                    """).toPandas()

# 5 tiers para cada variable acorde a las segmentaciones definidas
bins_variables = [0, .2, .4, .6, .8, 1]
bins_labels = [1, 2, 3, 4, 5]

# Colapsando los segmentos FO
df_train.loc[df_train['Target_Segmento'] == 'SFO', 'Target_Segmento'] = 'FO'
df_train.loc[df_train['Target_Segmento'] == 'MFO', 'Target_Segmento'] = 'FO'

# Variables del modelo
tier_columns = ['Td_deuda_sf_avg3m', 'Td_porc_sow', 'Td_aum_bci','Te_patrimonio', 'Te_n_hh', 'Td_saldo_vista', 'Td_n_inter', 'Td_mto_trx_r_bci', 'Td_mto_trx_p_bci']

# Creando los tiers usando la segmentacion de principalidad
df_transformed = df_train.copy()
for col in tier_columns:
  df_transformed['Tier_' + col] = df_transformed.apply(lambda row: asignar_tier(row, col, df_tiers), axis=1)

# COMMAND ----------

# Dumificamos las variables
df_transformed['Key'] = df_transformed.apply(lambda row: str(row.Target_Segmento) + str(row.Principalidad), axis=1)
not_dummy_drop_first = ['Td_saldo_vista', 'Td_mto_trx_p_bci', 'Td_mto_trx_r_bci']
df_dummy = dummificator(df_transformed, ['Target_Segmento'] + ['Tier_'+ i for i in tier_columns if i not in not_dummy_drop_first])
df_dummy = dummificator(df_dummy, ['Tier_'+ i for i in not_dummy_drop_first], drop_first=False)
train_cols = [i for i in df_dummy if 'categoria' in i]

# Creamos los sub-conjuntos de train y test
df_dummy_train = df_dummy[(df_dummy['Target_Periodo'] < 202310)]
df_dummy_test = df_dummy[df_dummy['Target_Periodo'] > 202310]

# Resumen del modelo a corroborar
y = np.abs(df_dummy_train['Target_INR'])
x = df_dummy_train[train_cols]
x = df_dummy_train[train_cols]
x = sm.add_constant(x)
model = sm.OLS(y, x).fit()
print(model.summary())

# COMMAND ----------

# MAGIC %md
# MAGIC ###iii. Coeficientes

# COMMAND ----------

# obtén los coeficientes y su nombre de variable
params = model.params
df_params = pd.DataFrame({'variable':params.index, 'coeficiente':params.values})

# ordenamos por el valor absoluto de los coeficientes para visualizar mejor
df_params['abs_coeficiente'] = df_params['coeficiente'].abs()
df_params = df_params.sort_values(by='abs_coeficiente', ascending=False)
df_params.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ###iv. Plot de Errores

# COMMAND ----------

plot_errors(model.fittedvalues, model.resid, [1,3], (15,4), 'Entrenamiento')

# COMMAND ----------

# MAGIC %md
# MAGIC ##3. Predicción

# COMMAND ----------

# Todos los clientes
df_test = spark.sql("""SELECT 
                        * 
                      FROM analytics_inversiones.T_AI_BP_SE_VINCULACION
                      WHERE 1=1
                        and Target_Cabecera is not null
                        and Target_Periodo > 202310
                        and Target_Periodo < 202401
                        and Principalidad is not null
                        and Target_Segmento <> 'SIN SEGMENTO'
                    """).toPandas()

# 5 tiers para cada variable acorde a las segmentaciones definidas
bins_variables = [0, .2, .4, .6, .8, 1]
bins_labels = [1, 2, 3, 4, 5]

# Colapsando los segmentos FO
df_test.loc[df_test['Target_Segmento'] == 'SFO', 'Target_Segmento'] = 'FO'
df_test.loc[df_test['Target_Segmento'] == 'MFO', 'Target_Segmento'] = 'FO'

# Variables del modelo
tier_columns = ['Td_deuda_sf_avg3m', 'Td_porc_sow', 'Td_aum_bci','Te_patrimonio', 'Te_n_hh', 'Td_saldo_vista', 'Td_n_inter', 'Td_mto_trx_r_bci', 'Td_mto_trx_p_bci']

# Creando los tiers usando la segmentacion de principalidad
df_transformed_test = df_test.copy()
df_test.display()
for col in tier_columns:
  df_transformed_test['Tier_' + col] = df_transformed_test.apply(lambda row: asignar_tier(row, col, df_tiers), axis=1)

# COMMAND ----------

# Creamos la llave que será usada luego par ver los factores de correción de la principalidad
df_transformed_test['Key'] = df_transformed_test.apply(lambda row: str(row.Target_Segmento) + str(row.Principalidad), axis=1)
df_dummy_all = df_transformed_test
var_accionables = ['Tier_Td_porc_sow', 'Tier_Td_aum_bci', 'Tier_Td_saldo_vista', 'Tier_Td_n_inter', 'Tier_Td_mto_trx_p_bci', 'Tier_Td_mto_trx_p_bci']

# Creando el DF que sube todo en 1 nivel y considera cortes de principal
df_transformed_one = df_dummy_all.copy() 
for i in df_transformed_one.columns:
  if i in var_accionables:
    df_transformed_one[i] = df_transformed_one[i].apply(one_level)

# Creando el DF que sube todo al 5
df_transformed_potencial = df_dummy_all.copy() 
for i in df_transformed_potencial.columns:
  if i in var_accionables:
    df_transformed_potencial[i] = df_transformed_potencial[i].apply(potential_level_2)
print(df_transformed_potencial.display())

# COMMAND ----------

# Creando las dummy de las macro-categorias
df_dummy_test = df_dummy_all.copy()
df_dummy_test = dummificator(df_dummy_test, ['Target_Segmento', 'Principalidad'] + ['Tier_'+ i for i in tier_columns])
df_dummy_one = dummificator(df_transformed_one, ['Target_Segmento', 'Principalidad'])
df_dummy_one = dummificator(df_dummy_one, ['Tier_'+ i for i in tier_columns], drop_first=False)
df_dummy_potencial = dummificator(df_transformed_potencial, ['Target_Segmento', 'Principalidad'])
df_dummy_potencial = dummificator(df_dummy_potencial, ['Tier_'+ i for i in tier_columns], drop_first=False)

df_dummy_potencial.display()

# Iteramos sobre las columnas y aplicamos la función de transformación
df_dummy_test.columns = [transformar_nombre_columna(col) for col in df_dummy_test.columns]
df_dummy_one.columns = [transformar_nombre_columna(col) for col in df_dummy_one.columns]
df_dummy_potencial.columns = [transformar_nombre_columna(col) for col in df_dummy_potencial.columns]

# Creando todas las columnas que estan en entrenamiento y no en las predcciones
for i in train_cols:
  if i not in df_dummy_one.columns:
    df_dummy_one[i] = 0
  if i not in df_dummy_test.columns:
    df_dummy_test[i] = 0
  if i not in df_dummy_potencial.columns:
    df_dummy_potencial[i] = 0

df_dummy_potencial.display()

# COMMAND ----------

df_dummy_one['Principalidad_categoria__1'] = 1
df_dummy_potencial['Principalidad_categoria__1'] = 1

# COMMAND ----------

from sklearn.metrics import r2_score

# test
y_test_model = np.abs(df_dummy_test['Target_INR'])
x_test = df_dummy_test[train_cols]
x_test = sm.add_constant(x_test)

# potencial de un nivel 
x_one = df_dummy_one[train_cols]
x_one['const'] = 1

# potencial al tier 5
x_potencial = df_dummy_potencial[train_cols] 
x_potencial['const'] = 1

# predict 
y_pred_model = model.predict(x_test)
y_one_model = model.predict(x_one[[i for i in x_test.columns]])
y_potencial = model.predict(x_potencial[[i for i in x_test.columns]])

print('R-squared para los datos de prueba:', r2_score(y_test_model, y_pred_model))

# COMMAND ----------

residuos_test = y_test_model - y_pred_model
plot_errors(y_pred_model, residuos_test, [1,3], (15,4), 'Validacion')

# COMMAND ----------

# MAGIC %md
# MAGIC ###i. Factores de Correción

# COMMAND ----------

output = df_dummy_test[[col for col in df_dummy_test.columns if 'categoria' not in col]].copy()
output['INR'] = power_of_ten(output['Target_INR'])
grouped = output.groupby(['Target_Segmento', 'Principalidad'])['INR'].median().reset_index()

# Separa los dos grupos por 'Principalidad'.
grouped_0 = grouped[grouped['Principalidad'] == 0].set_index('Target_Segmento')
grouped_1 = grouped[grouped['Principalidad'] == 1].set_index('Target_Segmento')

Factor_Correcion = grouped_1.div(grouped_0, fill_value=0).reset_index().rename(columns={'INR':'Factor_Correcion'})

# Se añade el Factor de Corrección a 'output'
output = pd.merge(output, pd.DataFrame(Factor_Correcion[['Target_Segmento','Factor_Correcion']]).reset_index().rename(columns={'target_inr':'Factor_Correcion'}), on='Target_Segmento', how='left')
output.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ###ii. Output

# COMMAND ----------

output['y_target'] = y_test_model
output['y_pred'] = y_pred_model
output['y_one'] = y_one_model
output['y_potencial'] = y_potencial
output['INR_pred'] = power_of_ten(output['y_pred'])
output['INR_one_level'] =  np.where(output['Principalidad'] == 0, power_of_ten(output['y_one']) * output['Factor_Correcion'], power_of_ten(output['y_one']))
output['INR_potencial'] =  np.where(output['Principalidad'] == 0, power_of_ten(output['y_potencial']) * output['Factor_Correcion'], power_of_ten(output['y_potencial']))
output['INR_potencial_corregido'] = np.maximum(output['INR'], output['INR_potencial'])
output['Vinculacion_one_level'] = np.minimum(output['INR'] / output['INR_one_level'], 1)
output['Vinculacion'] = np.minimum(output['INR'] / output['INR_potencial_corregido'], 1)
output.display()

# COMMAND ----------

# MAGIC %md
# MAGIC #C) Potenciales

# COMMAND ----------

# MAGIC %md
# MAGIC ##i. Vinculacion

# COMMAND ----------

output['AUM'] = power_of_ten(output['Target_AUM'])
sdf_output = spark.createDataFrame(output)
sdf_tiers = spark.createDataFrame(df_tiers)
sdf_output.createOrReplaceTempView("t_pdlb_se_output_2")
sdf_tiers.createOrReplaceTempView("t_pdlb_se_tiers")

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC     inr.target_segmento,
# MAGIC     cast(SUM(inr.INR) as float) / cast(SUM(inr.INR_Potencial_corregido) as float) as Vinculacion,
# MAGIC     MEDIAN(inr.Vinculacion)     as VinculacionMax_median,
# MAGIC     AVG(inr.Vinculacion)        as VinculacionMax_mean
# MAGIC FROM t_pdlb_se_output_2 inr
# MAGIC group by 1;

# COMMAND ----------

var_tiers = ['Td_deuda_sf_avg3m', 'Td_porc_sow', 'Td_aum_bci', 'Td_saldo_vista', 'Td_mto_trx_p_bci', 'Td_mto_trx_r_bci', 'Td_n_inter']
df_tiers[(df_tiers['col_original'].isin(var_tiers))&(df_tiers['periodo'] == 202311)&(df_tiers['segmento'] == 'DIRECTO CORE')][['segmento','col_original', 'periodo', 'tier', 'Valor_max', 'Valor_min']].display()


# COMMAND ----------

# MAGIC %md
# MAGIC ##ii) AUM Potencial

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE analytics_inversiones.I_AI_BPR_SE_AUM_PER AS (
# MAGIC SELECT
# MAGIC   max(df.Target_Periodo)  as Ie_periodo_ref,
# MAGIC   df.*,
# MAGIC   tiers.valor_max     as AUM_one,
# MAGIC   CASE 
# MAGIC     WHEN df.AUM > tiers.valor_max THEN df.AUM
# MAGIC     ELSE tiers.valor_max
# MAGIC   END  as AUM_one_corregido,
# MAGIC   tiers_max.valor_max as AUM_Potencial,
# MAGIC   CASE 
# MAGIC     WHEN df.AUM > tiers_max.valor_max THEN df.AUM
# MAGIC     ELSE tiers_max.valor_max
# MAGIC   END  as AUM_Potencial_Corregido
# MAGIC FROM t_pdlb_se_output_2 df
# MAGIC LEFT JOIN t_pdlb_se_tiers tiers
# MAGIC   ON tiers.col_original = 'Td_aum_bci'
# MAGIC   AND tiers.periodo = df.target_periodo
# MAGIC   AND tiers.segmento = df.target_segmento
# MAGIC   AND  
# MAGIC     CASE 
# MAGIC       WHEN df.tier_td_aum_bci < 4 THEN  df.tier_td_aum_bci + 1
# MAGIC       ELSE 4
# MAGIC     END = tiers.tier  
# MAGIC LEFT JOIN t_pdlb_se_tiers tiers_max
# MAGIC   ON tiers_max.col_original = 'Td_aum_bci'
# MAGIC   AND tiers_max.periodo = df.target_periodo
# MAGIC   AND tiers_max.segmento = df.target_segmento
# MAGIC   AND tiers_max.tier = 4
# MAGIC )
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   Target_Segmento as Segmento,
# MAGIC   COUNT(DISTINCT Target_Cabecera) as N_cabecera,
# MAGIC   SUM(AUM)       / 1000000000 as `AUM`,        
# MAGIC   (SUM(AUM_one_corregido)) / 1000000000   as `AUM 1-Tier`,
# MAGIC   (SUM(AUM_Potencial_Corregido)) / 1000000000   as `AUM Potencial`,
# MAGIC   SUM(AUM) / SUM(AUM_Potencial_Corregido)      as `SOW Inversiones`
# MAGIC FROM analytics_inversiones.I_AI_BPR_SE_AUM
# MAGIC WHERE Target_Periodo = 202311
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH percentiles AS (
# MAGIC     SELECT DISTINCT 
# MAGIC       Target_Segmento, 
# MAGIC       percentile_approx(AUM, 0.975) OVER (PARTITION BY Target_Segmento) as percentile_975
# MAGIC     FROM analytics_inversiones.I_AI_BPR_SE_AUM
# MAGIC )
# MAGIC
# MAGIC SELECT 
# MAGIC   t.Target_Segmento as Segmento,
# MAGIC   SUM(t.AUM)       / 1000000000 as `AUM`,        
# MAGIC   (SUM(t.AUM_Potencial_Corregido)) / 1000000000   as `AUM Potencial`,
# MAGIC   SUM(t.AUM) / SUM(t.AUM_Potencial_Corregido)   as `SOW Inv`
# MAGIC FROM analytics_inversiones.I_AI_BPR_SE_AUM t
# MAGIC LEFT JOIN percentiles p 
# MAGIC     ON p.Target_Segmento = t.Target_Segmento
# MAGIC WHERE 
# MAGIC     t.AUM <= p.percentile_975
# MAGIC     and t.Target_Periodo = 202311
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1

# COMMAND ----------

# MAGIC %md
# MAGIC #D) Resultados

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.I_AI_BPR_SE_AUM