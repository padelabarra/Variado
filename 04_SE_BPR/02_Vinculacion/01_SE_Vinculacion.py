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
        df_non_zero = df_copy.loc[df_copy[col] <= 0]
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

def add_const(row):
    if row['Principalidad'] == 1:
        return row['y_tier3'] + 0.22 # cambiar por coef
    else:
        return row['y_tier3']

# COMMAND ----------

# MAGIC %md
# MAGIC ##3. Fuente

# COMMAND ----------

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

# COMMAND ----------

# MAGIC %md
# MAGIC #B) Modelo

# COMMAND ----------

# MAGIC %md
# MAGIC ##1. Numero de Clientes por Agrupacion

# COMMAND ----------

df = spark.sql("""
                SELECT 
                    * 
                FROM analytics_inversiones.t_pdlb_vinculacion_tablon_bpr 
                WHERE   1=1
                        and target_periodo = 202311
                """).toPandas()
                
variable = "Principalidad"
bins_out = [0, 1]
labels_out = ["Principal", "No principal"]
wdf_out = df.groupby(["Target_Segmento", "Principalidad"]).size()
wdf_out = wdf_out.reset_index(name='size')
pivot_table = pd.pivot_table(wdf_out, values='size', index=['Target_Segmento'], columns=['Principalidad'])
sns.set(font_scale=2)
fig, ax = plt.subplots(figsize=(10, 10))
ax = sns.heatmap(pivot_table, annot=True, cmap="crest", fmt=".0f", cbar=False)
ax.set_ylabel('')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##2. Entrenamiento

# COMMAND ----------

# MAGIC %md
# MAGIC ###i. Create Tiers

# COMMAND ----------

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

# COMMAND ----------

# Clientes Principales
df = spark.sql("""
                SELECT 
                    * 
                FROM analytics_inversiones.t_pdlb_vinculacion_tablon_bpr 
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

import pandas as pd

cols_originales = [col for col in df_transformed.columns if not col.startswith('Tier_')]

# Crear un DataFrame vacío para almacenar los resultados
df_tiers = pd.DataFrame(columns=['segmento', 'periodo', 'col_original', 'tier', 'min_val', 'max_val'])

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

var_tiers = ['Td_deuda_sf_avg3m', 'Td_porc_sow', 'Td_aum_bci', 'Td_saldo_vista', 'Td_mto_trx_p_bci', 'Td_mto_trx_r_bci']
df_tiers[(df_tiers['col_original'].isin(var_tiers))&(df_tiers['periodo'] == 202311)&(df_tiers['segmento'] == 'DIRECTO UPPER')][['segmento','col_original', 'periodo', 'tier', 'Valor_max', 'max_val']].display()
#df_tiers[(df_tiers['col_original'].isin(var_tiers))][['segmento','col_original', 'periodo', 'tier', 'Valor_max']].display()

# COMMAND ----------

# MAGIC %md
# MAGIC ###ii. Create Train

# COMMAND ----------

def asignar_tier(row, col_tier, df_tiers = df_tiers):
    tiers_col = df_tiers[(df_tiers['col_original'] == col_tier) 
                         & (df_tiers['periodo'] == row['Target_Periodo'])
                         & (df_tiers['segmento'] == row['Target_Segmento'])]
    for (index, tier_row) in tiers_col.sort_values(by='max_val').iterrows():
        if (row[col_tier] <= 0):
            return 0
        elif (row[col_tier] > tier_row['min_val']) and (row[col_tier] <= tier_row['max_val']):
            return tier_row['tier']
    return 5

# COMMAND ----------

# Todos los clientes
df_train = spark.sql("""SELECT 
                        * 
                      FROM analytics_inversiones.t_pdlb_vinculacion_tablon_bpr tablon
                      LEFT JOIN 
                                (SELECT
                                    Target_periodo  as periodo,
                                    Target_segmento as segmento,
                                    approx_percentile(ABS(Target_INR), 0.975) AS percentile_99
                                  FROM analytics_inversiones.t_pdlb_vinculacion_tablon_bpr
                                  GROUP BY 1, 2
                                  )percentil
                          ON percentil.periodo = tablon.Target_Periodo
                          AND percentil.segmento = tablon.Target_segmento
                      WHERE 1=1
--                        and tablon.Target_Segmento not in ('SFO', 'MFO')
                        and ((Target_INR < 0 and Target_MB < 0) or (Target_INR > 0 and Target_MB > 0))
                        and Target_Cabecera is not null
--                        and Target_INR < percentil.percentile_99
                        and Target_periodo > 202307
                        and tablon.Principalidad = 1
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
  df_transformed['Tier_' + col] = df_transformed.apply(lambda row: asignar_tier(row, col), axis=1)

# COMMAND ----------

# Dumificamos las variables
df_transformed['Key'] = df_transformed.apply(lambda row: str(row.Target_Segmento) + str(row.Principalidad), axis=1)
not_dummy_drop_first = ['Td_saldo_vista', 'Td_mto_trx_p_bci', 'Td_mto_trx_r_bci']
df_dummy = dummificator(df_transformed, ['Target_Segmento'] + ['Tier_'+ i for i in tier_columns if i not in not_dummy_drop_first])
df_dummy = dummificator(df_dummy, ['Tier_'+ i for i in not_dummy_drop_first], drop_first=False)
train_cols = [i for i in df_dummy if 'categoria' in i]

# Creamos los sub-conjuntos de train y test
df_dummy_train = df_dummy[(df_dummy['Target_Periodo'] < 202309)]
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

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)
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
--                            and Target_INR > 0 
--                            and Target_Segmento not in ('SFO', 'MFO')
                        and Target_Cabecera is not null
                        and Target_Periodo =202311
                        and Principalidad is not null
                    """).toPandas()

# 5 tiers para cada variable acorde a las segmentaciones definidas
bins_variables = [0, .2, .4, .6, .8, 1]
bins_labels = [1, 2, 3, 4, 5]

# Colapsando los segmentos FO
df_test.loc[df_test['Target_Segmento'] == 'SFO', 'Target_Segmento'] = 'FO'
df_test.loc[df_test['Target_Segmento'] == 'MFO', 'Target_Segmento'] = 'FO'
df_test.loc[df_test['Target_Segmento'] == 'SIN SEGMENTO', 'Target_Segmento'] = 'AFLUENTE'

# Variables del modelo
tier_columns = ['Td_deuda_sf_avg3m', 'Td_porc_sow', 'Td_aum_bci','Te_patrimonio', 'Te_n_hh', 'Td_saldo_vista', 'Td_n_inter', 'Td_mto_trx_r_bci', 'Td_mto_trx_p_bci']
# grouped_columns = ['Target_Periodo', 'Target_Segmento', 'Principalidad']
# df_transformed_test = convert_to_tier_2(df_test, bins_variables, grouped_columns, tier_columns, bins_labels)

# Creando los tiers usando la segmentacion de principalidad
df_transformed_test = df_test.copy()
for col in tier_columns:
  df_transformed_test['Tier_' + col] = df_transformed_test.apply(lambda row: asignar_tier(row, col), axis=1)

# COMMAND ----------

df_transformed_test['Key'] = df_transformed_test.apply(lambda row: str(row.Target_Segmento) + str(row.Principalidad), axis=1)
df_dummy_all = df_transformed_test
var_accionables = ['Tier_Td_porc_sow', 'Tier_Td_aum_bci', 'Tier_Td_saldo_vista', 'Tier_Td_n_inter', 'Tier_Td_mto_trx_p_bci', 'Tier_Td_mto_trx_p_bci']

# Creando el DF que sube todo en 1 nivel y considera cortes de principal
df_transformed_one = df_dummy_all.copy() 
for i in df_transformed_one.columns:
  if i in var_accionables:
    df_transformed_one[i] = df_transformed_one[i].apply(one_level)

# Creando el DF que sube todo al 4
df_transformed_potencial = df_dummy_all.copy() 
for i in df_transformed_potencial.columns:
  if i in var_accionables:
    df_transformed_potencial[i] = df_transformed_potencial[i].apply(potential_level)

# Creando el DF que sube todo al 5
df_transformed_potencial_60 = df_dummy_all.copy() 
for i in df_transformed_potencial_60.columns:
  if i in var_accionables:
    df_transformed_potencial_60[i] = df_transformed_potencial_60[i].apply(potential_level_2)
print(df_transformed_potencial_60.display())

# COMMAND ----------

# Creando las dummy de las macro-categorias
df_dummy_test = df_dummy_all.copy()
df_dummy_test = dummificator(df_dummy_test, ['Target_Segmento', 'Principalidad'] + ['Tier_'+ i for i in tier_columns])
df_dummy_one = dummificator(df_transformed_one, ['Target_Segmento', 'Principalidad'])
df_dummy_one = dummificator(df_dummy_one, ['Tier_'+ i for i in tier_columns], drop_first=False)
df_dummy_potential = dummificator(df_transformed_potencial, ['Target_Segmento', 'Principalidad'])
df_dummy_potential = dummificator(df_dummy_potential, ['Tier_'+ i for i in tier_columns], drop_first=False)
df_dummy_potential_60 = dummificator(df_transformed_potencial_60, ['Target_Segmento', 'Principalidad'])
df_dummy_potential_60 = dummificator(df_dummy_potential_60, ['Tier_'+ i for i in tier_columns], drop_first=False)

def transformar_nombre_columna(nombre):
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

# Iteramos sobre las columnas y aplicamos la función de transformación
df_dummy_test.columns = [transformar_nombre_columna(col) for col in df_dummy_test.columns]
df_dummy_one.columns = [transformar_nombre_columna(col) for col in df_dummy_one.columns]
df_dummy_potential.columns = [transformar_nombre_columna(col) for col in df_dummy_potential.columns]
df_dummy_potential_60.columns = [transformar_nombre_columna(col) for col in df_dummy_potential_60.columns]

# Creando todas las columnas que estan en entrenamiento y no en las predcciones
for i in train_cols:
  if i not in df_dummy_one.columns:
    df_dummy_one[i] = 0
  if i not in df_dummy_test.columns:
    df_dummy_test[i] = 0
  if i not in df_dummy_potential.columns:
    df_dummy_potential[i] = 0
  if i not in df_dummy_potential_60.columns:
    df_dummy_potential_60[i] = 0

print(df_dummy_potential_60.display())

# COMMAND ----------

df_dummy_one['Principalidad_categoria__1'] = 1
df_dummy_potential['Principalidad_categoria__1'] = 1
df_dummy_potential_60['Principalidad_categoria__1'] = 1

# COMMAND ----------

from sklearn.metrics import r2_score

# test
y_test_model = np.abs(df_dummy_test['Target_INR'])
x_test = df_dummy_test[train_cols]
x_test = sm.add_constant(x_test)

# potencial de un nivel 
x_one = df_dummy_one[train_cols]
x_one['const'] = 1

# potencial de 80%
x_potential = df_dummy_potential[train_cols] 
x_potential['const'] = 1

# potencial de 100%
x_potential_60 = df_dummy_potential_60[train_cols] 
x_potential_60['const'] = 1


# predict 
y_pred_model = model.predict(x_test)
y_one_model = model.predict(x_one[[i for i in x_test.columns]])
y_potential_model = model.predict(x_potential[[i for i in x_test.columns]])
y_potential_model_60 = model.predict(x_potential_60[[i for i in x_test.columns]])

print('R-squared para los datos de prueba:', r2_score(y_test_model, y_pred_model))
print(y_potential_model_60)

# COMMAND ----------

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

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

output['y_target'] = y_test_model
output['y_pred'] = y_pred_model
output['y_one'] = y_one_model
#output['y_one'] = np.where(output['Principalidad'] == 0, output['y_one'] + log10(output['Factor_Correcion'], output['y_one'])
output['y_potential'] = y_potential_model
output['y_tier3'] = y_potential_model_60
output['y_tier4'] = y_potential_model_60
#output['y_tier4'] = np.where(output['Principalidad'] == 0, output['y_tier3'] * output['Factor_Correcion'], output['y_tier3'])
output['Error_log'] = output['y_target'] - output['y_pred']
output['INR'] = power_of_ten(output['Target_INR'])
output['INR_pred'] = power_of_ten(output['y_pred'])
output['INR_one_level'] = power_of_ten(output['y_one'])
output['INR_one_level'] =  np.where(output['Principalidad'] == 0, output['INR_one_level'] * output['Factor_Correcion'], output['INR_one_level'])
output['INR_potential'] = power_of_ten(output['y_potential'])
output['INR_tier3'] = power_of_ten(output['y_tier4'])
output['INR_tier3'] =  np.where(output['Principalidad'] == 0, output['INR_tier3'] * output['Factor_Correcion'], output['INR_tier3'])
output['INR_tier3'] = np.maximum(output['INR'], output['INR_tier3'])
output['Error_INR'] = output['INR'] - output['INR_pred']
output['Vinculacion_one'] = np.minimum(output['INR'] / output['INR_one_level'], 1)
output['Vinculacion_potential'] = np.minimum(output['INR'] / output['INR_potential'], 1)
output['Vinculacion_tier3'] = np.minimum(output['INR'] / output['INR_tier3'], 1)
#output['Vinculacion_one'] = np.minimum(output['INR'] / output['INR_one_level'], 1)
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
# MAGIC   inr.Target_Segmento,
# MAGIC   inr.Principalidad,
# MAGIC   COUNT(DISTINCT inr.Target_Cabecera)    as N_clientes, 
# MAGIC   SUM(inr.INR)                           as INR_actual,
# MAGIC   SUM(inr.AUM)                           as AUM_actual,
# MAGIC   SUM(inr.INR_one_level)                           as INR_potencial,
# MAGIC   MEDIAN(inr.INR_one_level - inr.INR) as Oportunidad_1_median,
# MAGIC   MEDIAN(inr.INR_one_level - inr.INR_pred) as Oportunidad_1_median_pred,
# MAGIC   SUM(inr.INR_tier3 - inr.INR) as Oportunidad_5,
# MAGIC   MEDIAN(inr.INR_tier3 - inr.INR) as Oportunidad_5_median,
# MAGIC   AVG(inr.INR_tier3 - inr.INR) as Oportunidad_5_avg,
# MAGIC   MEDIAN(inr.INR_tier3 - inr.INR_pred) as Oportunidad_5_median_pred,
# MAGIC   AVG(inr.INR_tier3 - inr.INR_pred) as Oportunidad_5_avg_pred,
# MAGIC   SUM(inr.INR_tier3 - inr.INR_pred) as Oportunidad_5_total_pred
# MAGIC FROM t_pdlb_se_output_2 inr
# MAGIC where 1=1
# MAGIC       and target_periodo = 202311
# MAGIC group by 1, 2

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   SUM(inr.INR)                           as INR_actual,
# MAGIC   SUM(inr.AUM)                           as AUM_actual,
# MAGIC   SUM(inr.INR_potential)                 as INR_potencial,
# MAGIC   AVG(Vinculacion_tier3)             as Vinc_Prom,
# MAGIC   MEDIAN(Vinculacion_tier3)          as Vinc_median,
# MAGIC   SUM(inr.INR) / SUM(inr.INR_tier3)  as Vinc_sum
# MAGIC FROM t_pdlb_se_output_2 inr
# MAGIC where 1=1
# MAGIC       and target_periodo = 202311

# COMMAND ----------

# MAGIC %sql 
# MAGIC select * from t_pdlb_se_output_2;

# COMMAND ----------

df_bars = spark.sql("""
                      select
                        Target_segmento as Segmento,
                        Principalidad   as Principalidad,
                        MEDIAN(inr.Vinculacion_one) as Vinculacion_median,
                        AVG(inr.Vinculacion_one)    as Vinculacion_mean,
                        MEDIAN(inr.Vinculacion_potential) as Vinculacion4_median,
                        AVG(inr.Vinculacion_potential)    as Vinculacion4_mean,
                        MEDIAN(inr.Vinculacion_tier3)     as VinculacionMax_median,
                        AVG(inr.Vinculacion_tier3)        as VinculacionMax_mean
                    FROM t_pdlb_se_output_2 inr
                    group by 1, 2
                    """).toPandas()

df_bars2 = df_bars.pivot(index='Segmento', columns='Principalidad', values='Vinculacion_mean')
plt.figure(figsize=(8,7))
heatmap = sns.heatmap(df_bars2, cmap="YlGnBu", annot=True,fmt=".1%", linewidths=.5, annot_kws={"size": 25}, cbar=False)
heatmap.set_ylabel('')
heatmap.tick_params(axis='x', labelsize=25)
heatmap.tick_params(axis='y', labelsize=25)
heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=25, rotation=0)
plt.show()


df_bars2 = df_bars.pivot(index='Segmento', columns='Principalidad', values='VinculacionMax_mean')
plt.figure(figsize=(8,7))
heatmap = sns.heatmap(df_bars2, cmap="YlGnBu", annot=True, fmt=".1%", linewidths=.5, annot_kws={"size": 25}, cbar=False)
heatmap.set_ylabel('')
heatmap.tick_params(axis='x', labelsize=25)
heatmap.tick_params(axis='y', labelsize=25)
heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=25, rotation=0)
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC     inr.target_segmento,
# MAGIC     cast(SUM(inr.INR) as float) / cast(SUM(inr.INR_tier3) as float) as Vinculacion,
# MAGIC     MEDIAN(inr.Vinculacion_tier3)     as VinculacionMax_median,
# MAGIC     AVG(inr.Vinculacion_tier3)        as VinculacionMax_mean
# MAGIC FROM t_pdlb_se_output_2 inr
# MAGIC group by 1;

# COMMAND ----------

# MAGIC %md
# MAGIC ##ii. INR Potencial

# COMMAND ----------

df_bars = spark.sql("""
                    select 
                      inr.Target_Segmento as Segmento,
                      inr.Principalidad   as Principalidad,
                      COUNT(DISTINCT inr.Target_Cabecera)    as N_clientes, 
                      SUM(inr.INR)                 / 1000000000          as `INR`,
                      SUM(inr.INR_tier3)           / 1000000000                as `INR Potencial`,
                      (SUM(inr.INR_tier3) - SUM(inr.INR)) / 1000000000 as Oportunidad
                    FROM t_pdlb_se_output_2 inr
                    where inr.target_periodo = 202311
                    group by 1, 2
                      """).toPandas()

my_palette = ['#007ed2', '#009539', '#0360a0']
id_vars = ['Segmento']

fig, ax = plt.subplots(figsize=(15, 10))

df_bars_long = df_bars.melt(id_vars=id_vars[0], value_vars=['INR', 'INR Potencial'])
df_melted_grouped = df_bars_long.groupby([id_vars[0], 'variable']).sum().reset_index()
bar_plot = sns.barplot(data=df_melted_grouped, x=id_vars[0], y='value', hue='variable', ax=ax, ci=None, palette=sns.color_palette(my_palette))

# Establecemos las características del gráfico
bar_plot.set_xlabel(id_vars[0], fontsize=25)
bar_plot.set_ylabel('')
bar_plot.tick_params(axis='x', labelsize=25)
bar_plot.tick_params(axis='y', labelsize=25)

# Anotamos los valores de las barras en el gráfico
for p in bar_plot.patches:
    bar_plot.text(x=p.get_x()+p.get_width()/2.,
            y=p.get_height(),
            s='{:.0f}'.format(p.get_height()), 
            ha='center', va='bottom', fontsize=25)
ax.legend(title_fontsize='18', fontsize='25', loc='upper left')

plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #D) Clientes

# COMMAND ----------

# MAGIC %md
# MAGIC ##i. Ejemplos

# COMMAND ----------

l_no_vinculados = [5124078, 6620751, 6371759]
output[(output['Target_Cabecera'].isin(l_no_vinculados)) & (output['Target_Periodo'] == 202311)].display()

# COMMAND ----------

var_tiers = ['Td_deuda_sf_avg3m', 'Td_porc_sow', 'Td_aum_bci', 'Td_saldo_vista', 'Td_mto_trx_p_bci', 'Td_mto_trx_r_bci', 'Td_n_inter']
df_tiers[(df_tiers['col_original'].isin(var_tiers))&(df_tiers['periodo'] == 202311)&(df_tiers['segmento'] == 'DIRECTO CORE')&(df_tiers['col_original'] == 'Td_n_inter')][['segmento','col_original', 'periodo', 'tier', 'Valor_max', 'Valor_min']].display()
#df_tiers[(df_tiers['col_original'].isin(var_tiers))][['segmento','col_original', 'periodo', 'tier', 'Valor_max']].display()

# COMMAND ----------

# MAGIC %md
# MAGIC # E) Graficos

# COMMAND ----------

# MAGIC %md
# MAGIC ##i) Tiers

# COMMAND ----------

df_bars = spark.sql("""
                      select
                        inr.Target_segmento as Segmento,
                        inr.Principalidad   as Principalidad,
                        MEDIAN(inr.Td_saldo_vista) as `Saldo Vista`,
                        MEDIAN(inr.Tier_Td_saldo_vista) as `Tier Saldo Vista`,
                        MEDIAN(inr.Td_aum_bci)/1000000 as `AUM`,
                        MEDIAN(inr.Tier_Td_aum_bci) as `Tier AUM`,
                        MEDIAN(inr.Td_porc_sow) as `SOW`,
                        MEDIAN(inr.Tier_Td_porc_sow) as `Tier SOW`,
                        MEDIAN(inr.Te_n_hh) as `N HH`,
                        MEDIAN(inr.Tier_Te_n_hh) as `Tier N HH`,
                        MEDIAN(inr.Td_n_inter) as `Interacciones`,
                        MEDIAN(inr.Tier_Td_n_inter) as `Tier Interacciones`
                    FROM t_pdlb_se_output_2 inr
                    group by 1, 2
                    """).toPandas()

plt.rcParams['font.size'] = 20

# Creamos una grilla 2x2 para los subplots
fig, axs = plt.subplots(2, 2, figsize=(20, 10))

# Para cada valor creamos un dataframe pivot y un heatmap
values = ['Tier Saldo Vista', 'Tier AUM', 'Tier SOW', 'Tier Interacciones']
for ax, value in zip(axs.flatten(), values):
    df_bars2 = df_bars.pivot(index='Segmento', columns='Principalidad', values=value)
    sns.heatmap(df_bars2, cmap="YlGnBu", annot=True, fmt=".0f", linewidths=.5, annot_kws={"size": 14}, cbar=False, ax=ax)
    ax.set_title(value, fontsize=20) # Añade título al subplot
    ax.set_xlabel('', fontsize=20)
    ax.set_ylabel('')
    ax.tick_params(axis='x', labelsize=20)
    ax.tick_params(axis='y', labelsize=20)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #F) Aplicaciones

# COMMAND ----------

# MAGIC %md
# MAGIC ##i) AUM Potencial

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace table analytics_inversiones.t_pdlb_se_aum_potencial as (
# MAGIC SELECT 
# MAGIC   df.*,
# MAGIC   CASE 
# MAGIC     WHEN df.tier_td_aum_bci < 5 THEN tiers.valor_max
# MAGIC     ELSE df.AUM
# MAGIC   END  as AUM_1,
# MAGIC   tiers_max.valor_max as AUM_Potencial,
# MAGIC   CASE 
# MAGIC     WHEN df.AUM > tiers_max.valor_max THEN df.AUM
# MAGIC     ELSE tiers_max.valor_max
# MAGIC   END  as AUM_Potencial_Corregido,
# MAGIC   CASE 
# MAGIC     WHEN df.tier_td_aum_bci < 3 THEN tiers_3.valor_max
# MAGIC     ELSE df.AUM
# MAGIC   END  as AUM_level_3
# MAGIC FROM t_pdlb_se_output_2 df
# MAGIC left join t_pdlb_se_tiers tiers
# MAGIC   on tiers.col_original = 'Td_aum_bci'
# MAGIC   and tiers.periodo = df.target_periodo
# MAGIC   and tiers.segmento = df.target_segmento
# MAGIC   and  
# MAGIC   CASE 
# MAGIC     WHEN df.tier_td_aum_bci < 5 THEN  df.tier_td_aum_bci + 1
# MAGIC     ELSE df.tier_td_aum_bci
# MAGIC   END = tiers.tier  
# MAGIC
# MAGIC left join t_pdlb_se_tiers tiers_max
# MAGIC   on tiers_max.col_original = 'Td_aum_bci'
# MAGIC   and tiers_max.periodo = df.target_periodo
# MAGIC   and tiers_max.segmento = df.target_segmento
# MAGIC   and tiers_max.tier = 4
# MAGIC
# MAGIC left join t_pdlb_se_tiers tiers_3
# MAGIC   on tiers_max.col_original = 'Td_aum_bci'
# MAGIC   and tiers_max.periodo = df.target_periodo
# MAGIC   and tiers_max.segmento = df.target_segmento
# MAGIC   and tiers_max.tier = 3
# MAGIC
# MAGIC where target_periodo = 202311)
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   Target_Segmento as Segmento,
# MAGIC   COUNT(DISTINCT Target_Cabecera) as N_cabecera,
# MAGIC   SUM(AUM)       / 1000000000 as `AUM`,        
# MAGIC   (SUM(AUM_1)) / 1000000000   as `AUM 1-Tier`,
# MAGIC   (SUM(AUM_Potencial)) / 1000000000   as `AUM Potencial`,
# MAGIC   CASE WHEN (SUM(AUM)) / (SUM(AUM_Potencial)) > 1 THEN 1 ELSE 0 END as `Vinculacion Inversiones`
# MAGIC FROM analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   Target_Segmento as Segmento,
# MAGIC   SUM(AUM)       / 1000000000 as `AUM`,        
# MAGIC   (SUM(AUM_Potencial)) / 1000000000   as `AUM Potencial`,
# MAGIC   SUM(AUM) / SUM(AUM_Potencial) as `Vinculacion Inversiones`, 
# MAGIC   MEDIAN(cast(AUM as float) / cast(AUM_Potencial as float)) as `Vinculacion Inversiones`
# MAGIC FROM analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1

# COMMAND ----------

# MAGIC %md
# MAGIC ####Graficando con AUM a 5

# COMMAND ----------

# MAGIC %md
# MAGIC df_bars = spark.sql("""
# MAGIC                     SELECT 
# MAGIC                       Target_Segmento as Segmento,
# MAGIC                       SUM(AUM)       / 1000000000 as `AUM`,        
# MAGIC                       (SUM(AUM_1)) / 1000000000   as `AUM 1-Tier`,
# MAGIC                       (SUM(AUM_Potencial)) / 1000000000   as `AUM Potencial`,
# MAGIC                       (SUM(AUM_level_3)) / 1000000000   as `AUM 3-Tier`
# MAGIC                     FROM analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC                     --where Target_Segmento <> 'FO'
# MAGIC                     GROUP BY 1
# MAGIC                     ORDER BY 1
# MAGIC                       """).toPandas()
# MAGIC
# MAGIC my_palette = ['#007ed2', '#009539', '#0360a0']
# MAGIC id_vars = 'Segmento'
# MAGIC
# MAGIC # configurar nuestro dataset
# MAGIC df_bars_long = df_bars.melt(id_vars=id_vars, value_vars=['AUM', 'AUM Potencial'])
# MAGIC df_melted_grouped = df_bars_long.groupby([id_vars, 'variable']).sum().reset_index()
# MAGIC
# MAGIC # Crear la figura y los ejes
# MAGIC fig, axs = plt.subplots(2, 1, sharex='col', gridspec_kw={'height_ratios': [1, 3]}, figsize=(20, 12))
# MAGIC
# MAGIC # Dibujar las parcelas
# MAGIC sns.barplot(data=df_melted_grouped, x=id_vars, y='value', hue='variable', ax=axs[0], ci=None, palette=my_palette)
# MAGIC sns.barplot(data=df_melted_grouped, x=id_vars, y='value', hue='variable', ax=axs[1], ci=None, palette=my_palette)
# MAGIC
# MAGIC # Configurar los ticks de los ejes y ocultar las espinitas
# MAGIC axs[0].set_ylim(80000, 90000)
# MAGIC axs[1].set_ylim(0, 40000)
# MAGIC
# MAGIC axs[0].set_xticks([])
# MAGIC axs[0].spines['bottom'].set_visible(False)
# MAGIC axs[1].spines['top'].set_visible(False)
# MAGIC
# MAGIC # Crear las diagonales en los ejes partidos
# MAGIC d = 0.01
# MAGIC kwargs = dict(color='k', clip_on=False)
# MAGIC axs[0].plot((-d, +d), (-d, +d), transform=axs[0].transAxes, **kwargs)
# MAGIC axs[0].plot((1 - d, 1 + d), (-d, +d), transform=axs[0].transAxes, **kwargs)
# MAGIC kwargs.update(transform=axs[1].transAxes)
# MAGIC axs[1].plot((-d, +d), (1 - d, 1 + d), **kwargs)
# MAGIC axs[1].plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)
# MAGIC
# MAGIC # Anotar valores en las barras
# MAGIC for ax in axs:
# MAGIC     for p in ax.patches:
# MAGIC         ax.annotate('%.0f' % p.get_height(), 
# MAGIC                     (p.get_x() + p.get_width() / 2., p.get_height()), 
# MAGIC                     ha = 'center', 
# MAGIC                     va = 'center', 
# MAGIC                     xytext = (0, 10), 
# MAGIC                     textcoords = 'offset points')
# MAGIC
# MAGIC # Configurar las leyendas
# MAGIC axs[1].legend(title_fontsize='25', fontsize='25', loc='upper left')
# MAGIC axs[1].legend().remove()
# MAGIC # Eliminar los nombres de los ejes en el primer gráfico
# MAGIC axs[0].set_xlabel('')
# MAGIC axs[0].set_ylabel('')
# MAGIC
# MAGIC # Poner los nombres de los ejes en el segundo gráfico
# MAGIC axs[1].set_xlabel('')
# MAGIC axs[1].set_ylabel('')
# MAGIC
# MAGIC # Establecer las etiquetas del eje x en el gráfico inferior
# MAGIC #axs[1].set_xticklabels(df_melted_grouped['Segmento'].unique(), fontsize=25)
# MAGIC
# MAGIC plt.show()
# MAGIC

# COMMAND ----------

df_bars = spark.sql("""
                    WITH percentiles AS (
                        SELECT DISTINCT 
                          Target_Segmento, 
                          percentile_approx(AUM, 1) OVER (PARTITION BY Target_Segmento) as percentile_975
                        FROM analytics_inversiones.t_pdlb_se_aum_potencial
                    )

                    SELECT 
                      t.Target_Segmento as Segmento,
                      SUM(t.AUM)       / 1000000000 as `AUM`,        
                      (SUM(t.AUM_Potencial_Corregido)) / 1000000000   as `AUM Potencial`
                    FROM analytics_inversiones.t_pdlb_se_aum_potencial t
                    JOIN percentiles p 
                        ON p.Target_Segmento = t.Target_Segmento
                    WHERE 
                        t.AUM <= p.percentile_975
                        and t.Target_Periodo = 202311
                    GROUP BY 1
                    ORDER BY 1
                      """).toPandas()
my_palette = ['#007ed2', '#009539', '#0360a0']
id_vars = 'Segmento'
font_size = 25

# configurar nuestro dataset
df_bars_long = df_bars.melt(id_vars=id_vars, value_vars=['AUM', 'AUM Potencial'])
df_melted_grouped = df_bars_long.groupby([id_vars, 'variable']).sum().reset_index()

# Crear la figura y los ejes
fig, ax = plt.subplots(figsize=(20, 12))

# Dibujar las parcelas
sns.barplot(data=df_melted_grouped, x=id_vars, y='value', hue='variable', ax=ax, ci=None, palette=my_palette)

# Anotar valores en las barras
for p in ax.patches:
    ax.annotate('%.0f' % p.get_height(), 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha = 'center', 
                va = 'center', 
                xytext = (0, 10), 
                textcoords = 'offset points')

# Configurar las leyendas
ax.legend(title_fontsize='25', fontsize='25', loc='upper left')

# Poner los nombres de los ejes en el gráfico
ax.set_xlabel('')
ax.set_ylabel('')

# Establecer las etiquetas del eje x en el gráfico
ax.tick_params(axis='y', labelsize=font_size)
ax.tick_params(axis='x', labelsize=font_size)
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH percentiles AS (
# MAGIC     SELECT DISTINCT 
# MAGIC       Target_Segmento, 
# MAGIC       percentile_approx(AUM, 1) OVER (PARTITION BY Target_Segmento) as percentile_975
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC )
# MAGIC
# MAGIC SELECT 
# MAGIC   t.Target_Segmento as Segmento,
# MAGIC   SUM(t.AUM)       / 1000000000 as `AUM`,        
# MAGIC   (SUM(t.AUM_Potencial_Corregido)) / 1000000000   as `AUM Potencial`,
# MAGIC   SUM(t.AUM) / SUM(t.AUM_Potencial_Corregido)   as `SOW Inv`
# MAGIC FROM analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC LEFT JOIN percentiles p 
# MAGIC     ON p.Target_Segmento = t.Target_Segmento
# MAGIC WHERE 
# MAGIC     t.AUM <= p.percentile_975
# MAGIC     and t.Target_Periodo = 202311
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1

# COMMAND ----------

# MAGIC %md
# MAGIC ##ii) Vinculacion por Banquero

# COMMAND ----------

import matplotlib.ticker as mticker
fig, ax = plt.subplots(figsize=(13,8))
my_palette = ['#007ed2', '#0360a0', '#009539']

df_bars = spark.sql("""
                    SELECT 
                      Target_Banquero as Banquero,
--                      MEDIAN(Vinculacion_tier3)  as `Vinculacion`,
                      SUM(Inr)/SUM(Inr_tier3)   as `Vinculacion`
                    FROM t_pdlb_se_output_2
                    GROUP BY 1
                    ORDER BY 2 ASC
                      """).toPandas()

# Usamos el dataframe ordenado para crear el gráfico
bars = ax.bar(df_bars['Banquero'], df_bars['Vinculacion'], color='#007ed2')

# Función para poner etiquetas en las barras
def autolabel(bars):
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.0%}',  # Redondeamos a un entero y lo mostramos como porcentaje
                ha='center', va='bottom', fontsize=14)  

autolabel(bars)  # Llamamos a la función para añadir etiquetas encima de cada barra
plt.axhline(y=0.12, color='black', linestyle='--')  # Agregamos una linea horizontal en el 20%
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))  # Y como porcentaje
plt.xticks(rotation=90)
plt.show()

# COMMAND ----------

import matplotlib.ticker as mticker
my_palette = ['#007ed2', '#0360a0', '#009539']

# tamaño de la fuente a utilizar
font_size = 16

df_bars = spark.sql("""
                    SELECT 
                      vinc.Target_Banquero as Banquero,
                      AVG(vinc.Vinculacion_tier3)  as `Vinculacion Banco`,
                      AVG(cast(aum.AUM as float) / cast(aum.AUM_Potencial_Corregido as float)) as `SOW Inversiones`
                    FROM t_pdlb_se_output_2 vinc
                    left join analytics_inversiones.t_pdlb_se_aum_potencial aum
                      on aum.Target_Cabecera = vinc.target_cabecera
                    GROUP BY 1
                    ORDER BY 2 ASC
                      """).toPandas()

# Tamaño de la figura
fig, ax = plt.subplots(figsize=(13,8))

# Creamos un rango numérico para desplazar las barras
x = np.arange(len(df_bars['Banquero']))

# Ancho de las barras
bar_width = 0.35

# Creamos las barras
bars_vinc = ax.bar(x - bar_width / 2, df_bars['Vinculacion Banco'], bar_width, label='Vinculacion Banco', color='#007ed2')
bars_sow = ax.bar(x + bar_width / 2, df_bars['SOW Inversiones'], bar_width, label='SOW Inversiones', color='#c9101c')

# Función para poner etiquetas en las barras
def autolabel(bars, arriba):
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height+arriba,
                f'{height:.0%}',  # Redondeamos a un entero y lo mostramos como porcentaje
                ha='center', va='bottom', fontsize=font_size, color='#007ed2') 

# Llamamos a la función para añadir etiquetas
autolabel(bars_vinc, 0.01)
autolabel(bars_sow, 0)

# Ajustamos los limites y etiquetas del eje x
ax.set_xticks(x)
ax.set_xticklabels(df_bars['Banquero'], fontsize=font_size)

# Añadimos una leyenda
ax.legend(fontsize=font_size)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))  # Y como porcentaje
ax.tick_params(axis='y', labelsize=font_size)
plt.xticks(rotation=90, fontsize=font_size)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC                     SELECT 
# MAGIC                       Target_Banquero as Banquero,
# MAGIC --                      MEDIAN(Vinculacion_tier3)  as `Vinculacion`,
# MAGIC                       SUM(Inr)/SUM(Inr_tier3)   as `Vinculacion`
# MAGIC                     FROM t_pdlb_se_output_2
# MAGIC                     GROUP BY 1
# MAGIC                     ORDER BY 2 ASC

# COMMAND ----------

# MAGIC %md
# MAGIC ##iii) Campañas y Estrategia

# COMMAND ----------

cabeceras = """
SELECT * FROM DL_BP_BPriv.WM_CABECERAS_BPR_TEST
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", 'Bancobci2024.') \
    .option("numPartitions", 8) \
    .load()


df.createOrReplaceTempView("t_pdlb_wm_cabeceras_bpr")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC     CASE WHEN Vinculacion_tier3 > 0.22 then 1 else 0 end as Vinculacion,
# MAGIC     principalidad,
# MAGIC     COUNT(DISTINCT Target_Cabecera) as N_HH,
# MAGIC     COUNT(DISTINCT cab.rut) as N_clientes
# MAGIC FROM t_pdlb_se_output_2 vinc
# MAGIC left join t_pdlb_wm_cabeceras_bpr cab
# MAGIC   on cab.RUT_CABECERA = vinc.target_cabecera
# MAGIC where target_periodo = 202311 
# MAGIC group by 1, 2;

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from t_pdlb_se_output_2

# COMMAND ----------

# MAGIC %md
# MAGIC ##iv) Reciprocidad

# COMMAND ----------

df_heat = spark.sql("""
                      select
                        inr.Target_Segmento     as Segmento,
                        inr.Target_Cabecera     as Cabecera,
                        inr.Principalidad       as Principalidad,
                        inr.Tier_Td_saldo_vista as `Tier Saldo Vista`,
                        inr.Tier_Td_aum_bci     as `Tier AUM`,
                        inr.Tier_Td_porc_sow    as `Tier SOW`
                    FROM t_pdlb_se_output_2 inr
                    where inr.target_periodo=202311
                    """).toPandas()

# Para cada valor creamos un dataframe pivot y un heatmap
def heatmapFunc(df, row, columns, values, function, title, ax, label_size=20, axis_title=("x", "y"), range=(0,200)):
  df_out = df.pivot_table(index=row, columns=columns, values=values, aggfunc=function)
  plot = sns.heatmap(df_out, cmap="YlGnBu", annot=True, fmt=".0f", linewidths=.5, annot_kws={"size": label_size}, cbar=False, vmax=range[1], vmin=range[0], ax=ax)
  #plot.set_title(title, fontsize=label_size) 
  plot.set_xlabel(axis_title[0], fontsize=label_size)
  plot.set_ylabel(axis_title[1], fontsize=label_size)
  plot.tick_params(axis='x', labelsize=label_size)
  plot.tick_params(axis='y', labelsize=label_size)

fig, axs = plt.subplots(1, 1, figsize= (14,10))
heatmapFunc(df_heat, "Tier AUM", "Tier SOW", "Cabecera", "count", "Reciprocidad HH", axs, axis_title=("Tier AUM", "Tier SOW"),  label_size=30, range=(0,100))
plt.tight_layout()
plt.show()

# COMMAND ----------

fig, axs = plt.subplots(2, 2, figsize= (34,20))
heatmapFunc(df_heat[df_heat['Segmento'] == 'FO'], "Tier AUM", "Tier SOW", "Cabecera", "count", "Reciprocidad FO", axs[3//2, 3%2], axis_title=("Tier AUM", "Tier SOW"),  label_size=30, range=(0,100))
heatmapFunc(df_heat[df_heat['Segmento'] == 'DIRECTO UPPER'], "Tier AUM", "Tier SOW", "Cabecera", "count", "Reciprocidad Directo Upper", axs[1//2, 1%2], axis_title=("Tier AUM", "Tier SOW"),  label_size=30, range=(0,100))
heatmapFunc(df_heat[df_heat['Segmento'] == 'DIRECTO CORE'], "Tier AUM", "Tier SOW", "Cabecera", "count", "Reciprocidad Directo Core", axs[2//2, 2%2], axis_title=("Tier AUM", "Tier SOW"),  label_size=30, range=(0,100))
heatmapFunc(df_heat[df_heat['Segmento'] == 'AFLUENTE'], "Tier AUM", "Tier SOW", "Cabecera", "count", "Reciprocidad Afluente", axs[0//2, 0%2], axis_title=("Tier AUM", "Tier SOW"),  label_size=30, range=(0,100))

fig.subplots_adjust(wspace=0.2, hspace=0.3)
#plt.tight_layout()
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC ##K) Potencial CP - Telaraña

# COMMAND ----------

var_accionables = ['Tier_Td_porc_sow', 'Tier_Td_aum_bci', 'Tier_Td_saldo_vista', 'Tier_Td_n_inter', 'Tier_Td_mto_trx_p_bci', 'Tier_Td_mto_trx_p_bci']

df = spark.sql("""
select
  Target_Cabecera,
  Tier_Td_porc_sow  as `Sow`,
  Tier_Td_aum_bci   as `AUM`,
  Tier_Td_mto_trx_r_bci      as `Monto Recibido`,
  Tier_Td_mto_trx_p_bci      as `Monto Pagado`,
  Tier_Td_saldo_vista as `Saldo Vista`,
  Tier_Td_n_inter     as `Interacciones`
FROM t_pdlb_se_output_2 inr
where 
  inr.target_cabecera = 6620751
  and inr.target_periodo = 202311
""").toPandas()

# Definir los ángulos que corresponden a cada eje
angles = [n / float(len(df.columns[1:])) * 2 * np.pi for n in range(len(df.columns[1:]))]
angles += angles[:1]

sns.set(font_scale=1.5, font=prop.get_name(), style = 'white')

# Inicializar el gráfico
plt.figure(figsize=(6, 6), dpi=80, facecolor='white', edgecolor='w')
ax = plt.subplot(111, polar=True)

# Dibujar el gráfico para la única fila de df.
values = df.iloc[0,1:].values.flatten().tolist()
values += values[:1]
ax.plot(angles, values, linewidth=1, linestyle='solid', color='blue') # Ajuste el color a azul

# Dibujar una línea con el valor máximo por cada variable
max_values = [5 for col in df.columns[1:]]
max_values += max_values[:1]
#ax.plot(angles, max_values, linewidth=1, linestyle='solid', color='red') # Ajuste el color a rojo 

# Dibujar para cada variable el tier 1
tier_plus_one = [(df[col]+1 if col != 'Estructura' else df[col]) for col in df.columns[1:]]
tier_plus_one += tier_plus_one[:1]
ax.plot(angles, tier_plus_one, linewidth=1, linestyle='solid', color='red') # Ajuste el color a rojo 

for angle, value in zip(angles, values):
    ax.annotate(str(value), xy=(angle, value), textcoords="offset points", xytext=(0,10), ha='center')


# Configuración de los ejes
plt.xticks(angles[:-1], df.columns[1:], color='black', size=20) 
plt.yticks([1,2,3,4,5], ['1','2','3','4','5'], color='grey', size=20)
plt.ylim(0, 5) # El límite inferior se establece en 0

plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC #G) Anexos

# COMMAND ----------

# MAGIC %md
# MAGIC ##ii) Boxplot Vinculacion Banquero

# COMMAND ----------

df_boxplot = spark.sql("""
                       select
                        Target_Banquero   as `Banquero`,
                        CASE WHEN Vinculacion_tier3 > 1 THEN 1 ELSE Vinculacion_tier3 END as `Vinculacion`
                      from t_pdlb_se_output_2
                      where target_periodo = 202311
                      """).toPandas()

# Calcular las medianas de cada grupo
my_palette = sns.color_palette("coolwarm", 3)
medians = df_boxplot.groupby(['Banquero'])['Vinculacion'].median().sort_values()

sns.set(font_scale=1.5, font=prop.get_name(), style = 'white')
plt.figure(figsize=(15,10))
ax = sns.boxplot(data=df_boxplot, x='Banquero', y='Vinculacion', order=medians.index, color='#007ed2')
plt.axhline(y=0.10, color='black', linestyle='--') 
plt.title('Boxplot de Vinculación por Banquero')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##ii) Histograma AUM

# COMMAND ----------

df = spark.sql("""
                select
                  Target_AUM as `AUM (Logaritmo Base 10)`
                from t_pdlb_se_output_2
                  where target_periodo = 202311 
                        and principalidad = 1
                        and Target_AUM > 0
                        and Target_Segmento = 'DIRECTO UPPER'
                  """).toPandas()

fig, axs = plt.subplots(1,1, figsize=(20,15))
my_palette = ['#007ed2', '#009539', '#0360a0']

axs = sns.histplot(data=df, x="AUM (Logaritmo Base 10)", kde=True, alpha=0.5, color = '#0360a0')
percentiles = np.percentile(df['AUM (Logaritmo Base 10)'], [20, 40, 60, 80, 100])

for p in percentiles:
  axs.axvline(p, c = '#009539', linewidth = 2, linestyle = 'dashed')
  axs.set_ylabel("")

# COMMAND ----------

# MAGIC %md
# MAGIC #H) Cuadrantes BPR 

# COMMAND ----------

# MAGIC %sql 
# MAGIC
# MAGIC select * from analytics_inversiones.t_pdlb_se_aum_potencial

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Target_Segmento   as  Segmento,
# MAGIC   Target_Cabecera   as  Cabecera,
# MAGIC   Target_AUM        as  `AUM (log10)`,
# MAGIC   AUM               as AUM,
# MAGIC   AUM_Potencial_Corregido as `AUM Potencial`,
# MAGIC   CASE 
# MAGIC     WHEN AUM_Potencial_Corregido - exp(aum.Te_patrimonio) < 0 THEN 0 
# MAGIC     ELSE AUM_Potencial_Corregido - exp(aum.Te_patrimonio)
# MAGIC   END AS `AUM Potencial Liquido`,
# MAGIC   AUM / AUM_Potencial_Corregido as `SOW Inversiones`,
# MAGIC   Td_porc_sow as `SOW Deuda`,
# MAGIC   cast(INR as float) / cast(INR_tier3 as float) as `Vinculacion Banco`
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial aum

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Target_Segmento   as  Segmento,
# MAGIC   Target_Cabecera   as  Cabecera,
# MAGIC   AUM        as  `AUM`,
# MAGIC   AUM_Potencial as `AUM Potencial`,
# MAGIC   CASE 
# MAGIC     WHEN AUM_Potencial - exp(aum.Te_patrimonio) < 0 THEN 0 
# MAGIC     ELSE  AUM_Potencial - exp(aum.Te_patrimonio)
# MAGIC   END AS `AUM Potencial Liquido`,
# MAGIC   AUM / AUM_Potencial as `SOW Inversiones`,
# MAGIC   Td_porc_sow as `SOW Deuda`,
# MAGIC   cast(INR as float) / cast(INR_tier3 as float) as `Vinculacion Banco`
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial aum

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Target_Segmento   as  Segmento,
# MAGIC   Target_Cabecera   as  Cabecera,
# MAGIC   AUM        as  `AUM`,
# MAGIC   AUM_Potencial as `AUM Potencial`,
# MAGIC   CASE 
# MAGIC     WHEN AUM_Potencial - exp(aum.Te_patrimonio) < 0 THEN 0 
# MAGIC     ELSE  AUM_Potencial - exp(aum.Te_patrimonio)
# MAGIC   END AS `AUM Potencial Liquido`,
# MAGIC   AUM / aum.AUM_Potencial_Corregido as `SOW Inversiones`,
# MAGIC   Td_porc_sow as `SOW Deuda`,
# MAGIC   cast(INR as float) / cast(INR_tier3 as float) as `Vinculacion Banco`
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial aum

# COMMAND ----------

# MAGIC %sql
# MAGIC select mean(Vinculacion_tier3)
# MAGIC , median(Vinculacion_tier3)
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial

# COMMAND ----------

df_scatter = spark.sql("""
select 
  Target_Segmento   as  Segmento,
  Target_Cabecera   as  Cabecera,
  AUM        as  `AUM`,
  AUM_Potencial as `AUM Potencial`,
  CASE 
    WHEN AUM_Potencial - exp(aum.Te_patrimonio) < 0 THEN 0 
    ELSE  AUM_Potencial - exp(aum.Te_patrimonio)
  END AS `AUM Potencial Liquido`,
  AUM / aum.AUM_Potencial_Corregido as `SOW Inversiones`,
  Td_porc_sow as `SOW Deuda`,
  cast(INR as float) / cast(INR_tier3 as float) as `Vinculacion Banco`
from analytics_inversiones.t_pdlb_se_aum_potencial aum
                      """).toPandas()

font_size = 30
plt.rcParams['font.size'] = font_size


# Para cada valor creamos un scatterplot
values = ['SOW Deuda', 'Vinculacion Banco']

# Creamos una grilla 1x2 para los subplots
fig, axs = plt.subplots(1, 2, figsize=(25, 10))
for ax, value in zip(axs.flatten(), values):
    sns.scatterplot(x=value, y="SOW Inversiones", data=df_scatter, ax=ax)
    ax.set_xlabel(value, fontsize=font_size)
    ax.set_ylabel("SOW Inversiones", fontsize=font_size)
    ax.tick_params(axis='x', labelsize=font_size)
    ax.tick_params(axis='y', labelsize=font_size)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   CASE 
# MAGIC     WHEN AUM / aum.AUM_Potencial_Corregido <= 0.3 THEN "SOW Inv Bajo" 
# MAGIC     ELSE "SOW Inv Alto" END as SOW_INV,
# MAGIC   CASE WHEN aum.Td_porc_sow <= 0.3 THEN "SOW Deuda Bajo" ELSE "SOW Deuda Alto" END as SOW_deu,
# MAGIC   CASE WHEN cast(INR as float) / cast(INR_tier3 as float) <= 0.3 THEN "Vinculacion Baja" ELSE "Vinculacion Alta" END as `Vinc`,
# MAGIC   aum.Target_Cabecera
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial aum

# COMMAND ----------

# MAGIC %md
# MAGIC ###i) Seaborn

# COMMAND ----------

df_scatter = spark.sql("""
                        select 
                        Target_Segmento   as  Segmento,
                        Target_Cabecera   as  Cabecera,
                        Target_AUM        as  `AUM (log10)`,
                        AUM               as AUM,
                        AUM_Potencial_Corregido as `AUM Potencial`,
                        log10(AUM_Potencial_Corregido) as `AUM Potencial (log10)`,
                        CASE 
                          WHEN log10(AUM_Potencial_Corregido) - aum.Te_patrimonio < 0 THEN 0 
                          ELSE log10(AUM_Potencial_Corregido) - aum.Te_patrimonio
                        END AS `AUM Potencial Liquido (log10)`,
                        AUM / AUM_Potencial_Corregido as `SOW Inversiones`,
                        Td_porc_sow as `SOW Deuda`,
                        cast(INR as float) / cast(INR_tier3 as float) as `Vinculacion Banco`
                      from analytics_inversiones.t_pdlb_se_aum_potencial aum
                      """).toPandas()

font_size = 30
plt.rcParams['font.size'] = font_size


# Para cada valor creamos un scatterplot
values = ['AUM Potencial (log10)', 'AUM Potencial Liquido (log10)']

# Creamos una grilla 1x2 para los subplots
fig, axs = plt.subplots(1, 2, figsize=(25, 13))
for ax, value in zip(axs.flatten(), values):
    sns.scatterplot(x="SOW Inversiones", y=value, hue="Segmento", data=df_scatter, ax=ax)
    ax.set_title(value, fontsize=font_size) # Añade título al subplot
    ax.set_xlabel('SOW Inversiones', fontsize=font_size)
    ax.set_ylabel(value, fontsize=font_size)
    ax.tick_params(axis='x', labelsize=font_size)
    ax.tick_params(axis='y', labelsize=font_size)
    if value == 'AUM Potencial (log10)':
      ax.set_ylim([8, 12])
    else:
       ax.set_ylim([0, 6])
plt.tight_layout()
plt.show()

# COMMAND ----------

# Creamos una grilla 1x2 para los subplots
fig, axs = plt.subplots(1, 2, figsize=(25, 13))
for ax, value in zip(axs.flatten(), values):
    sns.scatterplot(x="SOW Deuda", y=value, hue="Segmento", data=df_scatter, ax=ax)
    ax.set_title(value, fontsize=font_size) # Añade título al subplot
    ax.set_xlabel('SOW Deuda', fontsize=font_size)
    ax.set_ylabel(value, fontsize=font_size)
    ax.tick_params(axis='x', labelsize=font_size)
    ax.tick_params(axis='y', labelsize=font_size)
    if value == 'AUM Potencial (log10)':
      ax.set_ylim([8, 12])
    else:
       ax.set_ylim([0, 6])
plt.tight_layout()
plt.show()

# COMMAND ----------

# Creamos una grilla 1x2 para los subplots
fig, axs = plt.subplots(1, 2, figsize=(25, 13))
for ax, value in zip(axs.flatten(), values):
    sns.scatterplot(x="Vinculacion Banco", y=value, hue="Segmento", data=df_scatter, ax=ax)
    ax.set_title(value, fontsize=font_size) # Añade título al subplot
    ax.set_xlabel('Vinculacion BCI', fontsize=font_size)
    ax.set_ylabel(value, fontsize=font_size)
    ax.tick_params(axis='x', labelsize=font_size)
    ax.tick_params(axis='y', labelsize=font_size)
    if value == 'AUM Potencial (log10)':
      ax.set_ylim([8, 12])
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #I) Medidas de Vinculacion e AUM

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC --    inr.target_segmento,
# MAGIC SUM(inr.INR),
# MAGIC SUM(inr.INR_tier3),
# MAGIC     cast(SUM(inr.INR) as float) / cast(SUM(inr.INR_tier3) as float) as Vinculacion,
# MAGIC     MEDIAN(inr.Vinculacion_tier3)     as `Mediana de Vinculacion`,
# MAGIC     AVG(inr.Vinculacion_tier3)        as `Promedio de Vinculacion`
# MAGIC FROM t_pdlb_se_output_2 inr
# MAGIC --group by 1;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   Target_Segmento as Segmento,
# MAGIC   SUM(AUM)       / 1000000000 as `AUM`,
# MAGIC   (SUM(AUM_Potencial_Corregido)) / 1000000000   as `AUM Potencial`,
# MAGIC   SUM(AUM) / SUM(AUM_Potencial) as `SOW Inversiones`, 
# MAGIC   MEDIAN(cast(AUM as float) / cast(AUM_Potencial as float)) as `Mediana SOW Inversiones`,
# MAGIC   AVG(cast(AUM as float) / cast(AUM_Potencial as float)) as `Promedio SOW Inversiones`
# MAGIC FROM analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1

# COMMAND ----------

df_bars = spark.sql("""
                      select
                        Target_segmento as Segmento,
                        Principalidad   as Principalidad,
                        AVG(cast(AUM as float) / cast(AUM_Potencial_Corregido as float)) as SOW
                    FROM analytics_inversiones.t_pdlb_se_aum_potencial
                    group by 1, 2
                    """).toPandas()

df_bars2 = df_bars.pivot(index='Segmento', columns='Principalidad', values='SOW')
plt.figure(figsize=(8,7))
heatmap = sns.heatmap(df_bars2, cmap="YlGnBu", annot=True,fmt=".1%", linewidths=.5, annot_kws={"size": 25}, cbar=False)
heatmap.set_ylabel('')
heatmap.tick_params(axis='x', labelsize=25)
heatmap.tick_params(axis='y', labelsize=25)
heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=25, rotation=0)
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   Target_Segmento,
# MAGIC   count(*)
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC where AUM = AUM_Potencial
# MAGIC group by 1

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC AUM_Potencial,
# MAGIC count(*)
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC group by 1;

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Target_Segmento,
# MAGIC   SUM(cast(AUM as float))                      as AUM,
# MAGIC   SUM(cast(AUM_Potencial_Corregido as float)) as AUM_Potencial,
# MAGIC   SUM(cast(AUM as float))  / SUM(cast(AUM_Potencial_Corregido as float)) as SOW_Inversiones,
# MAGIC   SUM(cast(AUM as float))  / SUM(cast(AUM_Potencial_Corregido as float)) as SOW_Inversiones_Corregido
# MAGIC from analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC group by 1;

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH percentiles AS (
# MAGIC     SELECT Target_Segmento, 
# MAGIC            percentile_approx(AUM, 0.975) OVER (PARTITION BY Target_Segmento) as percentile_975
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC )
# MAGIC
# MAGIC SELECT 
# MAGIC     t.Target_Segmento as Segmento,
# MAGIC     COUNT(DISTINCT Target_cabecera) as N_HH,
# MAGIC     MEDIAN(t.AUM) / 1000000 as `Mediana AUM`,
# MAGIC     MEDIAN(t.AUM_Potencial_Corregido) / 1000000 as `Mediana AUM`,
# MAGIC     SUM(t.AUM_Potencial_Corregido) / 1000000 AS `AUM Potencial`,
# MAGIC     SUM(t.AUM) / 1000000 AS `AUM`,
# MAGIC     SUM(t.AUM) / SUM(t.AUM_Potencial_Corregido) AS `SOW Inversiones`, 
# MAGIC     MEDIAN(cast(t.AUM as float) / cast(t.AUM_Potencial_Corregido as float)) AS `Median SOW Inversiones`,
# MAGIC     AVG(cast(t.AUM as float) / cast(t.AUM_Potencial_Corregido as float)) AS `Promedio SOW Inversiones`
# MAGIC FROM 
# MAGIC     analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC JOIN percentiles p 
# MAGIC     ON p.Target_Segmento = t.Target_Segmento
# MAGIC WHERE 
# MAGIC     t.AUM <= p.percentile_975
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH percentiles AS (
# MAGIC     SELECT Target_Segmento, 
# MAGIC            percentile_approx(Target_AUM, 0.975) OVER (PARTITION BY Target_Segmento) as percentile_975
# MAGIC     FROM analytics_inversiones.t_pdlb_vinculacion_tablon_bpr
# MAGIC )
# MAGIC SELECT 
# MAGIC   t.Target_Segmento,
# MAGIC   COUNT(DISTINCT t.Target_Cabecera) as Cabecera,
# MAGIC   pow(10, MEDIAN(t.Target_AUM)) / 1000000,
# MAGIC   SUM(pow(10, t.Target_AUM)) / 1000000000
# MAGIC FROM analytics_inversiones.t_pdlb_vinculacion_tablon_bpr t
# MAGIC JOIN percentiles p 
# MAGIC     ON p.Target_Segmento = t.Target_Segmento
# MAGIC WHERE 
# MAGIC     t.Target_AUM <= p.percentile_975
# MAGIC     and t.Target_Periodo = 202311
# MAGIC group by 1

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH percentiles AS (
# MAGIC     SELECT Target_Segmento, 
# MAGIC            percentile_approx(AUM, 1) OVER (PARTITION BY Target_Segmento) as percentile_975
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC )
# MAGIC
# MAGIC SELECT 
# MAGIC --    t.Target_Segmento as Segmento,
# MAGIC     COUNT(DISTINCT Target_cabecera) as N_HH,
# MAGIC     MEDIAN(t.AUM) / 1000000 as `Mediana AUM`,
# MAGIC     MEDIAN(t.AUM_Potencial_Corregido) / 1000000 as `Mediana AUM`,
# MAGIC     SUM(t.AUM_Potencial_Corregido) / 1000000 AS `AUM Potencial`,
# MAGIC     SUM(t.AUM) / 1000000 AS `AUM`,
# MAGIC     SUM(t.AUM) / SUM(t.AUM_Potencial_Corregido) AS `SOW Inversiones`, 
# MAGIC     MEDIAN(cast(t.AUM as float) / cast(t.AUM_Potencial_Corregido as float)) AS `Median SOW Inversiones`,
# MAGIC     AVG(cast(t.AUM as float) / cast(t.AUM_Potencial_Corregido as float)) AS `Promedio SOW Inversiones`
# MAGIC FROM 
# MAGIC     analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC JOIN percentiles p 
# MAGIC     ON p.Target_Segmento = t.Target_Segmento
# MAGIC WHERE 
# MAGIC     t.AUM <= p.percentile_975
# MAGIC --GROUP BY 1
# MAGIC ORDER BY 1;
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH percentiles AS (
# MAGIC     SELECT distinct Target_Segmento, 
# MAGIC            percentile_approx(AUM, 0.975) OVER (PARTITION BY Target_Segmento) as percentile_975
# MAGIC     FROM analytics_inversiones.t_pdlb_se_aum_potencial
# MAGIC )
# MAGIC
# MAGIC SELECT 
# MAGIC --    t.Target_Segmento as Segmento,
# MAGIC     COUNT(DISTINCT Target_cabecera) as N_HH,
# MAGIC     MEDIAN(t.AUM) / 1000000 as `Mediana AUM`,
# MAGIC     MEDIAN(t.AUM_Potencial_Corregido) / 1000000 as `Mediana AUM`,
# MAGIC     SUM(t.AUM_Potencial_Corregido) / 1000000 AS `AUM Potencial`,
# MAGIC     SUM(t.AUM) / 1000000 AS `AUM`,
# MAGIC     SUM(t.AUM) / SUM(t.AUM_Potencial_Corregido) AS `SOW Inversiones`, 
# MAGIC     MEDIAN(cast(t.AUM as float) / cast(t.AUM_Potencial_Corregido as float)) AS `Median SOW Inversiones`,
# MAGIC     AVG(cast(t.AUM as float) / cast(t.AUM_Potencial_Corregido as float)) AS `Promedio SOW Inversiones`
# MAGIC FROM 
# MAGIC     analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC JOIN percentiles p 
# MAGIC     ON p.Target_Segmento = t.Target_Segmento
# MAGIC WHERE 
# MAGIC     t.AUM <= p.percentile_975
# MAGIC     and t.Target_Periodo = 202311
# MAGIC --GROUP BY 1
# MAGIC ORDER BY 1