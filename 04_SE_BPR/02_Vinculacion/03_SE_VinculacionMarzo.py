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
--                        and Target_Segmento <> 'SIN SEGMENTO'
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

def asignar_tier2(row, col_tier, df_tiers = df_tiers):
    tiers_col = df_tiers[(df_tiers['col_original'] == col_tier) 
                         & (df_tiers['periodo'] == 202311)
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
                        and tablon.Target_Segmento not in ('SIN SEGMENTO')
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
  df_transformed['Tier_' + col] = df_transformed.apply(lambda row: asignar_tier2(row, col), axis=1)

# COMMAND ----------

# Dumificamos las variables
df_transformed['Key'] = df_transformed.apply(lambda row: str(row.Target_Segmento) + str(row.Principalidad), axis=1)
not_dummy_drop_first = ['Td_saldo_vista', 'Td_mto_trx_p_bci', 'Td_mto_trx_r_bci']
df_dummy = dummificator(df_transformed, ['Target_Segmento'] + ['Tier_'+ i for i in tier_columns if i not in not_dummy_drop_first])
df_dummy = dummificator(df_dummy, ['Tier_'+ i for i in not_dummy_drop_first], drop_first=False)
train_cols = [i for i in df_dummy if 'categoria' in i]

# Creamos los sub-conjuntos de train y test
df_dummy_train = df_dummy[(df_dummy['Target_Periodo'] < 202309)]
df_dummy_test = df_dummy[df_dummy['Target_Periodo'] > 202401]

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
                        and Target_Periodo = 202402
                        and Principalidad is not null
--                        and Target_Segmento <> 'SIN SEGMENTO'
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
  df_transformed_test['Tier_' + col] = df_transformed_test.apply(lambda row: asignar_tier2(row, col), axis=1)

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
# MAGIC   SUM(inr.INR)                           as INR_actual,
# MAGIC   SUM(inr.AUM)                           as AUM_actual,
# MAGIC   SUM(inr.INR_potential)                 as INR_potencial,
# MAGIC   AVG(Vinculacion_tier3)             as Vinc_Prom,
# MAGIC   MEDIAN(Vinculacion_tier3)          as Vinc_median,
# MAGIC   SUM(inr.INR) / SUM(inr.INR_tier3)  as Vinc_sum
# MAGIC FROM t_pdlb_se_output_2 inr
# MAGIC where 1=1
# MAGIC       and target_periodo = 202402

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

# MAGIC %sql
# MAGIC select Vinculacion_tier3, aum / AUM_Potencial_Corregido
# MAGIC  from analytics_inversiones.t_pdlb_se_aum_potencial where target_cabecera = 9476018

# COMMAND ----------

# MAGIC %md
# MAGIC ##ii. INR Potencial

# COMMAND ----------

# MAGIC %md
# MAGIC #D) Clientes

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
# MAGIC   and tiers.periodo = 2023
# MAGIC   and tiers.segmento = df.target_segmento
# MAGIC   and  
# MAGIC   CASE 
# MAGIC     WHEN df.tier_td_aum_bci < 5 THEN  df.tier_td_aum_bci + 1
# MAGIC     ELSE df.tier_td_aum_bci
# MAGIC   END = tiers.tier  
# MAGIC
# MAGIC left join t_pdlb_se_tiers tiers_max
# MAGIC   on tiers_max.col_original = 'Td_aum_bci'
# MAGIC   and tiers_max.periodo = 202311
# MAGIC   and tiers_max.segmento = df.target_segmento
# MAGIC   and tiers_max.tier = 4
# MAGIC
# MAGIC left join t_pdlb_se_tiers tiers_3
# MAGIC   on tiers_max.col_original = 'Td_aum_bci'
# MAGIC   and tiers_max.periodo = 202311
# MAGIC   and tiers_max.segmento = df.target_segmento
# MAGIC   and tiers_max.tier = 3
# MAGIC
# MAGIC where target_periodo = 202402)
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
# MAGIC ##ii) Vinculacion por Banquero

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

# MAGIC %md
# MAGIC #G) Anexos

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
# MAGIC   SUM(AUM) / SUM(AUM_Potencial_Corregido) as `SOW Inversiones`, 
# MAGIC   MEDIAN(cast(AUM as float) / cast(AUM_Potencial_Corregido as float)) as `Mediana SOW Inversiones`,
# MAGIC   AVG(cast(AUM as float) / cast(AUM_Potencial_Corregido as float)) as `Promedio SOW Inversiones`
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
# MAGIC select 
# MAGIC   Target_Periodo,
# MAGIC   COUNT(*) as N_HH,
# MAGIC   SUM(AUM) as AUM,
# MAGIC   SUM(INR) as INR, 
# MAGIC   SUM(AUM) / SUM(AUM_Potencial_Corregido) as `SOW Inversiones`,
# MAGIC   MEDIAN(AUM/AUM_Potencial_Corregido)     as `Mediana SOW Inversiones`,
# MAGIC   AVG(AUM/AUM_Potencial_Corregido)        as `Promedio SOW Inversiones`,
# MAGIC   SUM(INR) / SUM(t.INR_tier3) as `Vinculacion Banco`,
# MAGIC   MEDIAN(t.Vinculacion_tier3) as `Mediana Vinculacion`,
# MAGIC   AVG(Vinculacion_tier3)    as `Promedio Vinculacion`
# MAGIC FROM  analytics_inversiones.t_pdlb_se_aum_potencial t
# MAGIC group by 1
# MAGIC order by 1 desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Target_Periodo,
# MAGIC   COUNT(*) as N_HH,
# MAGIC   SUM(AUM) as AUM,
# MAGIC   SUM(INR) as INR, 
# MAGIC   SUM(AUM) / SUM(AUM_Potencial_Corregido) as `SOW Inversiones`,
# MAGIC   MEDIAN(AUM/AUM_Potencial_Corregido)     as `Mediana SOW Inversiones`,
# MAGIC   AVG(AUM/AUM_Potencial_Corregido)        as `Promedio SOW Inversiones`,
# MAGIC   SUM(INR) / SUM(t.INR_tier3) as `Vinculacion Banco`,
# MAGIC   MEDIAN(t.Vinculacion_tier3) as `Mediana Vinculacion`,
# MAGIC   AVG(Vinculacion_tier3)    as `Promedio Vinculacion`
# MAGIC FROM  analytics_inversiones.t_pdlb_se_aum_potencial_marzo1 t
# MAGIC group by 1
# MAGIC order by 1 desc

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   t.Target_Cabecera           as `Rut Cabecera`,
# MAGIC   t.target_banquero           as `Banquero`,
# MAGIC   t.target_segmento           as `Segmento`, 
# MAGIC   t.Principalidad             as `Es Principal`,
# MAGIC   t.te_n_hh                   as `Cantidad Personas en HH`,
# MAGIC   pow(10, abs(t.Td_deuda_sf_avg3m))-1   as `Deuda Sistema Promedio - 3M`,
# MAGIC   t.Td_porc_sow                         as `SOW Dueda Sistema`,
# MAGIC   pow(10, abs(t.Td_volumen_mesa_12m))-1   as `Volumen Operado Mesa - 12M`,
# MAGIC   pow(10, abs(t.Td_mto_trx_r_bci))-1      as `Monto Transaccionado Recibido - 6M`,
# MAGIC   pow(10, abs(t.Td_mto_trx_p_bci))-1      as `Monto Transaccionado Pagado - 6M`,
# MAGIC   pow(10, abs(t.Te_patrimonio))-1         as `Patrimonio Consolidado Promedio - 12M`,
# MAGIC   CASE 
# MAGIC     WHEN t.Td_saldo_vista < 0 THEN 0 
# MAGIC     ELSE pow(10, abs(t.Td_saldo_vista))-1 
# MAGIC   END as `Saldo Vista Promedio - 3M`,
# MAGIC   CASE 
# MAGIC     WHEN t.Target_INR < 0 THEN -1 
# MAGIC     ELSE 1 
# MAGIC   END * pow(10, abs(t.Target_INR))-1    as `INR Promedio - 12M`,
# MAGIC   t.INR_tier3                           as `INR Potencial`,
# MAGIC   pow(10, abs(t.Target_AUM))-1          as `AUM Promedio  - 12M`,
# MAGIC   t.AUM_Potencial_Corregido             as `AUM Potencial`
# MAGIC FROM  analytics_inversiones.t_pdlb_se_aum_potencial t