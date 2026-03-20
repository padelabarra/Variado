# Databricks notebook source
import pandas as pd
from sklearn.base import TransformerMixin
from sklearn.metrics import confusion_matrix
import numpy as np
import xgboost as xgb
import csv
import os
from pyspark.sql import DataFrame
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager as fm
from matplotlib.ticker import FuncFormatter, PercentFormatter

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

# COMMAND ----------

# extraer data desde teradata
def datafromTeradata(query, user_td, pass_td, t_name):
  spark.sql(f"DROP TABLE IF EXISTS {t_name}")
  df = spark.read \
      .format("jdbc") \
      .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
      .option("driver", "com.teradata.jdbc.TeraDriver") \
      .option("query", query) \
      .option("user", user_td) \
      .option("password", pass_td) \
      .option("numPartitions", 5) \
      .load()
  df.write.mode("overwrite").saveAsTable(t_name)
  return True

# datos a teradata desde pandas dataframe
def upDataFromDatabricks(df, table, user, password) :
    sdf = spark.createDataFrame(df)
    try :
        sdf.write.format("jdbc")\
        .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,COLUMN_NAME=ON")\
        .option("driver", "com.teradata.jdbc.TeraDriver") \
        .option("dbtable", table) \
        .option("user", user) \
        .option("password", password) \
        .option("numPartitions", 5) \
        .option("truncate", True) \
        .mode('overwrite')\
        .save()
        responseDatabricks = "Datos Cargados en Teradata, tabla : {}".format(table)
        return responseDatabricks
    except Exception as e:
        return Exception(str(e))

# imputar nulls con muy negativo
def impute(X):
    return X.fillna(-99999999999)
    
# devolver tasa natural del suceso
def devuelve_tasa_natural(tasa_natural, tasa_ajuste,tablon):
    tablon['prob_ajustada'] = tablon*tasa_natural*(1-tasa_ajuste)/( tablon*tasa_natural*(1-tasa_ajuste) + ((1-tablon)*(1-tasa_natural)*tasa_ajuste)  )
    tablon['prob_ajustada'] = tablon['prob_ajustada'].astype(float)
    return tablon['prob_ajustada']
  
def createAnnotationsplot(barplot):
  for p in barplot.patches:
      if p.get_height() > 0:
          barplot.annotate(
              format(p.get_height(), '.0f'), 
              (p.get_x() + p.get_width() / 2., p.get_height()), 
              ha = 'center', 
              va = 'center', 
              xytext = (0, 10), 
              textcoords = 'offset points', 
              fontsize = font_size)

# COMMAND ----------

# MAGIC %md
# MAGIC #I) N de exitos

# COMMAND ----------

# MAGIC %md
# MAGIC ##1. AUM Potencial

# COMMAND ----------

# MAGIC %run "/Workspace/Users/jcarrap@bci.cl/utils_jcp"

# COMMAND ----------

query = """
    SEL fecha_ref, COUNT(0) n FROM (
    SELECT
  A.RUT AS RUT
  ,FECHA_CREACION (DATE, FORMAT 'YYYYMM')(VARCHAR(6)) AS FECHA_REF
  ,MAX(FECHA_CREACION) AS FECHA_REF_DIA
  ,MAX(CASE 
    WHEN B.Tipo_Item= 'ACT' AND B.ITEM = 'AAD' AND MONTO >= 1000000 THEN B.MONTO/1000 
    WHEN B.Tipo_Item= 'ACT' AND B.ITEM = 'AAD' AND MONTO < 1000000 THEN B.MONTO ELSE 0 END ) SUC_A_AAD
  ,MAX(CASE 
    WHEN B.Tipo_Item= 'ACT' AND B.ITEM = 'BR' AND MONTO >= 10000000 THEN B.MONTO/1000 
    WHEN B.Tipo_Item= 'ACT' AND B.ITEM = 'BR' AND MONTO < 10000000 THEN B.MONTO ELSE 0 END) SUC_A_BR
  ,MAX(CASE 
    WHEN B.Tipo_Item= 'ACT' AND B.ITEM = 'VEH'  AND MONTO >= 1000000 THEN B.MONTO/1000
    WHEN B.Tipo_Item= 'ACT' AND B.ITEM = 'VEH' AND MONTO < 1000000 THEN B.MONTO ELSE 0 END) SUC_A_VEH
  FROM (
    SELECT 
    RUT_CLIENTE AS RUT
    ,COUNT(*) AS N
    FROM 
    Edc_Suc_Vw.Bci_Suc_Estado_Situacion
    GROUP BY 1
  ) A  
  LEFT JOIN (
    SELECT t1.* FROM (
      SELECT
      RUT_CLIENTE AS RUT
      ,CAST(FECHA_CREACION AS DATE) AS FECHA_CREACION
      ,TIPO_ITEM
      ,ITEM
      ,CANTIDAD_ITEM
      ,MONTO
      ,CASE WHEN ITEM <> 'PAT' AND MONTO < 0 THEN 1 ELSE 0 END IND_ERROR--QUITA SUC CON VALORES NEGATIVOS EN ACTIVOS O PASIVOS
      FROM Edc_Suc_Vw.Bci_Suc_Estado_Situacion 
      WHERE  IND_ERROR = 0 
    ) as t1
    qualify row_number() over (partition by  t1.rut, t1.tipo_item, t1.item  order by t1.fecha_creacion  desc) =1
    where t1.ind_error = 0 
  ) B 
  ON A.RUT=B.RUT
  --WHERE A.RUT = 1171163
  GROUP BY 1,2) as tt 
  where tt.suc_a_aad <> 0 
    group by 1 
    """
datafromTeradata(query, "pdelabo", "teradata", "t_pdlb_modinv_aum_potencial_n")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from t_pdlb_modinv_aum_potencial_n limit 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   PERIODO_REF   as Te_periodo_ref, 
# MAGIC   MODELO        as Tc_origen, 
# MAGIC   TARGET, 
# MAGIC   COUNT(*)      as Te_exito
# MAGIC FROM analytics_inversiones.t_hs_target_modelos_captura_dap_fm
# MAGIC GROUP BY 1,2,3
# MAGIC ORDER BY 2,1,3

# COMMAND ----------

df_aum = spark.sql("""
                SELECT
                  FECHA_REF as Te_periodo_ref
                  ,N        as Te_exito
                FROM 
                  t_pdlb_modinv_aum_potencial_n
                WHERE 
                  Fecha_ref between 202212 and 202312
                ORDER BY
                  1 
                """).toPandas()

df_prof = spark.sql("""
                SELECT
                  Te_periodo_ref
                  , CASE WHEN Tc_origen = 'FFM' THEN 'FM' ELSE Tc_origen END as Tc_origen
                  , Te_exito
                FROM 
                  t_pdlb_mod_inv_n_datos
                WHERE 
                  Te_periodo_ref between 202212 and 202312
                ORDER BY 2,1
                """).toPandas()


df_cap = spark.sql("""
                SELECT 
                  PERIODO_REF   as Te_periodo_ref, 
                  MODELO        as Tc_origen, 
                  COUNT(*)      as Te_exito
                FROM analytics_inversiones.t_hs_target_modelos_captura_dap_fm
                WHERE 
                  TARGET = 1
                GROUP BY 1,2
                ORDER BY 2,1
                """).toPandas()

palette = {"FM": "#0360a0", "DAP": "#c9101c"}
font_size = 30
fig, axs = plt.subplots(1, 3, figsize=(40,10))  # crea una figura con dos subplots

sns.barplot(ax=axs[0], data=df_aum, x='Te_periodo_ref', y='Te_exito', palette={"#0360a0"})
createAnnotationsplot(axs[0])
axs[0].set_xticklabels(axs[0].get_xticklabels(), fontsize=font_size, rotation=90)
axs[0].set_yticklabels(axs[0].get_yticks(), fontsize=font_size)
axs[0].set_xlabel("")
axs[0].set_ylabel("SUC Disponibles", fontsize=font_size)

# Crea el segundo gráfico en el segundo subplot
sns.barplot(ax=axs[1], data=df_prof, x='Te_periodo_ref', y='Te_exito', hue='Tc_origen', palette=palette)
createAnnotationsplot(axs[1])
axs[1].set_xticklabels(axs[1].get_xticklabels(), fontsize=font_size, rotation=90)
axs[1].set_yticklabels(axs[1].get_yticks(), fontsize=font_size)
axs[1].set_xlabel("")
axs[1].set_ylabel("Exitos", fontsize=font_size)
axs[1].legend(fontsize=font_size)

# Crea el segundo gráfico en el segundo subplot
sns.barplot(ax=axs[2], data=df_cap, x='Te_periodo_ref', y='Te_exito', hue='Tc_origen', palette=palette)
createAnnotationsplot(axs[2])
axs[2].set_xticklabels(axs[2].get_xticklabels(), fontsize=font_size, rotation=90)
axs[2].set_yticklabels(axs[2].get_yticks(), fontsize=font_size)
axs[2].set_xlabel("")
axs[2].set_ylabel("Exitos", fontsize=font_size)
axs[2].legend(fontsize=font_size)

plt.tight_layout()  # asegura que los subgráficos no se superpongan
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##2. Profundizar

# COMMAND ----------

df_prof = spark.sql("""
                SELECT
                  *
                FROM 
                  t_pdlb_mod_inv_n_datos
                WHERE 
                  Te_periodo_ref between 202212 and 202402
                """).toPandas()

# Concatena los dataframes de nuevo
palette = {"FFM": "#0360a0", "DAP": "#c9101c"}

font_size = 35
plt.figure(figsize=(20,15))
barplot = sns.barplot(data=df, x='Te_periodo_ref', y='Te_exito', hue='Tc_origen', palette=palette)

for p in barplot.patches:
    if p.get_height() > 0:
        barplot.annotate(
            format(p.get_height(), '.0f'), 
            (p.get_x() + p.get_width() / 2., p.get_height()), 
            ha = 'center', 
            va = 'center', 
            xytext = (0, 10), 
            textcoords = 'offset points', 
            fontsize = font_size
        )

# Cambiamos el tamaño de la letra de los ejes
plt.xticks(fontsize=font_size, rotation=90)
plt.yticks(fontsize=font_size) 
plt.xlabel("")
plt.ylabel("")

# Cambiamos el tamaño de la letra de la leyenda
plt.legend(fontsize=font_size)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #II) Feature Importance

# COMMAND ----------

# MAGIC %md
# MAGIC ##1. Profundizar

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_hs_feature_importance_captura_dap;
# MAGIC --select * from analytics_inversiones.t_hs_feature_importance_captura_fm;

# COMMAND ----------

# MAGIC %sql
# MAGIC --select * from analytics_inversiones.t_pdlb_modinv_prof_fm;
# MAGIC select * from analytics_inversiones.t_pdlb_modinv_prof_dap;

# COMMAND ----------

import matplotlib.ticker as mticker

def create_barplot(df1, df2, columnX, columnY, fig_size, my_palette, size):
    # Crear la figura y los ejes
    fig, ax = plt.subplots(2, 1, figsize=(size[0], size[1]))

    # Crear el gráfico de barras para df1
    barplot1 = sns.barplot(data=df1, x=columnX, y=columnY, palette=my_palette, ax=ax[0], orient='h')  
    barplot2 = sns.barplot(data=df2, x=columnX, y=columnY, palette=my_palette, ax=ax[1], orient='h')  

    # Agregar las anotaciones para el gráfico 1
    for patch in barplot1.patches:
        barplot1.annotate(format(patch.get_width()*100, '.1f')+'%',
                 (patch.get_width(), patch.get_y() + patch.get_height() / 2.), 
                 ha = 'center', va = 'center', 
                 xytext = (30, 0), 
                 textcoords = 'offset points', 
                 fontsize=fig_size)

    # Agregar las anotaciones para el gráfico 2
    for patch in barplot2.patches:
        barplot2.annotate(format(patch.get_width()*100, '.1f')+'%', 
                 (patch.get_width(), patch.get_y() + patch.get_height() / 2.), 
                 ha = 'center', va = 'center', 
                 xytext = (30, 0), 
                 textcoords = 'offset points', 
                 fontsize=fig_size)
    
    # Ajustar los títulos y las etiquetas
    ax[0].set_title("DAP", fontsize = fig_size+10)
    ax[0].set_xlabel("", fontsize = fig_size)
    ax[0].set_ylabel("", fontsize = fig_size)  
    ax[0].tick_params(axis='y', labelsize=fig_size)
    ax[0].tick_params(axis='x', labelsize=fig_size)
    ax[0].xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax[1].set_title("FFMM", fontsize = fig_size+10)
    ax[1].set_xlabel("", fontsize = fig_size)
    ax[1].set_ylabel("", fontsize = fig_size)  
    ax[1].tick_params(axis='y', labelsize=fig_size)
    ax[1].tick_params(axis='x', labelsize=fig_size)
    ax[1].xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))    
    plt.tight_layout()
    plt.show()

# Suponiendo que data_fm y data_dap son tus dos dataframes

df_prof_dap = spark.sql("""select 
                            * 
                          from analytics_inversiones.t_pdlb_modinv_prof_dap
                          order by 2 desc""").toPandas()
df_prof_dap = df_prof_dap.sort_values("Pesos", ascending=False)
df_prof_fm = spark.sql("""select 
                            * 
                          from analytics_inversiones.t_pdlb_modinv_prof_fm
                          order by 2 desc""").toPandas()
df_capt_dap = spark.sql(""" select
                              feature_name            as Variables
                              ,importance_percentage/100  as Pesos 
                            from analytics_inversiones.t_hs_feature_importance_captura_dap
                            order by 2 desc
                            """).toPandas()
df_capt_fm = spark.sql(""" select
                              feature_name            as Variables
                              ,importance_percentage/100  as Pesos 
                            from analytics_inversiones.t_hs_feature_importance_captura_fm
                            order by 2 desc
                            """).toPandas()
create_barplot(df_prof_dap[:5],df_prof_fm[:5], "Pesos",  "Variables", 55, ["#009539"], (30, 40))
create_barplot(df_capt_dap[:5],df_capt_fm[:5], "Pesos",  "Variables", 55, ["#ef3642"], (30, 40))

# COMMAND ----------

