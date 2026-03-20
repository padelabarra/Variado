# Databricks notebook source
# MAGIC %md
# MAGIC **Notebook de diagnostico de los modelos de Profundizar de Inversiones y de Crecer: 15 y 16**
# MAGIC Se plantea el desafío de ver como ajustan los modelos on-premise actuales que estan corriendo con las variables definidas. La evaluacion se requiere para eventualmente ajustarlos y arreglarlos. 
# MAGIC
# MAGIC **Tablas relevantes:**
# MAGIC 1. DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_FFMM
# MAGIC 2. DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_FFMM_new
# MAGIC 3. DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_DAP
# MAGIC 4. DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_DAP_new

# COMMAND ----------

# MAGIC %md
# MAGIC #I) Inicializacion

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Librerías

# COMMAND ----------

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


# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Fuentes

# COMMAND ----------

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

# COMMAND ----------

# MAGIC %md
# MAGIC ##c. Funciones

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

# clase que corresponde a un transformador
class ColumnWatcher(TransformerMixin):
    def fit(self, X, y=None):
        self.columns = list(X.columns)
        return self

    def transform(self, X, y=None):
        return X
    
# devolver tasa natural del suceso
def devuelve_tasa_natural(tasa_natural, tasa_ajuste,tablon):
    tablon['prob_ajustada'] = tablon*tasa_natural*(1-tasa_ajuste)/( tablon*tasa_natural*(1-tasa_ajuste) + ((1-tablon)*(1-tasa_natural)*tasa_ajuste)  )
    tablon['prob_ajustada'] = tablon['prob_ajustada'].astype(float)
    return tablon['prob_ajustada']

# COMMAND ----------

# MAGIC %md
# MAGIC #II) Analisis

# COMMAND ----------

# MAGIC %md
# MAGIC ### a. Lectura Datos

# COMMAND ----------

profundizar_dap_actual = """
											SELECT
												Tf_fecha,
												Td_decil,
												SUM(Te_flag)			as Te_exito,
												COUNT(DISTINCT Te_rut)	as Te_clientes,
												CAST(Te_exito AS FLOAT) / CAST(Te_clientes AS FLOAT)	as Td_wr_n,
												SUM(Te_monto) as Td_wr_monto
											FROM DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_DAP
											GROUP BY 
												1,2
													"""

profundizar_fm_actual = """
											SELECT
												Tf_fecha,
												Td_decil,
												SUM(Te_flag)			as Te_exito,
												COUNT(DISTINCT Te_rut)	as Te_clientes,
												CAST(Te_exito AS FLOAT) / CAST(Te_clientes AS FLOAT)	as Td_wr_n,
												SUM(Te_monto) as Td_wr_monto
												FROM DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_FFMM
												WHERE Tf_fecha between 202212 and 202312
												GROUP BY 
													1,2
												"""

profundizar_dap_new = """
											SELECT
												Tf_fecha,
												Td_decil,
												SUM(Te_flag)			as Te_exito,
												COUNT(DISTINCT Te_rut)	as Te_clientes,
												CAST(Te_exito AS FLOAT) / CAST(Te_clientes AS FLOAT)	as Td_wr_n,
												SUM(Te_monto) as Td_wr_monto
											FROM 
												DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_DAP_new modelo
											WHERE 
												Tf_fecha between 202212 and 202312
											GROUP BY 
												1,2,3
											"""

profundizar_fm_new = """
											SELECT
												Tf_fecha,
												Td_decil,
												SUM(Te_flag)			as Te_exito,
												COUNT(DISTINCT Te_rut)	as Te_clientes,
												CAST(Te_exito AS FLOAT) / CAST(Te_clientes AS FLOAT)	as Td_wr_n,
												SUM(Te_monto) as Td_wr_monto
											FROM 
												DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_FFMM_new modelo
											WHERE 
												Tf_fecha between 202212 and 202312
											GROUP BY 
												1,2,3
											"""

sdf_prof_dap_actual = datafromTeradata(profundizar_dap_actual, "pdelabo", "teradata", 'analytics_inversiones.t_pdlb_mod_inv_prof_dap_actualv2')
sdf_prof_dap_new = datafromTeradata(profundizar_dap_new, 'pdelabo', 'Bancobci', 'analytics_inversiones.t_pdlb_mod_inv_prof_dap_newv2')
sdf_prof_fm_actual = datafromTeradata(profundizar_fm_actual, 'pdelabo', 'Bancobci', 'analytics_inversiones.t_pdlb_mod_inv_prof_fm_actualv2')
sdf_prof_fm_new = datafromTeradata(profundizar_fm_new, 'pdelabo', 'Bancobci', 'analytics_inversiones.t_pdlb_mod_inv_prof_fm_newv2')

# COMMAND ----------

# MAGIC %md
# MAGIC ### b. Curvas Lift

# COMMAND ----------

df_dap = spark.sql("""
                    SELECT
                      Td_decil,
                      AVG(Td_wr_monto) as Td_wr_monto_avg,
                      AVG(Td_wr_n) as Td_wr_n_avg
                    FROM analytics_inversiones.t_pdlb_mod_inv_lift_dap_seg
                    where Tf_fecha between 202309 and 202312
                    GROUP BY 1""").toPandas()

df_fm = spark.sql("""
                  SELECT
                    Td_decil,
                    AVG(Td_wr_monto) as Td_wr_monto_avg,
                    AVG(Td_wr_n) as Td_wr_n_avg
                    FROM analytics_inversiones.t_pdlb_mod_inv_lift_fm_seg
                    where Tf_fecha between 202309 and 202312
                  GROUP BY 1""").toPandas()
                          
dataframes = {'DAP': 0.05, 'FFMM': 0.014}

# Seteando formato del grafico
font_size= 45
fig_size = (25, 25)
sub_plots = (2,1)
plt.rc('font', size=font_size)
plt.rc('axes', titlesize=font_size)
plt.rc('axes', labelsize=font_size)
plt.rc('xtick', labelsize=font_size)
plt.rc('ytick', labelsize=font_size)
plt.rc('legend', fontsize=font_size)
plt.rc('figure', titlesize=font_size) 

df_dap['Td_decil'] = round(df_dap['Td_decil'].astype(float)).astype(int)
df_dap.sort_values('Td_decil', ascending=False, inplace=True) 
df_fm['Td_decil'] = round(df_fm['Td_decil'].astype(float)).astype(int)
df_fm.sort_values('Td_decil', ascending=False, inplace=True)

fig, ax = plt.subplots(sub_plots[0], sub_plots[1], figsize=fig_size)
ax[0].plot(df_dap['Td_decil'], df_dap['Td_wr_n_avg'], label='Winrate Promedio',  marker='o', color='#016fb9')
ax[0].axhline(y=dataframes["DAP"], color='#ef3641', label='Winrate Natural')
ax[0].annotate(f'{dataframes["DAP"]*100:.2f}', (10, dataframes["DAP"]))
ax[0].set_xlabel('Decil de Probabilidad')
ax[0].set_ylabel('Win rate (%)')
ax[0].set_title(f'Lift Modelo Profundizar DAP, periodo 202309-202312 - Invierte >$5 millones')
ax[0].legend()

# Añadiendo las anotaciones para el primer gráfico
for x, y in zip(df_dap['Td_decil'], df_dap['Td_wr_n_avg']):
    ax[0].annotate(f'{y/dataframes["DAP"]:.2f}', (x, y))

ax[1].plot(df_fm['Td_decil'], df_fm['Td_wr_n_avg'], label='Winrate Promedio', marker='o', color='#016fb9')
ax[1].axhline(y=dataframes["FFMM"], color='#ef3641', label='Winrate Natural')
ax[1].annotate(f'{dataframes["FFMM"]*100:.2f}', (10, dataframes["FFMM"]))
ax[1].set_xlabel('Decil de Probabilidad')
ax[1].set_ylabel('Win rate (%)')
ax[1].set_title(f'Lift Modelo Profundizar FFMM, periodo 202309-202312 - Invierte >$5 millones')
ax[1].legend()

# Añadiendo las anotaciones para el segundo gráfico
for x, y in zip(df_fm['Td_decil'], df_fm['Td_wr_n_avg']):
    ax[1].annotate(f'{y/dataframes["FFMM"]:.2f}', (x, y))

ax[0].yaxis.set_major_formatter(PercentFormatter(1))
ax[1].yaxis.set_major_formatter(PercentFormatter(1))
plt.tight_layout() 
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##c. Curva ROC-AUC

# COMMAND ----------

roc_fm = """
            SELECT
              prob.fecha_ref as Te_periodo,
              prob.*,
              CASE WHEN var.Te_var_inv_1m > 5e6 THEN 1 ELSE 0 END as Te_exito
            FROM MKT_CRM_ANALYTICS_TB.MP_INV_PROB_HIST prob
            LEFT JOIN DL_BP_BPriv.T_AI_VAR_MENSUAL_AUM var
              ON var.Te_rut = prob.rut 
              AND var.Te_periodo_ref = prob.fecha_ref 
              AND var.Tc_origen = 'FFM'
            WHERE 
              FECHA_REF BETWEEN 202301 AND 2023012
              AND MODELO_ID = 16
            """

roc_dap = """
          SELECT
            prob.fecha_ref as Te_periodo,
            prob.*,
            CASE WHEN var.Te_var_inv_1m > 5e6 THEN 1 ELSE 0 END as Te_exito
          FROM 
            MKT_CRM_ANALYTICS_TB.MP_INV_PROB_HIST prob
          LEFT JOIN DL_BP_BPriv.T_AI_VAR_MENSUAL_AUM var
            ON var.Te_rut = prob.rut 
            AND var.Te_periodo_ref = prob.fecha_ref 
            AND var.Tc_origen = 'DAP'
          WHERE 
            FECHA_REF BETWEEN 202301 AND 202312
            AND MODELO_ID = 15
          """

roc_dap = datafromTeradata(roc_dap, 'pdelabo', 'teradata', 'analytics_inversiones.t_pdlb_mod_inv_roc_dap')
roc_fm = datafromTeradata(roc_fm, 'pdelabo', 'teradata', 'analytics_inversiones.t_pdlb_mod_inv_roc_fm')

# COMMAND ----------

from sklearn.metrics import roc_curve, auc

# Leer datos
df_dap = spark.sql("""SELECT * FROM analytics_inversiones.t_pdlb_mod_inv_roc_dap
               """).toPandas()
df_fm = spark.sql("""SELECT * FROM analytics_inversiones.t_pdlb_mod_inv_roc_fm
               """).toPandas()

df_dap['valor'] = df_dap['valor'].astype(float)
df_fm['valor'] = df_fm['valor'].astype(float)

# Compute the ROC curve
fpr, tpr, thresholds = roc_curve(df_dap.Te_exito, df_dap.valor)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color='#ef3641', lw=2, label='AUC = %0.2f' % roc_auc)
plt.plot([0, 1], [0, 1], color='#016fb9', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Ratio de Falsos Positivos')
plt.ylabel('Ratio de Verdaderos Posivos')
plt.title('Curva ROC - Profundizar DAP')
plt.legend(loc="lower right")
plt.show()

# Compute the ROC curve
fpr, tpr, thresholds = roc_curve(df_fm.Te_exito, df_fm.valor)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color='#ef3641', lw=2, label='AUC = %0.2f' % roc_auc)
plt.plot([0, 1], [0, 1], color='#016fb9', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Ratio de Falsos Positivos')
plt.ylabel('Ratio de Verdaderos Posivos')
plt.title('Curva ROC - Profundizar FFMM')
plt.legend(loc="lower right")
plt.show()

# COMMAND ----------

from sklearn.metrics import roc_curve, auc

# Leer datos
df_dap = spark.sql("""SELECT * FROM analytics_inversiones.t_pdlb_mod_inv_roc_dap
                   order by te_periodo desc
               """).toPandas()
df_fm = spark.sql("""SELECT * FROM analytics_inversiones.t_pdlb_mod_inv_roc_fm
                   order by te_periodo desc
               """).toPandas()

df_dap['valor'] = df_dap['valor'].astype(float)
df_fm['valor'] = df_fm['valor'].astype(float)

# Calculate and print AUC for each period DAP
for period in df_dap['Te_periodo'].unique():
    df_tmp = df_dap[df_dap['Te_periodo'] == period]
    fpr, tpr, thresholds = roc_curve(df_tmp.Te_exito, df_tmp.valor)
    roc_auc = auc(fpr, tpr)
    print('Periodo: ', period, ' AUC: ', roc_auc)
print("===="*20)
# Calculate and print AUC for each period FM
for period in df_fm['Te_periodo'].unique():
    df_tmp = df_fm[df_fm['Te_periodo'] == period]
    fpr, tpr, thresholds = roc_curve(df_tmp.Te_exito, df_tmp.valor)
    roc_auc = auc(fpr, tpr)
    print('Periodo: ', period, ' AUC: ', roc_auc)


# COMMAND ----------

# MAGIC %md
# MAGIC #III) Segmentos

# COMMAND ----------

query_fm = """
            SELECT
              Tf_fecha,
              Tc_nuevo_segmento,
              Td_decil,
              SUM(Te_flag)			as Te_exito,
              COUNT(DISTINCT Te_rut)	as Te_clientes,
              CAST(Te_exito AS FLOAT) / CAST(Te_clientes AS FLOAT)	as Td_wr_n,
              SUM(Te_monto) as Td_wr_monto
            FROM 
              DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_FFMM_SEG modelo
            WHERE 
              Tf_fecha between 202212 and 202312
            GROUP BY 
              1,2,3
            """
query_dap = """
            SELECT
              Tf_fecha,
              Tc_nuevo_segmento,
              Td_decil,
              SUM(Te_flag)			as Te_exito,
              COUNT(DISTINCT Te_rut)	as Te_clientes,
              CAST(Te_exito AS FLOAT) / CAST(Te_clientes AS FLOAT)	as Td_wr_n,
              SUM(Te_monto) as Td_wr_monto
            FROM 
              DL_BP_BPriv.T_AI_MODINVERSIONES_LIFT_DAP_SEG modelo
            WHERE 
              Tf_fecha between 202212 and 202312
            GROUP BY 
              1,2,3
            """

datafromTeradata(query_fm, 'pdelabo', 'teradata', 'analytics_inversiones.t_pdlb_mod_inv_lift_fm_seg')
datafromTeradata(query_dap, 'pdelabo', 'teradata', 'analytics_inversiones.t_pdlb_mod_inv_lift_dap_seg')

# COMMAND ----------

from matplotlib.ticker import PercentFormatter

df   = spark.sql("""
                    SELECT
                      Tc_nuevo_segmento,
                      Td_decil,
                      AVG(Td_wr_monto) as Td_wr_monto_avg,
                      AVG(Td_wr_n) as Td_wr_n_avg
                    FROM analytics_inversiones.t_pdlb_mod_inv_lift_fm_seg
                    where Tf_fecha between 202301 and 202312
                    GROUP BY 1, 2""").toPandas()

dataframes = {
              'Premier':0.007,
              'Preferencial':0.022,
              'Persona':0.004,
              'Sin Segmento':0.019,
              'Preferencial Mas':0.081
              }

# Seteando formato del grafico
font_size= 25
fig_size = (30, 20)
sub_plots = (2,2)
plt.rc('font', size=font_size)
plt.rc('axes', titlesize=font_size)
plt.rc('axes', labelsize=font_size)
plt.rc('xtick', labelsize=font_size)
plt.rc('ytick', labelsize=font_size)
plt.rc('legend', fontsize=font_size)
plt.rc('figure', titlesize=font_size) 


fig, axs = plt.subplots(sub_plots[0], sub_plots[1], figsize=fig_size)
axs = axs.flatten()
unique_segments = df_fm['Tc_nuevo_segmento'].unique()

for ax, unique in zip(axs, unique_segments):
    dataframe = df[df["Tc_nuevo_segmento"] == unique]
    dataframe['Td_decil'] = round(dataframe['Td_decil'].astype(float)).astype(int)
    dataframe.sort_values('Td_decil', ascending=False, inplace=True) 
    ax.plot(dataframe['Td_decil'], dataframe['Td_wr_n_avg'], label='Winrate Promedio', marker='o', color='#016fb9')
    ax.axhline(y=dataframes[unique], color='black', linestyle='--', label='Winrate Natural')
    ax.annotate(f'{dataframes[unique]*100:.2f}', (10, dataframes[unique]))

    # Add annotations
    for x, y in zip(dataframe['Td_decil'], dataframe['Td_wr_n_avg']):
        ax.annotate(f'{y/dataframes[unique]:.2f}', (x, y))

    ax.set_xlabel('Decil')
    ax.set_ylabel('Winrate')
    ax.set_title(f'Curva Lift - {unique}')
    ax.legend()
    ax.yaxis.set_major_formatter(PercentFormatter(1))

plt.show()
plt.tight_layout() 
plt.show()

# COMMAND ----------

from matplotlib.ticker import PercentFormatter

df   = spark.sql("""
                    SELECT
                      Tc_nuevo_segmento,
                      Td_decil,
                      AVG(Td_wr_monto) as Td_wr_monto_avg,
                      AVG(Td_wr_n) as Td_wr_n_avg
                    FROM analytics_inversiones.t_pdlb_mod_inv_lift_dap_seg
                    where Tf_fecha between 202301 and 202312
                    GROUP BY 1, 2""").toPandas()

dataframes = {
              'Premier':0.045,
              'Preferencial':0.065,
              'Persona':0.02,
              'Sin Segmento':0.05,
              'Preferencial Mas':0.075
              }

# Seteando formato del grafico
font_size= 25
fig_size = (30, 20)
sub_plots = (2,2)
plt.rc('font', size=font_size)
plt.rc('axes', titlesize=font_size)
plt.rc('axes', labelsize=font_size)
plt.rc('xtick', labelsize=font_size)
plt.rc('ytick', labelsize=font_size)
plt.rc('legend', fontsize=font_size)
plt.rc('figure', titlesize=font_size) 


fig, axs = plt.subplots(sub_plots[0], sub_plots[1], figsize=fig_size)
axs = axs.flatten()
unique_segments = df_fm['Tc_nuevo_segmento'].unique()

for ax, unique in zip(axs, unique_segments):
    dataframe = df[df["Tc_nuevo_segmento"] == unique]
    dataframe['Td_decil'] = round(dataframe['Td_decil'].astype(float)).astype(int)
    dataframe.sort_values('Td_decil', ascending=False, inplace=True) 
    ax.plot(dataframe['Td_decil'], dataframe['Td_wr_n_avg'], label='Winrate Promedio', marker='o', color='#016fb9')
    ax.axhline(y=dataframes[unique], color='black', linestyle='--', label='Winrate Natural')
    ax.annotate(f'{dataframes[unique]*100:.2f}', (10, dataframes[unique]))

    # Add annotations
    for x, y in zip(dataframe['Td_decil'], dataframe['Td_wr_n_avg']):
        ax.annotate(f'{y/dataframes[unique]:.2f}', (x, y))

    ax.set_xlabel('Decil')
    ax.set_ylabel('Winrate')
    ax.set_title(f'Curva Lift - {unique}')
    ax.legend()
    ax.yaxis.set_major_formatter(PercentFormatter(1))

plt.show()
plt.tight_layout() 
plt.show()

# COMMAND ----------

from sklearn.metrics import roc_curve, auc

roc_fm_seg = """
            SELECT
              prob.*,
              CASE WHEN var.Te_var_inv_1m > 5e6 THEN 1 ELSE 0 END as Te_exito
            FROM DL_BP_BPriv.T_AI_MODELOS_INV_LIFT_SEG prob
            LEFT JOIN DL_BP_BPriv.T_AI_VAR_MENSUAL_AUM var
              ON var.Te_rut = prob.Te_rut 
              AND var.Te_periodo_ref = prob.Tf_fecha 
              AND var.Tc_origen = 'FFM'
            WHERE 
              prob.Tf_fecha BETWEEN 202301 AND 2023012
              AND prob.Te_modelo = 16
            """

roc_dap_seg = """
          SELECT
            prob.*,
            CASE WHEN var.Te_var_inv_1m > 5e6 THEN 1 ELSE 0 END as Te_exito
          FROM DL_BP_BPriv.T_AI_MODELOS_INV_LIFT_SEG prob
            LEFT JOIN DL_BP_BPriv.T_AI_VAR_MENSUAL_AUM var
              ON var.Te_rut = prob.Te_rut 
              AND var.Te_periodo_ref = prob.Tf_fecha 
              AND var.Tc_origen = 'DAP'
          WHERE 
            prob.Tf_fecha BETWEEN 202301 AND 2023012
            AND prob.Te_modelo = 15
          """

roc_dap_seg = datafromTeradata(roc_dap_seg, 'pdelabo', 'teradata', 'analytics_inversiones.t_pdlb_mod_inv_roc_dap_seg')
roc_fm_seg = datafromTeradata(roc_fm_seg, 'pdelabo', 'teradata', 'analytics_inversiones.t_pdlb_mod_inv_roc_fm_seg')

df_dap = spark.sql("""select * from analytics_inversiones.t_pdlb_mod_inv_roc_dap_seg""").toPandas()
    
# Initialize dictionary to hold AUC results
roc_auc_dict = {}

# Calculate and print AUC for each period DAP by segment
for segment in df_dap['Tc_nuevo_segmento'].unique():
    for month in df_dap['Tf_fecha'].unique():
        df_tmp = df_dap[(df_dap['Tf_fecha'] == month) & (df_dap['Tc_nuevo_segmento'] == segment)]
        fpr, tpr, thresholds = roc_curve(df_tmp.Te_exito, df_tmp.Td_prob)
        roc_auc = auc(fpr, tpr)
        if segment in roc_auc_dict:
            roc_auc_dict[segment].append(roc_auc)
        else:
            roc_auc_dict[segment] = [roc_auc]
        
# Print average AUC for each segment
for segment in roc_auc_dict:
    avg_auc = sum(roc_auc_dict[segment])/len(roc_auc_dict[segment])
    print('Segmento: ', segment, ' Promedio de AUC: ', avg_auc)


# COMMAND ----------

df_dap = spark.sql("""select * from analytics_inversiones.t_pdlb_mod_inv_roc_fm_seg""").toPandas()
# Initialize dictionary to hold AUC results
roc_auc_dict = {}

# Calculate and print AUC for each period DAP by segment
for segment in df_dap['Tc_nuevo_segmento'].unique():
    for month in df_dap['Tf_fecha'].unique():
        df_tmp = df_dap[(df_dap['Tf_fecha'] == month) & (df_dap['Tc_nuevo_segmento'] == segment)]
        fpr, tpr, thresholds = roc_curve(df_tmp.Te_exito, df_tmp.Td_prob)
        roc_auc = auc(fpr, tpr)
        if segment in roc_auc_dict:
            roc_auc_dict[segment].append(roc_auc)
        else:
            roc_auc_dict[segment] = [roc_auc]
        
# Print average AUC for each segment
for segment in roc_auc_dict:
    avg_auc = sum(roc_auc_dict[segment])/len(roc_auc_dict[segment])
    print('Segmento: ', segment, ' Promedio de AUC: ', avg_auc)


# COMMAND ----------

# MAGIC %md
# MAGIC #IV) EDA Features

# COMMAND ----------

query = """SELECT 
  fecha_ref,rut,inv_max_saldo_dap_invertido_12m,max_saldo_cct_1m,inv_max_saldo_dap_3m,recencia_cierre_dap,COALESCE(ult_inver_tot,0)  ult_inver_tot,inv_max_saldo_fm_3m,ult_cup_lin_fuera_sbif,inv_min_saldo_total_3m,aum_estimada,avg_saldo_cct_1m,edad,max_saldo_cct_12m,estimacion_renta_tot,fm_ggd_ahorro_rentabilidad_30d,suc_a_aad,proximo_vencimiento_cons,antiguedad_global, ant_auto_new,COALESCE(ipc_var_porcentual,0) ipc_var_porcentual,inv_max_saldo_acc_12m,inv_max_saldo_fm_12m,inv_prop_fm_cartera,inv_max_saldo_total_12m,max_saldo_cct_3m,max_abono_cct_1m,cobre_var_porcentual,fm_gran_valor_rentabilidad_360d,inv_prom_saldo_fm_invertido_6m,ant_ultimo_fmu,renta,rentabilidad_ffmm_ponderado_30d,fm_ggd_ahorro_rentabilidad_90d,inv_prop_fm_t2t8_cartera,ipsa_var_porcentual 
from MKT_CRM_ANALYTICS_TB.MP_BCI_TABLON_ANALITICO_HIST
WHERE 
  CATEGORIA_INVERSION = 'PROFUNDIZAR'
  AND FECHA_REF > 202305
  AND FECHA_REF < 202401
"""
datafromTeradata(query, "pdelabo", "teradata", "analytics_inversiones.t_pdlb_mod_inv_features")

# COMMAND ----------

df_dap = spark.sql("""SElECT * FROM analytics_inversiones.t_pdlb_mod_inv_features""").toPandas()
df_dap = df_dap.astype(float)
df_dap.describe()

# COMMAND ----------

import matplotlib.ticker as mticker

def letterForPlot(path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"):
    prop = fm.FontProperties(fname=path)
    new_font = fm.FontEntry(fname=path, name=prop.get_name())
    sns.set(font=prop.get_name(), style='white')
    fm.fontManager.ttflist.append(new_font)

def createBarplotwithNumbers(df, x, y, figsize=(30,20), my_palette = ['#007ed2', '#0360a0', '#009539'], font_size=20):
    letterForPlot()
    fig, ax = plt.subplots(figsize=figsize)
    df = df.sort_values(by=y)
    bars = ax.bar(df[x], df[y], color=my_palette[0])

    # Función para poner etiquetas en las barras
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,f'{height:.0%}',ha='center', va='bottom', fontsize=font_size)  

    autolabel(bars)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.tick_params(axis='y', labelsize=font_size)
    ax.tick_params(axis='x', labelsize=font_size)
    plt.xticks(rotation=90, )
    plt.show()

na_values = pd.DataFrame(df_dap.isna().sum() / len(df_dap)).reset_index()
na_values.columns = ['Variable', 'Valores']
createBarplotwithNumbers(na_values, "Variable", "Valores", font_size=25)


# COMMAND ----------

import matplotlib.ticker as mticker

def letterForPlot(path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"):
    prop = fm.FontProperties(fname=path)
    new_font = fm.FontEntry(fname=path, name=prop.get_name())
    sns.set(font=prop.get_name(), style='white')
    fm.fontManager.ttflist.append(new_font)

def createBarplotwithNumbers(df, x, y, figsize=(30,20), my_palette = ['#007ed2', '#0360a0', '#009539'], font_size=20):
    letterForPlot()
    fig, ax = plt.subplots(figsize=figsize)
    df = df.sort_values(by=y)
    bars = ax.bar(df[x], df[y], color=my_palette[0])

    # Función para poner etiquetas en las barras
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,f'{height:.0%}',ha='center', va='bottom', fontsize=font_size-10)  

    autolabel(bars)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.tick_params(axis='y', labelsize=font_size)
    ax.tick_params(axis='x', labelsize=font_size)
    plt.xticks(rotation=90, )
    plt.show()

zeros_values = pd.DataFrame((df_dap == 0).sum() / len(df_dap)).reset_index()
zeros_values.columns = ['Variable', 'Valores']
createBarplotwithNumbers(zeros_values, "Variable", "Valores", font_size=25)

# COMMAND ----------

# MAGIC %md
# MAGIC #V) USO Actual

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Curva ROC-AUC

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   te_periodo_ref,
# MAGIC   count(*) 
# MAGIC from analytics_inversiones.t_pdlb_mod_inv_uso_actual
# MAGIC group by 1;

# COMMAND ----------

from sklearn.metrics import roc_curve, auc

# Leer datos
df = spark.sql("""SELECT 
                    * 
                  FROM analytics_inversiones.t_pdlb_mod_inv_uso_actual 
                  WHERE te_periodo_ref > 202212 
                        and te_periodo_ref < 202401
                """).toPandas()

df['Td_probabilidad'] = df['Td_probabilidad'].astype(float)

# COMMAND ----------

import matplotlib.pyplot as plt

# Compute the ROC curve
fpr, tpr, thresholds = roc_curve(df.Te_exito, df.Td_probabilidad)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color='#ef3641', lw=2, label='AUC = %0.2f' % roc_auc)
plt.plot([0, 1], [0, 1], color='#016fb9', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Ratio de Falsos Positivos')
plt.ylabel('Ratio de Verdaderos Posivos')
plt.title('Curva ROC - Maxima probabilidad')
plt.legend(loc="lower right")
plt.show()

for period in df['Te_periodo_ref'].unique():
    df_tmp = df[df['Te_periodo_ref'] == period]
    fpr, tpr, thresholds = roc_curve(df_tmp.Te_exito, df_tmp.Td_probabilidad)
    roc_auc = auc(fpr, tpr)
    print('Periodo: ', period, ' AUC: ', roc_auc)

# COMMAND ----------

# Initialize dictionary to hold AUC results
roc_auc_dict = {}

# Calculate and print AUC for each period DAP by segment
for segment in df['Tc_nuevo_segmento'].unique():
    for month in df['Te_periodo_ref'].unique():
        df_tmp = df[(df['Te_periodo_ref'] == month) & (df['Tc_nuevo_segmento'] == segment)]
        fpr, tpr, thresholds = roc_curve(df_tmp.Te_exito, df_tmp.Td_probabilidad)
        roc_auc = auc(fpr, tpr)
        if segment in roc_auc_dict:
            roc_auc_dict[segment].append(roc_auc)
        else:
            roc_auc_dict[segment] = [roc_auc]
        
# Print average AUC for each segment
for segment in roc_auc_dict:
    avg_auc = sum(roc_auc_dict[segment])/len(roc_auc_dict[segment])
    print('Segmento: ', segment, ' Promedio de AUC: ', avg_auc)

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Curvas Lift

# COMMAND ----------

profundizar_lift_agg = """
-- Winrate de agregados
SELECT
	Te_periodo_ref,
	Td_decil,
	SUM(Te_exito)			as Te_exito,
	COUNT(DISTINCT Te_rut)	as Te_clientes,
	CAST(SUM(Te_exito) AS FLOAT) / CAST(COUNT(DISTINCT Te_rut) AS FLOAT)	as Td_wr_n
FROM Edw_TempUsu.T_AI_MODINVERSIONES_PROFUNDIZAR_DECIL_AGG
GROUP BY 1,2
"""
             

profundizar_lift_seg = """
-- Winrate de cada segmento
SELECT
	Te_periodo_ref,
	Td_decil,
	Tc_nuevo_segmento,
	SUM(Te_exito)			as Te_exito,
	COUNT(DISTINCT Te_rut)	as Te_clientes,
	CAST(SUM(Te_exito) AS FLOAT) / CAST(COUNT(DISTINCT Te_rut) AS FLOAT)	as Td_wr_n
FROM Edw_TempUsu.T_AI_MODINVERSIONES_PROFUNDIZAR_DECIL_SEG
GROUP BY 1,2,3
"""

datafromTeradata(profundizar_lift_agg, 'pdelabo', 'teradata', 'analytics_inversiones.t_pdlb_mod_inv_prof_lift_ag')
datafromTeradata(profundizar_lift_seg, 'pdelabo', 'teradata', 'analytics_inversiones.t_pdlb_mod_inv_prof_lift_seg')

# COMMAND ----------

df = spark.sql("""
               SELECT
                      Td_decil,
                      AVG(Td_wr_n) as Td_wr_n_avg
                    FROM analytics_inversiones.t_pdlb_mod_inv_prof_lift_ag
                    where Te_periodo_ref between 202301 and 202312
                    group by 1
                    """).toPandas()
                          
dataframes = {'Winrate': 0.159}

# Seteando formato del grafico
font_size= 35
fig_size = (40, 30)
sub_plots = (1,1)
plt.rc('font', size=font_size)
plt.rc('axes', titlesize=font_size)
plt.rc('axes', labelsize=font_size)
plt.rc('xtick', labelsize=font_size)
plt.rc('ytick', labelsize=font_size)
plt.rc('legend', fontsize=font_size)
plt.rc('figure', titlesize=font_size) 

fig, ax = plt.subplots(sub_plots[0], sub_plots[1], figsize=fig_size)
df['Td_decil'] = round(df['Td_decil'].astype(float)).astype(int)
df.sort_values('Td_decil', ascending=False, inplace=True) 
ax.plot(df['Td_decil'], df['Td_wr_n_avg'], label='Winrate Promedio', marker='o', color='#016fb9')
ax.axhline(y=dataframes["Winrate"], color='black', linestyle='--', label='Winrate Natural')
ax.annotate(f'{dataframes["Winrate"]*100:.2f}', (10, dataframes["Winrate"]))

# Add annotations
for x, y in zip(df['Td_decil'], df['Td_wr_n_avg']):
    ax.annotate(f'{y/dataframes["Winrate"]:.2f}', (x, y))

ax.set_xlabel('Decil')
ax.set_ylabel('Winrate')
ax.set_title(f'Curva Lift')
ax.legend()
ax.yaxis.set_major_formatter(PercentFormatter(1))

plt.show()
plt.tight_layout() 
plt.show()

# COMMAND ----------

from matplotlib.ticker import PercentFormatter

df   = spark.sql("""
                    SELECT
                      Tc_nuevo_segmento,
                      Td_decil,
                      AVG(Td_wr_n) as Td_wr_n_avg
                    FROM analytics_inversiones.t_pdlb_mod_inv_prof_lift_seg
                    where Te_periodo_ref between 202301 and 202312
                    GROUP BY 1, 2""").toPandas()

dataframes = {
              'Premier':0.18,
              'Preferencial':0.19,
              'Persona':0.12,
              'Sin Segmento':0.13,
              'Preferencial Mas':0.18
              }

# Seteando formato del grafico
font_size= 25
fig_size = (30, 20)
sub_plots = (2,2)
plt.rc('font', size=font_size)
plt.rc('axes', titlesize=font_size)
plt.rc('axes', labelsize=font_size)
plt.rc('xtick', labelsize=font_size)
plt.rc('ytick', labelsize=font_size)
plt.rc('legend', fontsize=font_size)
plt.rc('figure', titlesize=font_size) 


fig, axs = plt.subplots(sub_plots[0], sub_plots[1], figsize=fig_size)
axs = axs.flatten()
unique_segments = df['Tc_nuevo_segmento'].unique()

for ax, unique in zip(axs, unique_segments):
    dataframe = df[df["Tc_nuevo_segmento"] == unique]
    dataframe['Td_decil'] = round(dataframe['Td_decil'].astype(float)).astype(int)
    dataframe.sort_values('Td_decil', ascending=False, inplace=True) 
    ax.plot(dataframe['Td_decil'], dataframe['Td_wr_n_avg'], label='Winrate Promedio', marker='o', color='#016fb9')
    ax.axhline(y=dataframes[unique], color='black', linestyle='--', label='Winrate Natural')
    ax.annotate(f'{dataframes[unique]*100:.2f}', (10, dataframes[unique]))

    # Add annotations
    for x, y in zip(dataframe['Td_decil'], dataframe['Td_wr_n_avg']):
        ax.annotate(f'{y/dataframes[unique]:.2f}', (x, y))

    ax.set_xlabel('Decil')
    ax.set_ylabel('Winrate')
    ax.set_title(f'Curva Lift - {unique}')
    ax.legend()
    ax.yaxis.set_major_formatter(PercentFormatter(1))

plt.show()
plt.tight_layout() 
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #VI) Cantidad de Datos

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_mod_inv_lift_fm_seg limit 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   tf_fecha,
# MAGIC   'DAP' as Tc_modelo,
# MAGIC   AVG(Td_wr_n)  as Td_wr_n_avg,
# MAGIC   SUM(Te_exito) as Te_exito,
# MAGIC   SUM(Te_clientes)  as Te_clientes
# MAGIC FROM analytics_inversiones.t_pdlb_mod_inv_lift_dap_seg
# MAGIC where Tf_fecha between 202212 and 202402
# MAGIC group by 1
# MAGIC
# MAGIC union all
# MAGIC
# MAGIC SELECT
# MAGIC   tf_fecha,
# MAGIC   'FFMM' as Tc_modelo,
# MAGIC   AVG(Td_wr_n)  as Td_wr_n_avg,
# MAGIC   SUM(Te_exito) as Te_exito,
# MAGIC   SUM(Te_clientes)  as Te_clientes
# MAGIC FROM analytics_inversiones.t_pdlb_mod_inv_lift_fm_seg
# MAGIC where Tf_fecha between 202212 and 202402
# MAGIC group by 1
# MAGIC order by 1

# COMMAND ----------

# MAGIC %sql
# MAGIC                     SELECT
# MAGIC                       Tc_nuevo_segmento,
# MAGIC                       Td_decil,
# MAGIC                       AVG(Td_wr_n) as Td_wr_n_avg
# MAGIC                     FROM analytics_inversiones.t_pdlb_mod_inv_prof_lift_seg
# MAGIC                     where Te_periodo_ref between 202301 and 202312
# MAGIC                     group by 1,2

# COMMAND ----------

import matplotlib.ticker as mticker

def letterForPlot(path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"):
    prop = fm.FontProperties(fname=path)
    new_font = fm.FontEntry(fname=path, name=prop.get_name())
    sns.set(font=prop.get_name(), style='white')
    fm.fontManager.ttflist.append(new_font)

def createBarplotwithNumbers(df, x, y, figsize=(30,20), my_palette = ['#007ed2', '#0360a0', '#009539'], font_size=20):
    letterForPlot()
    fig, ax = plt.subplots(figsize=figsize)
    df = df.sort_values(by=y)
    bars = ax.bar(df[x], df[y], color=my_palette[0])

    # Función para poner etiquetas en las barras
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,f'{height:.0%}',ha='center', va='bottom', fontsize=font_size-10)  

    autolabel(bars)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.tick_params(axis='y', labelsize=font_size)
    ax.tick_params(axis='x', labelsize=font_size)
    plt.xticks(rotation=90, )
    plt.show()


# COMMAND ----------

import matplotlib.ticker as mticker

def letterForPlot(path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"):
    prop = fm.FontProperties(fname=path)
    new_font = fm.FontEntry(fname=path, name=prop.get_name())
    sns.set(font=prop.get_name(), style='white')
    fm.fontManager.ttflist.append(new_font)

def createBarplotwithNumbers(df, x, y, figsize=(30,20), my_palette = ['#007ed2', '#0360a0', '#009539'], font_size=20):
    letterForPlot()
    fig, ax = plt.subplots(figsize=figsize)
    df = df.sort_values(by=y)
    bars = ax.bar(df[x], df[y], color=my_palette[0])

    # Función para poner etiquetas en las barras
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,f'{height:.0%}',ha='center', va='bottom', fontsize=font_size)  

    autolabel(bars)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.tick_params(axis='y', labelsize=font_size)
    ax.tick_params(axis='x', labelsize=font_size)
    plt.xticks(rotation=90, )
    plt.show()

# COMMAND ----------

query = """
-- N de clienteas acutales
SELECT 
	Te_periodo_ref
	, Tc_origen
	, COUNT(DISTINCT Te_rut)      as Te_clientes
	, SUM(CASE WHEN Te_monto_clp > 5e6 THEN 1 ELSE 0 END) as Te_exito
FROM (
	SELECT
		Te_rut
		, YEAR(Tf_fecha)*100+MONTH(Tf_fecha)	as	Te_periodo_ref
		, 'DAP' 			as Tc_origen
		, SUM(Te_monto)		as Te_monto_clp 
	FROM DL_BP_BPriv.T_AI_BASE_DAP_aux -- base de operaciones dap
	GROUP BY 
		1,2
	
	UNION ALL 
	
	SELECT
		Te_rut
		, YEAR(Tf_fecha)*100+MONTH(Tf_fecha)	as	Te_periodo_ref
		, 'FFMM'
		, SUM(Te_monto)		as Te_monto_clp
	FROM DL_BP_BPriv.T_AI_MaestroEventos -- base de operaciones diferentes a DAP
	WHERE 
		Tc_origen = 'FFMM'
	GROUP BY 
		1,2)A
group by 1,2
"""
datafromTeradata(query, "pdelabo", "teradata", "t_pdlb_mod_inv_n_datos")

# COMMAND ----------

df = spark.sql("""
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
plt.xticks(fontsize=font_size, rotation=90) # Eje X
plt.yticks(fontsize=font_size) # Eje Y
plt.xlabel("") # Eje Y
plt.ylabel("") # Eje Y

# Cambiamos el tamaño de la letra de la leyenda
plt.legend(fontsize=font_size)

# Mostramos el gráfico
plt.show()