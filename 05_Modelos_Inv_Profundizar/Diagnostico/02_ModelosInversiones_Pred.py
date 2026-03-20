# Databricks notebook source
# MAGIC %md
# MAGIC **Notebook de diagnostico de los modelos de Profundizar de Inversiones y de Crecer: 15 y 16**
# MAGIC Se plantea el desafío de ver como ajustan los modelos on-premise actuales que estan corriendo con las variables definidas. La evaluacion se requiere para eventualmente ajustarlos y arreglarlos. 
# MAGIC
# MAGIC **Tablas relevantes:**
# MAGIC 1. MKT_CRM_ANALYTICS_TB.MP_INV_PROB_HIST -> output actual
# MAGIC 2. MKT_CRM_ANALYTICS_TB.MP_BCI_TABLON_ANALITICO_HIST -> features actual

# COMMAND ----------

# MAGIC %md
# MAGIC #I) Inicializacion

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Librerías

# COMMAND ----------

# MAGIC %pip install category_encoders==1.2.6 scikit-learn==0.21.3 xgboost==0.7.post3

# COMMAND ----------

import pandas as pd
from sklearn.base import TransformerMixin
from sklearn.metrics import confusion_matrix
from sklearn.externals import joblib
import numpy as np
import xgboost as xgb
import csv
import os
from pyspark.sql import DataFrame
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager as fm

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
def datafromTeradata(query, user_td, pass_td):
  df = spark.read \
      .format("jdbc") \
      .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
      .option("driver", "com.teradata.jdbc.TeraDriver") \
      .option("query", query) \
      .option("user", 'pdelabo') \
      .option("password", 'teradata') \
      .option("numPartitions", 5) \
      .load().toPandas()
  return df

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

query_captura = """
select 
  fecha_ref,rut,max_saldo_cct_1m,aum_estimada,fm_competitivo_rentabilidad_90d,avg_saldo_cct_1m,fm_deposito_efectivo_rentabilidad_360d,inv_prom_saldo_dap_12m,evol_inver_tot_3m_6m,evol_inver_tot_6m_12m,max_saldo_cct_3m,COALESCE(ult_endeud_sbif, 0) ult_endeud_sbif,renta,evol_cupo_nac_tc_6m_12m,edad,num_int_1m,max_abono_cct_1m,fm_competitivo_rentabilidad_360d,ant_ultimo_fmu,inv_max_saldo_fm_12m,ant_inversiones,antiguedad_global,max_saldo_cct_12m,fm_competitivo_rentabilidad_30d,fm_ggd_ahorro_rentabilidad_360d 
from MKT_CRM_ANALYTICS_TB.mp_bci_tablon_analitico 
WHERE 
  CATEGORIA_INVERSION = 'CAPTURA'
"""

query_profundizar = """
SELECT 
  fecha_ref,rut,inv_max_saldo_dap_invertido_12m,max_saldo_cct_1m,inv_max_saldo_dap_3m,recencia_cierre_dap,COALESCE(ult_inver_tot,0)  ult_inver_tot,inv_max_saldo_fm_3m,ult_cup_lin_fuera_sbif,inv_min_saldo_total_3m,aum_estimada,avg_saldo_cct_1m,edad,max_saldo_cct_12m,estimacion_renta_tot,fm_ggd_ahorro_rentabilidad_30d,suc_a_aad,proximo_vencimiento_cons,antiguedad_global, ant_auto_new,COALESCE(ipc_var_porcentual,0) ipc_var_porcentual,inv_max_saldo_acc_12m,inv_max_saldo_fm_12m,inv_prop_fm_cartera,inv_max_saldo_total_12m,max_saldo_cct_3m,max_abono_cct_1m,cobre_var_porcentual,fm_gran_valor_rentabilidad_360d,inv_prom_saldo_fm_invertido_6m,ant_ultimo_fmu,renta,rentabilidad_ffmm_ponderado_30d,fm_ggd_ahorro_rentabilidad_90d,inv_prop_fm_t2t8_cartera,ipsa_var_porcentual 
from MKT_CRM_ANALYTICS_TB.mp_bci_tablon_analitico 
WHERE 
  CATEGORIA_INVERSION = 'PROFUNDIZAR'
"""

df_captura = datafromTeradata(query_captura, 'pdelabo', 'teradata')
df_profundizar = datafromTeradata(query_profundizar, 'pdelabo', 'teradata')

# COMMAND ----------

# MAGIC %md
# MAGIC sd_captura = spark.createDataFrame(df_captura)
# MAGIC sd_captura.createOrReplaceTempView("sd_captura")
# MAGIC sd_profundizar = spark.createDataFrame(df_profundizar)
# MAGIC sd_profundizar.createOrReplaceTempView("sd_profundizar")

# COMMAND ----------

# MAGIC %md
# MAGIC ### b. Lectura PKL

# COMMAND ----------

path = '/Workspace/Users/pdelabo@bci.cl/Modelos de Inversiones/Binarios/'
modelo_captura_dap = joblib.load(path+'modelo_captura_dap.pkl')
modelo_captura_ffmm = joblib.load(path+'modelo_captura_ffmm.pkl')
modelo_profundizar_dap = joblib.load(path+'modelo_profundizar_dap.pkl', mmap_mode='r')
modelo_profundizar_ffmm = joblib.load(path+'modelo_profundizar_ffmm.pkl')

# COMMAND ----------

# MAGIC %md
# MAGIC ##c. Variables que entran al modelo

# COMMAND ----------

df_captura = spark.sql("""SElECT * FROM analytics_inversiones.t_pdlb_modelos_inv_captura""").toPandas()
df_profundizar = spark.sql("""SElECT * FROM analytics_inversiones.t_pdlb_modelos_inv_profundizar""").toPandas()

# COMMAND ----------

df_captura.columns = df_captura.columns.str.lower()
df_profundizar.columns = df_profundizar.columns.str.lower()

# COMMAND ----------

## Modelo Captura: DAP
X_captura_dap = df_captura[['max_saldo_cct_1m',
                            'aum_estimada','fm_competitivo_rentabilidad_90d','avg_saldo_cct_1m', 'fm_deposito_efectivo_rentabilidad_360d','inv_prom_saldo_dap_12m','evol_inver_tot_3m_6m','evol_inver_tot_6m_12m','max_saldo_cct_3m','ult_endeud_sbif','renta','evol_cupo_nac_tc_6m_12m','edad','num_int_1m','max_abono_cct_1m']]

## Modelo Captura: FFMM
X_captura_ffmm = df_captura[['fm_competitivo_rentabilidad_360d',
                             'aum_estimada','avg_saldo_cct_1m', 'evol_inver_tot_3m_6m','max_saldo_cct_1m','ant_ultimo_fmu','edad','inv_max_saldo_fm_12m','evol_inver_tot_6m_12m','ant_inversiones','antiguedad_global','max_saldo_cct_12m','fm_competitivo_rentabilidad_30d','renta','fm_ggd_ahorro_rentabilidad_360d' ]]

## Modelo Profundizar: DAP
X_profundizar_dap = df_profundizar[['inv_max_saldo_dap_invertido_12m','max_saldo_cct_1m',
                                    'inv_max_saldo_dap_3m','recencia_cierre_dap','ult_inver_tot','inv_max_saldo_fm_3m', 'ult_cup_lin_fuera_sbif','inv_min_saldo_total_3m','aum_estimada','avg_saldo_cct_1m','edad', 'max_saldo_cct_12m','estimacion_renta_tot','fm_ggd_ahorro_rentabilidad_30d','suc_a_aad', 'proximo_vencimiento_cons','antiguedad_global','ant_auto_new','ipc_var_porcentual']]

## Modelo Profundizar: FFMM
X_profundizar_ffmm = df_profundizar[['inv_max_saldo_acc_12m', 'inv_max_saldo_fm_12m','aum_estimada',
                                     'max_saldo_cct_1m','edad','inv_prop_fm_cartera','inv_max_saldo_total_12m','max_saldo_cct_3m', 'max_abono_cct_1m','cobre_var_porcentual','ant_auto_new','fm_gran_valor_rentabilidad_360d', 'inv_prom_saldo_fm_invertido_6m','ant_ultimo_fmu','ult_cup_lin_fuera_sbif','renta', 'rentabilidad_ffmm_ponderado_30d','fm_ggd_ahorro_rentabilidad_90d','inv_prop_fm_t2t8_cartera', 'ipsa_var_porcentual']]

# COMMAND ----------

# MAGIC %md
# MAGIC ##d. Predicciones

# COMMAND ----------

variables_dap = ['inv_max_saldo_dap_invertido_12m','max_saldo_cct_1m','inv_max_saldo_dap_3m','recencia_cierre_dap','ult_inver_tot','inv_max_saldo_fm_3m', 'ult_cup_lin_fuera_sbif','inv_min_saldo_total_3m','aum_estimada','avg_saldo_cct_1m','edad', 'max_saldo_cct_12m','estimacion_renta_tot','fm_ggd_ahorro_rentabilidad_30d','suc_a_aad', 'proximo_vencimiento_cons','antiguedad_global','ant_auto_new','ipc_var_porcentual']
pesos_dap = modelo_profundizar_dap.feature_importances_
data_dap = {'Variables': variables_dap, 'Pesos': pesos_dap}
df_dap = pd.DataFrame(data_dap)
sdf_dap = spark.createDataFrame(df_dap)
sdf_dap.write.mode("overwrite").saveAsTable("analytics_inversiones.t_pdlb_modinv_prof_dap")

variables_fm = ['inv_max_saldo_acc_12m', 'inv_max_saldo_fm_12m','aum_estimada',
'max_saldo_cct_1m','edad','inv_prop_fm_cartera','inv_max_saldo_total_12m','max_saldo_cct_3m', 'max_abono_cct_1m','cobre_var_porcentual','ant_auto_new','fm_gran_valor_rentabilidad_360d', 'inv_prom_saldo_fm_invertido_6m','ant_ultimo_fmu','ult_cup_lin_fuera_sbif']
pesos_fm = modelo_captura_ffmm.feature_importances_
data_fm = {'Variables': variables_fm, 'Pesos': pesos_fm}
df_fm = pd.DataFrame(data_fm)
sdf_fm = spark.createDataFrame(df_fm)
sdf_fm.write.mode("overwrite").saveAsTable("analytics_inversiones.t_pdlb_modinv_prof_fm")

# COMMAND ----------

import matplotlib.ticker as mticker

def create_barplot(df1, df2, columnX, columnY, fig_size, my_palette, size):
    # Crear la figura y los ejes
    fig, ax = plt.subplots(2, 1, figsize=(size[0], size[1]))

    # Crear el gráfico de barras para df1
    barplot1 = sns.barplot(data=df1, x=columnX, y=columnY, palette=my_palette, ax=ax[0], orient='h')  

    # Crear el gráfico de barras para df2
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
df_fm = pd.DataFrame(data_fm)
df_dap = pd.DataFrame(data_dap)

df_dap = df_dap.sort_values("Pesos", ascending=False)
df_fm = df_fm.sort_values("Pesos", ascending=False)

create_barplot(df_dap[:5],df_fm[:5], "Pesos",  "Variables", 30, ["#0360a0"], (20, 30))

# COMMAND ----------

# Captura
Prop_captura_dap = pd.DataFrame({"Captura_dap": modelo_captura_dap.predict_proba(X_captura_dap)[:,1]})
Prop_captura_ffmm = pd.DataFrame({"Captura_ffmm": modelo_captura_ffmm.predict_proba(X_captura_ffmm)[:,1]})
rutero_captura = pd.DataFrame({"rut":df_captura["rut"]}).reset_index()

# Profundizar
Prop_profundizar_dap = pd.DataFrame({"Profundizar_dap": modelo_profundizar_dap.predict_proba(X_profundizar_dap)[:,1]})
Prop_profundizar_ffmm = pd.DataFrame({"Profundizar_ffmm": modelo_profundizar_ffmm.predict_proba(X_profundizar_ffmm)[:,1]})
rutero_profundizar = pd.DataFrame({"rut":df_profundizar["rut"]}).reset_index()

# COMMAND ----------

# MAGIC %md
# MAGIC ##e. Tablones de Probabilidades (Output)
# MAGIC Tablones que se cargan en la tabla **MKT_CRM_ANALYTICS_TB.MP_INV_PROB_HIST**<br>
# MAGIC 1. Modelo 13: Captura DAP
# MAGIC 2. Modelo 14: Captura FFMM (incluye acciones)
# MAGIC 3. Modelo 15: Profundizar DAP
# MAGIC 4. Modelo 16: Profundizar FFMM (incluye acciones)

# COMMAND ----------

# MAGIC %md
# MAGIC ###i. Crear tablones

# COMMAND ----------

## 1.-  Tablon carga a Teradata Captura: DAP 
maxVal = 0.995
Tablon1['rut'] = Tablon1['rut'].astype(int)
Tablon1['Fecha_Ref'] =  data_captura.fecha_ref.astype(int)
Tablon1['MODELO_ID'] =  13
Tablon1['prob'] = Tablon1['Captura_dap'].astype(float)
Tablon1['prob2'] = devuelve_tasa_natural(tasa_natural = 0.001 , tasa_ajuste =0.05 ,tablon = Tablon1['prob'] )
Tablon1['valor'] = (Tablon1['prob2']*0.45) #Tasa ajuste proporcion natural
Tablon1['valor'] = Tablon1['valor'].where(Tablon1['valor'] <= maxVal, maxVal).astype(float)
Tablon_captura_dap = Tablon1[['rut','Fecha_Ref','MODELO_ID','valor']]
Tablon_captura_dap = Tablon_captura_dap.round(4)

## 2.-  Tablon carga a Teradata Captura: FFMM 
maxVal = 0.995
Tablon2['rut'] = Tablon2['rut'].astype(int)
Tablon2['Fecha_Ref'] =  data_captura.fecha_ref.astype(int)
Tablon2['MODELO_ID'] =  14
Tablon2['prob'] = Tablon2['Captura_ffmm'].astype(float)
Tablon2['prob'] = devuelve_tasa_natural(tasa_natural = 0.0005 , tasa_ajuste =0.05 ,tablon = Tablon2['prob'] )
Tablon2['valor'] = (Tablon2['prob']*0.55) # Tasa Ajuste proporcion natural
Tablon2['valor'] = Tablon2['valor'].where(Tablon2['valor'] <= maxVal, maxVal).astype(float)
Tablon_captura_ffmm = Tablon2[['rut','Fecha_Ref','MODELO_ID','valor']]
Tablon_captura_ffmm = Tablon_captura_ffmm.round(4) 

## 3.-  Tablon carga a Teradata Profundizar: DAP 
maxVal = 0.995
Tablon3['rut'] = Tablon3['rut'].astype(int)
Tablon3['Fecha_Ref'] =  data_prof.fecha_ref.astype(int)
Tablon3['MODELO_ID'] =  15
Tablon3['prob'] = Tablon3['Prof_dap'].astype(float)
Tablon3['prob2'] = devuelve_tasa_natural(tasa_natural = 0.0149 , tasa_ajuste =0.05 ,tablon = Tablon3['prob'] )
Tablon3['valor'] = (Tablon3['prob2']*0.65*2.8)
Tablon3['valor'] = Tablon3['valor'].where(Tablon3['valor'] <= maxVal, maxVal).astype(float)
Tablon_profundizar_dap = Tablon3[['rut','Fecha_Ref','MODELO_ID','valor']]
Tablon_profundizar_dap = Tablon_profundizar_dap.round(4)

## 3.-  Tablon carga a Teradata Profundizar: FFMM 
maxVal = 0.995
Tablon4['rut'] = Tablon4['rut'].astype(int)
Tablon4['Fecha_Ref'] =  data_prof.fecha_ref.astype(int)
Tablon4['MODELO_ID'] =  16
Tablon4['prob'] = Tablon4['Prof_ffmm'].astype(float)
Tablon4['prob2'] = devuelve_tasa_natural(tasa_natural = 0.0127 , tasa_ajuste =0.05 ,tablon = Tablon4['prob'] )
Tablon4['valor'] = (Tablon4['prob2']*0.35*2.8).astype(float)
Tablon4['valor'] = Tablon4['valor'].where(Tablon4['valor'] <= maxVal, maxVal).astype(float)
Tablon_profundizar_ffmm = Tablon4[['rut','Fecha_Ref','MODELO_ID','valor']]
Tablon_profundizar_ffmm = Tablon_profundizar_ffmm.round(4)

# COMMAND ----------

# MAGIC %md
# MAGIC ###ii. Push a Teradata

# COMMAND ----------

user = 'pdelabo'
password = 'teradata'
BD_TEMP_ANALYTICS = 'EDW_TempUsu'

upDataFromDatabricks(Tablon_captura_dap, BD_TEMP_ANALYTICS+".T_PRE_INV_mod_13", user, password)
upDataFromDatabricks(Tablon_captura_dap, BD_TEMP_ANALYTICS+".T_PRE_INV_mod_14", user, password)
upDataFromDatabricks(Tablon_captura_dap, BD_TEMP_ANALYTICS+".T_PRE_INV_mod_15", user, password)
upDataFromDatabricks(Tablon_captura_dap, BD_TEMP_ANALYTICS+".T_PRE_INV_mod_16", user, password)

# COMMAND ----------

# MAGIC %md
# MAGIC ##f. Feature Importance

# COMMAND ----------

xgb_clf_ten = clf_50.named_steps['xgbclassifier']
feature_importance = xgb_clf_ten.get_booster().get_score(importance_type='gain')
feature_importance = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
feature_importance = sorted(feature_importance, key=lambda x: x[1], reverse=True)

# Calcula la importancia total
total_importance = sum([i[1] for i in feature_importance])

# Selecciona las 10 principales características y convierte la importancia a porcentaje
top_10_features = [(i[0], (i[1] / total_importance) * 100) for i in feature_importance[:10]]

# Divide los datos en nombres de las características y la importancia
features = [i[0] for i in top_10_features]
importance = [i[1] for i in top_10_features]

# Crea índices para el eje y
y_pos = np.arange(len(features))

# Crea el gráfico de barras
plt.figure(figsize=[10,8])
bars = plt.barh(y_pos, importance, align='center', color='#1255cc', edgecolor='white')

# Uso de fuente personalizada para el título y el eje X
plt.yticks(y_pos, features, fontproperties=fuente_propia)
plt.gca().invert_yaxis()
#plt.xlabel('Importancia (%)', fontproperties=fuente_propia,fontsize=16)
#plt.ylabel('Variable', fontproperties=fuente_propia,fontsize=16)
plt.title('10 características más importantes ('+str(round(pd.DataFrame(top_10_features, columns=['feature', 'importance'])['importance'].sum(),0))+' %)',fontproperties=fuente_propia, fontsize=22)

ax = plt.gca()
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontproperties(fuente_propia)
    label.set_size(16)
# Agrega anotaciones a las barras
for bar in bars:
    plt.gca().text(bar.get_width() - 2.5, bar.get_y() + bar.get_height()/3, 
                 str(round(bar.get_width(), 1))+'%', color='white', fontsize=14,
                 fontproperties=fuente_propia)

plt.show()