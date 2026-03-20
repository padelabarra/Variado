# Databricks notebook source
# MAGIC %md
# MAGIC #Prototipo de Modelos de Profundizar
# MAGIC La lógica corresponde a un flujo de datos que permita  entrenar y experimentar resultados de manera sencilla respecto al modelo de profundizar. Se busca lo siguiente:
# MAGIC 1. Incluir nuevas features (mercado, demográficas, saldos de inversiones, etc)
# MAGIC 2. Cambiar el PO: incluyendo nuevos clientes (BPR; CFI; Ecosistema) 
# MAGIC 3. Mezclar los modelos en único modelo de predicción
# MAGIC
# MAGIC Este notebook corresponde a la **experimentación**.
# MAGIC
# MAGIC Comentarios:
# MAGIC - Ojo con imputar NA, hay dos tipos: tipo aleatorio y otro deterministico
# MAGIC - Data profiling -> modelo rapido -> filtro por correlacion -> sobre las ultimas logica de NA <br>
# MAGIC **si vamos a imputar debemos tener logica de imputar** <br>
# MAGIC [Logica de imputación de NULLS](https://docs.google.com/spreadsheets/d/1rVdKBnl9GQJ6aG5oEe0M6KnR5gpZyjudJsWmcfU0AqY/edit?gid=0#gid=0)

# COMMAND ----------

# MAGIC %md
# MAGIC ##I. Importe Librerias

# COMMAND ----------

import numpy as np
import pandas as pd
import mlflow
import matplotlib.pylab as plt
from sklearn import metrics
from datetime import datetime
from dateutil.relativedelta import relativedelta

# models
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import xgboost
from xgboost import XGBClassifier
import lightgbm
from lightgbm import LGBMClassifier

# metricas
from scipy.stats import norm
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.calibration import CalibratedClassifierCV
import os
import uuid
import shutil
import databricks.automl_runtime
from databricks import feature_store
from pyspark.sql.functions import rand
from pyspark.sql.types import FloatType
import databricks.automl_runtime

# COMMAND ----------

# MAGIC %md
# MAGIC ##II. Inicializacion

# COMMAND ----------

# MAGIC %md
# MAGIC ###a. Parametros

# COMMAND ----------

# MAGIC %md
# MAGIC BORRAR
# MAGIC # Periodos que entran
# MAGIC train_start = 202301
# MAGIC train_end = 202303
# MAGIC validation_end = 202304
# MAGIC test_start = 202305
# MAGIC test_end = 202306
# MAGIC
# MAGIC # Columnas y parametros de corrida
# MAGIC target_col = "Te_inv_disp"
# MAGIC period_col = "Te_periodo_ref"
# MAGIC data_table = "dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_CASTED"
# MAGIC proportion_1s = 0.1
# MAGIC seed_value = 42
# MAGIC
# MAGIC # Nombre del registro
# MAGIC fecha_actual = datetime.now()
# MAGIC fecha = fecha_actual.strftime("%Y-%m-%d")  
# MAGIC name_run = fecha+"__"+data_table+"__"+target_col
# MAGIC classifier = LGBMClassifier()

# COMMAND ----------

# Periodos que entran
train_start = int(dbutils.widgets.get("train_start"))
train_end = int(dbutils.widgets.get("train_end"))
validation_end = int(dbutils.widgets.get("validation_end"))
test_start = int((datetime.strptime(str(validation_end), '%Y%m') + relativedelta(months=1)).strftime('%Y%m'))
test_end = int(dbutils.widgets.get("test_end"))

# Columnas y parametros de corrida
target_col = dbutils.widgets.get("target_col")
period_col = dbutils.widgets.get("period_col")
data_table = dbutils.widgets.get("data_table")
proportion_1s = 0.1
seed_value = 42

# Nombre del registro
fecha_actual = datetime.now()
fecha = fecha_actual.strftime("%Y-%m-%d")  
name_run = fecha+"__"+data_table+"__"+target_col
classifier = LGBMClassifier()

# COMMAND ----------

# MAGIC %md
# MAGIC ###b. Data Challenger

# COMMAND ----------

# Datos para particionar
data = spark.sql( f"""
                    SELECT 
                        * 
                    FROM 
                        {data_table}
                    WHERE 
                        {period_col} >= {train_start}
                        and {period_col} <= {test_end}
                        and {period_col} IS NOT NULL
                """).toPandas()

# COMMAND ----------

# Imputar ceros a los NULLS
nulls_cols_zero_strategy = ['ID_EVOL_CUPO_NAC_TC_6M_12M'
,'ID_NUM_INT_1M'
,'ID_MAX_SALDO_CCT_12M'
,'ID_MAX_SALDO_CCT_1M'
,'ID_MAX_ABONO_CCT_1M'
,'ID_MAX_SALDO_CCT_3M'
,'ID_AVG_SALDO_CCT_1M'
,'ID_EVOL_INVER_TOT_6M_12M'
,'Te_num_acreededores'
,'Td_deuda_ext'
,'Td_mora_vencida_60_90d'
,'Td_mora_castigada_90d'
,'Td_deuda_SF_ind'
,'Td_deuda_SF_dir'
,'Te_monto_linea_sistema'
,'Td_mora_castigada_90d_AVG_3m'
,'Td_deuda_SF_ind_MAX_3m'
,'Te_monto_linea_sistema_AVG_3m'
,'Td_mora_castigada_90d_MAX_3m'
,'Td_deuda_SF_dir_MAX_3m'
,'Td_deuda_SF_dir_AVG_3m'
,'Te_num_acreededores_AVG_3m'
,'Td_mora_vencida_60_90d_AVG_3m'
,'Td_deuda_SF_ind_AVG_3m'
,'Te_monto_linea_sistema_MAX_3m'
,'Td_mora_vencida_60_90d_MAX_3m'
,'Te_num_acreededores_MAX_3m'
,'Td_deuda_SF_ind_MAX_6m'
,'Td_mora_vencida_60_90d_AVG_6m'
,'Te_monto_linea_sistema_AVG_6m'
,'Te_monto_linea_sistema_MAX_6m'
,'Td_mora_vencida_60_90d_MAX_6m'
,'Td_mora_castigada_90d_MAX_6m'
,'Td_deuda_SF_ind_AVG_6m'
,'Td_mora_castigada_90d_AVG_6m'
,'Td_deuda_SF_dir_AVG_6m'
,'Te_num_acreededores_MAX_6m'
,'Te_num_acreededores_AVG_6m'
,'Td_deuda_SF_dir_MAX_6m'
,'Td_deuda_SF_dir_AVG_12m'
,'Td_deuda_SF_ind_MAX_12m'
,'Td_mora_vencida_60_90d_MAX_12m'
,'Te_monto_linea_sistema_AVG_12m'
,'Td_mora_castigada_90d_AVG_12m'
,'Te_monto_linea_sistema_MAX_12m'
,'Td_mora_vencida_60_90d_AVG_12m'
,'Te_num_acreededores_AVG_12m'
,'Td_mora_castigada_90d_MAX_12m'
,'Td_deuda_SF_dir_MAX_12m'
,'Te_num_acreededores_MAX_12m'
,'Td_deuda_SF_ind_AVG_12m'
,'Te_n_disp_cdb_SUM_3m'
,'Te_monto_disp_agf_AVG_3m'
,'Te_monto_disp_wm_AVG_3m'
,'Te_monto_entr_otros_AVG_3m'
,'Te_monto_entr_cdb_AVG_3m'
,'Te_monto_disp_cdb_AVG_3m'
,'Te_monto_entr_agf_MAX_3m'
,'Te_monto_AVG_3m'
,'Te_n_disp_MAX_3m'
,'Te_n_entr_agf_MAX_3m'
,'Te_monto_disp_cdb_MAX_3m'
,'Te_monto_entr_cdb_MAX_3m'
,'Te_monto_entr_agf_AVG_3m'
,'Te_n_entr_MAX_3m'
,'Te_monto_disp_otros_SUM_3m'
,'Te_n_disp_AVG_3m'
,'Te_monto_MAX_3m'
,'Te_monto_disp_cdb_SUM_3m'
,'Te_n_entr_cdb_MAX_3m'
,'Te_n_entr_agf_AVG_3m'
,'Te_n_entr_AVG_3m'
,'Te_monto_entr_wm_AVG_3m'
,'Te_n_entr_wm_MAX_3m'
,'Te_n_disp_agf_AVG_3m'
,'Te_n_disp_otros_MAX_3m'
,'Te_monto_entr_MAX_3m'
,'Te_monto_disp_agf_MAX_3m'
,'Te_monto_disp_otros_AVG_3m'
,'Te_n_disp_wm_AVG_3m'
,'Te_n_disp_SUM_3m'
,'Te_n_entr_otros_MAX_3m'
,'Te_monto_disp_wm_SUM_3m'
,'Te_n_entr_cdb_AVG_3m'
,'Te_n_disp_cdb_AVG_3m'
,'Te_n_disp_agf_SUM_3m'
,'Te_monto_SUM_3m'
,'Te_monto_disp_agf_SUM_3m'
,'Te_monto_disp_AVG_3m'
,'Te_n_entr_otros_AVG_3m'
,'Te_n_disp_wm_SUM_3m'
,'Te_n_disp_otros_SUM_3m'
,'Te_n_entr_wm_AVG_3m'
,'Te_n_disp_agf_MAX_3m'
,'Te_monto_disp_wm_MAX_3m'
,'Te_monto_entr_wm_MAX_3m'
,'Te_n_disp_otros_AVG_3m'
,'Te_monto_entr_AVG_3m'
,'Te_monto_disp_otros_MAX_3m'
,'Te_monto_disp_MAX_3m'
,'Te_n_disp_cdb_MAX_3m'
,'Te_n_disp_wm_MAX_3m'
,'Te_monto_entr_otros_MAX_3m'
,'Te_n_entr_otros_AVG_6m'
,'Te_n_entr_wm_AVG_6m'
,'Te_monto_entr_MAX_6m'
,'Te_n_disp_otros_AVG_6m'
,'Te_monto_disp_cdb_AVG_6m'
,'Te_monto_entr_wm_AVG_6m'
,'Te_monto_entr_cdb_AVG_6m'
,'Te_n_disp_MAX_6m'
,'Te_n_entr_cdb_MAX_6m'
,'Te_n_disp_AVG_6m'
,'Te_n_entr_cdb_AVG_6m'
,'Te_monto_AVG_6m'
,'Te_monto_disp_wm_SUM_6m'
,'Te_monto_disp_cdb_SUM_6m'
,'Te_monto_disp_otros_SUM_6m'
,'Te_monto_entr_otros_AVG_6m'
,'Te_monto_disp_agf_MAX_6m'
,'Te_n_entr_AVG_6m'
,'Te_monto_disp_otros_AVG_6m'
,'Te_n_entr_MAX_6m'
,'Te_n_disp_SUM_6m'
,'Te_n_disp_agf_MAX_6m'
,'Te_monto_disp_AVG_6m'
,'Te_monto_disp_otros_MAX_6m'
,'Te_monto_disp_wm_MAX_6m'
,'Te_n_disp_cdb_MAX_6m'
,'Te_monto_disp_MAX_6m'
,'Te_n_disp_otros_SUM_6m'
,'Te_n_entr_otros_MAX_6m'
,'Te_n_disp_wm_MAX_6m'
,'Te_monto_MAX_6m'
,'Te_n_disp_otros_MAX_6m'
,'Te_n_entr_wm_MAX_6m'
,'Te_monto_entr_otros_MAX_6m'
,'Te_monto_disp_agf_AVG_6m'
,'Te_n_disp_wm_SUM_6m'
,'Te_monto_entr_cdb_MAX_6m'
,'Te_monto_SUM_6m'
,'Te_n_entr_agf_AVG_6m'
,'Te_n_disp_agf_SUM_6m'
,'Te_n_disp_cdb_SUM_6m'
,'Te_n_disp_agf_AVG_6m'
,'Te_n_entr_agf_MAX_6m'
,'Te_n_disp_cdb_AVG_6m'
,'Te_n_disp_wm_AVG_6m'
,'Te_monto_disp_agf_SUM_6m'
,'Te_monto_entr_agf_MAX_6m'
,'Te_monto_disp_wm_AVG_6m'
,'Te_monto_entr_wm_MAX_6m'
,'Te_monto_disp_cdb_MAX_6m'
,'Te_monto_entr_agf_AVG_6m'
,'Te_monto_entr_AVG_6m'
,'Te_n_disp_AVG_12m'
,'Te_monto_disp_otros_SUM_12m'
,'Te_monto_disp_wm_SUM_12m'
,'Te_monto_disp_cdb_AVG_12m'
,'Te_monto_entr_wm_AVG_12m'
,'Te_monto_entr_cdb_MAX_12m'
,'Te_n_disp_agf_AVG_12m'
,'Te_n_entr_wm_MAX_12m'
,'Te_n_entr_MAX_12m'
,'Te_monto_entr_wm_MAX_12m'
,'Te_monto_disp_agf_MAX_12m'
,'Te_monto_disp_otros_AVG_12m'
,'Te_monto_entr_AVG_12m'
,'Te_monto_AVG_12m'
,'Te_n_entr_agf_AVG_12m'
,'Te_n_entr_AVG_12m'
,'Te_monto_entr_cdb_AVG_12m'
,'Te_n_disp_SUM_12m'
,'Te_n_disp_cdb_SUM_12m'
,'Te_n_entr_otros_MAX_12m'
,'Te_monto_disp_wm_MAX_12m'
,'Te_n_disp_otros_MAX_12m'
,'Te_n_entr_otros_AVG_12m'
,'Te_n_entr_cdb_AVG_12m'
,'Te_n_disp_MAX_12m'
,'Te_monto_entr_agf_AVG_12m'
,'Te_n_disp_agf_MAX_12m'
,'Te_monto_disp_agf_SUM_12m'
,'Te_monto_disp_cdb_SUM_12m'
,'Te_monto_entr_MAX_12m'
,'Te_n_disp_cdb_MAX_12m'
,'Te_monto_entr_otros_MAX_12m'
,'Te_n_disp_otros_SUM_12m'
,'Te_monto_disp_wm_AVG_12m'
,'Te_monto_entr_agf_MAX_12m'
,'Te_n_entr_cdb_MAX_12m'
,'Te_monto_disp_agf_AVG_12m'
,'Te_n_disp_agf_SUM_12m'
,'Te_n_disp_wm_AVG_12m'
,'Te_monto_disp_otros_MAX_12m'
,'Te_n_disp_wm_MAX_12m'
,'Te_monto_SUM_12m'
,'Te_monto_MAX_12m'
,'Te_n_disp_cdb_AVG_12m'
,'Te_n_entr_wm_AVG_12m'
,'Te_monto_entr_otros_AVG_12m'
,'Te_monto_disp_AVG_12m'
,'Te_n_entr_agf_MAX_12m'
,'Te_n_disp_wm_SUM_12m'
,'Te_n_disp_otros_AVG_12m'
,'Te_monto_disp_MAX_12m'
,'Te_monto_disp_cdb_MAX_12m'
,'ID_AUM_ESTIMADA'
,'ID_EVOL_INVER_TOT_3M_6M'
,'ID_FM_DEPOSITO_EFECTIVO_RENTABILIDAD_360D'
,'ID_FM_COMPETITIVO_RENTABILIDAD_360D'
,'ID_FM_GGD_AHORRO_RENTABILIDAD_360D'
,'ID_FM_COMPETITIVO_RENTABILIDAD_90D'
,'Te_Per_Ind_Mono_Cpr'
,'Te_Per_Cant_Cct'
,'Te_Per_Ind_Cct'
,'Te_Per_Ind_Mono_Tdc'
,'ID_ANT_ULTIMO_FMU'
,'ID_PROM_SALDO_DAP_12M'
,'ID_FM_COMPETITIVO_RENTABILIDAD_30D'
,'ID_MAX_SALDO_FM_12M'
,'Te_dias_desde_ult_resc_rv'
,'Te_dias_desde_primera_resc_rv'
,'Te_dias_desde_ult_inv_rv'
,'Te_dias_desde_primera_inv_rv'
,'Te_dias_desde_ult_inv_fm'
,'Te_dias_desde_primera_inv_fm'
,'Te_dias_desde_ult_resc_fm'
,'Te_dias_desde_primera_resc_fm'
,'Te_dias_desde_ult_resc_dap'
,'Te_dias_desde_primera_resc_dap'
,'Te_dias_desde_ult_inv_dap'
,'Te_dias_desde_primera_inv_dap'
,'Te_dias_desde_ult_inv'
,'Te_dias_desde_primera_inv'
,'Te_dias_desde_primera_resc'
,'Te_dias_desde_ult_resc'
,'ID_ANT_INVERSIONES']

# COMMAND ----------

drop_cols = [col for col in data.columns if col in ["Te_inv", "Te_disp", "Te_periodo_ref", "Te_rut", "Te_periodo_ref_po", "Te_rut_po", "Te_tier_encuesta"]]
categorical_cols = [col for col in data.columns if (any(sub in col for sub in ["Tc_", "Ic_", "TC_"]) and col not in drop_cols+[target_col])]
num_cols_zero = [col for col in data.columns if (any(sub in col for sub in ["Te_", "Td_", "Ie_", "Id_", "ID_", "IE_", "TE_", "TD_", "_Open"]) and col in nulls_cols_zero_strategy)]
num_cols_mean = [col for col in data.columns if (any(sub in col for sub in ["Te_", "Td_", "Ie_", "Id_", "ID_", "IE_", "TE_", "TD_", "_Open"]) and col not in drop_cols+[target_col]+num_cols_zero)]
bool_cols = []

# COMMAND ----------

data_sobrantes = [i for i in data.columns if i not in bool_cols+categorical_cols+num_cols_mean+num_cols_zero+drop_cols]
print("Sobrantes")
print(data_sobrantes)

# COMMAND ----------

# MAGIC %md
# MAGIC ###c. Data Actuales
# MAGIC Ver distribucion y datos de los periodos actuales

# COMMAND ----------

df_prob_actual = spark.sql(f"""
                            SELECT
                                prob.Te_periodo         AS Te_periodo_ref
                                , prob.Te_rut 
                                , prob.Td_prob
                                , prob.Te_exito_10k     AS Te_inv_disp
                            FROM
                                dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROF_PROBA_ACTUALES prob
                            WHERE 
                                prob.Te_periodo >= {test_start}
                                AND prob.Te_periodo <= {test_end}
                            """).toPandas()

# Convertir a numericas
columnas_numericas = df_prob_actual.select_dtypes(include=['int64', 'float64']).columns
for col in columnas_numericas:
    df_prob_actual[col] = df_prob_actual[col].astype(float)

# A arrays para ser usados en el registro
y_test_prob_actual = np.array(df_prob_actual["Td_prob"])
y_test_actual = np.array(df_prob_actual["Te_inv_disp"])

# COMMAND ----------

# MAGIC %md
# MAGIC ##III. Artefactos

# COMMAND ----------

# MAGIC %md
# MAGIC ###a. Lift

# COMMAND ----------

def lift_per_date(df_in, date, column_prob = "Td_prob", n_cuantil = 10, 
                  period_col = "Te_periodo_ref", target_col = "Te_inv_disp"):
    """
    Esta función calcula el lift para una fecha dada en un DataFrame.
    Parameters:
    - df_in: Un DataFrame de pandas.
    - date: Una fecha específica que queremos analizar.
    - column_prob: Columna del DataFrame que contiene probabilidades.

    Return:
    - df_new: DataFrame con el lift calculado por fecha. (ordenado de forma descendente según decil)
    """
    df = df_in[df_in[period_col]==date].copy().reset_index(drop=True)
    df.sort_values(by=[column_prob], inplace = True)
    df['decil']= pd.qcut(df[column_prob].rank(method = 'first'), q = n_cuantil, labels = list(reversed(range(1, n_cuantil + 1))), duplicates='raise')
    df.reset_index(drop=True, inplace = True)
    
    # Agrupa por 'fecha' y 'decil'
    grouped = df.groupby([period_col, 'decil'])

    # Crea el nuevo dataframe
    df_new = pd.DataFrame()
    df_new['Q'] = grouped[target_col].count()#grouped.size() 
    df_new['suma_efectivo'] = grouped[target_col].sum() 
    df_new['tasa'] = df_new['suma_efectivo'] / df_new['Q']
    df_new['promedio_proba'] = grouped[column_prob].mean()

    # Resetea el índice
    df_new = df_new.reset_index()
    tasa_mensual = df_new['suma_efectivo'].sum() / df_new['Q'].sum()
    df_new['uplift'] = df_new['tasa'] / tasa_mensual
    df_new['decil'] = df_new['decil'].astype(int)
    df_new.sort_values('decil', inplace=True)

    # Luego calculamos las sumas acumulativas
    df_new['Q_acumulada'] = df_new['Q'].cumsum()
    df_new['suma_efectivo_acumulada'] = df_new['suma_efectivo'].cumsum()

    # Finalmente, calculamos la nueva columna 'tasa'
    df_new['tasa_acumulada'] = df_new['suma_efectivo_acumulada'] / df_new['Q_acumulada']
    df_new['uplift_acumulada'] = df_new['tasa_acumulada'] / tasa_mensual
    return df_new

# COMMAND ----------

def art_met_lift(df_challenger_in, df_actual_in, acumulado = True, n_cuantil = 10,
                 period_col = "Te_periodo_ref", target_col = 'Te_inv_disp'):
    uplift_str = 'uplift_acumulada' if acumulado else 'uplift'
    plot_uplift_str = 'Curva Lift acumulada' if acumulado else 'Curva Lift'
    
    # actualmente los nombres están pensados para ser Decil y Ventil
    percentil = 'Decil' if n_cuantil == 10 else 'Ventil'

    cuantiles = np.linspace(1,n_cuantil,n_cuantil)
    periodos = np.unique(df_actual_in[period_col])

    uplift_challenger_hist = []
    uplift_actual_hist = []

    for periodo in periodos:
        #obtenemos df uplift-decil por periodo
        df_actual = lift_per_date(df_actual_in, periodo, n_cuantil = n_cuantil)
        df_challenger = lift_per_date(df_challenger_in, periodo, n_cuantil=n_cuantil, 
                                      period_col = "Te_periodo_ref_po")

        #rescatamos cuantiles y uplift
        uplift_challenger = np.array(df_challenger[uplift_str])
        uplift_actual = np.array(df_actual[uplift_str])

        #guardamos promedio y desviación estandar de los uplift por decil
        uplift_challenger_hist.append(uplift_challenger)
        uplift_actual_hist.append(uplift_actual)
        
    #cuantiles
    uplift_challenger_mean = np.mean(uplift_challenger_hist, axis = 0)
    uplift_challenger_std = np.std(uplift_challenger_hist, axis = 0)
    uplift_actual_mean = np.mean(uplift_actual_hist, axis = 0)
    uplift_actual_std = np.std(uplift_actual_hist, axis = 0)

    # Creas la figura
    fig, ax = plt.subplots(figsize=(15,8))

    # Gráficas y ajustes varios
    ax.plot(cuantiles, uplift_actual_mean, '-o', label='Modelo Actual', alpha = 0.3, color = 'gray', linewidth = 3)
    ax.plot(cuantiles, uplift_challenger_mean, '-o', label='Modelo Challenger', alpha = 0.3, color = 'blue', linewidth = 3)
    ax.fill_between(cuantiles, uplift_challenger_mean - uplift_challenger_std, uplift_challenger_mean + uplift_challenger_std, alpha=0.3, color = 'blue', linewidth = 3)
    ax.fill_between(cuantiles, uplift_actual_mean - uplift_actual_std, uplift_actual_mean + uplift_actual_std, alpha=0.3, color = 'gray', linewidth = 3)

    for i, (xi, yi) in enumerate(zip(cuantiles, uplift_challenger_mean)):
        ax.text(xi-0.2, yi+0.15, f'{yi:.2f}', ha='center', va='top', color = 'blue', fontsize = 15)

    for i, (xi, yi) in enumerate(zip(cuantiles, uplift_actual_mean)):
        ax.text(xi+0.2, yi+0.15, f'{yi:.2f}', ha='center', va='top', color = 'gray', fontsize =15)

    ax.set_xlabel(percentil, fontsize = 15)
    ax.set_ylabel('Uplift', fontsize = 15)
    ax.set_title(plot_uplift_str, fontsize = 20)
    ax.legend(['Modelo Actual', 'Modelo Challenger'], fontsize = 15)
    ax.set_xlim([0.5,n_cuantil+0.5])
    #ax.set_ylim(0, 2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis = 'both', labelsize = 15)

    return fig, cuantiles, uplift_challenger_mean, uplift_challenger_std, uplift_actual_mean, uplift_actual_std

# COMMAND ----------

# MAGIC %md
# MAGIC ###b. Curva de Calibracion

# COMMAND ----------

def art_calibration_curve_custom(y_true_exp, y_true_actual, y_test_proba, y_test_actual, bins = 10):
    y_true_exp = y_true_exp.astype(float)
    y_true_actual = y_true_actual.astype(float)
    y_test_proba = y_test_proba.astype(float)
    y_test_actual = y_test_actual.astype(float)
    
    prob_true, prob_pred = calibration_curve(y_true_exp, y_test_proba, n_bins=bins ,strategy = 'quantile')
    prob_true_actual, prob_pred_actual = calibration_curve(y_true_actual, y_test_actual, n_bins=bins ,strategy = 'quantile')

    fig, ax = plt.subplots (figsize = (15, 8))

    ax.plot([0, np.max(prob_true)],[0, np.max(prob_true)],'--',color='red', alpha = 0.5, linewidth = 3)
    ax.plot(prob_true_actual,prob_pred_actual, 'o-', color = 'gray', alpha = 0.75, linewidth = 3)
    ax.plot(prob_true,prob_pred, 'o-', color = 'blue', alpha = 0.75, linewidth = 3)

    ax.legend(['Calibración Perfecta', 'Calibración Actual', 'Calibración Challenger'], fontsize = 15)
    ax.set_ylabel('Fracción de positivos', fontsize = 15)
    ax.set_xlabel('Probabilidad Promedio', fontsize = 15)
    ax.set_title('Curvas de calibración', fontsize = 20)

    # Ocultas los bordes superior y derecho
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Configuras las marcas de los ejes
    ax.tick_params(axis='both', labelsize=15)

    return fig

# COMMAND ----------

# MAGIC %md
# MAGIC ###c. ROC-AUC

# COMMAND ----------

def art_roc_curve(y_test_exp, y_test_prob_exp, y_test_actual, y_test_prob_actual):
    """
    Grafico de Curva ROC-AUC
    """
    fpr_exp, tpr_exp, thresholds_exp = metrics.roc_curve(y_test_exp, y_test_prob_exp)
    fpr_act, tpr_act, thresholds_act = metrics.roc_curve(y_test_actual, y_test_prob_actual)

    # Creas la figura y el gráfico
    fig, ax = plt.subplots(figsize=(15,8))
    ax.plot(fpr_exp, tpr_exp, 'o-', color = 'blue', alpha = 0.75, linewidth = 3)
    ax.plot(fpr_act,tpr_act, 'o-', color = 'gray', alpha = 0.75, linewidth = 3)
    ax.legend(['Modelo Challenger', 'Modelo Actual'], fontsize = 15)

    ax.set_xlabel('False Positive Rate', fontsize = 15)
    ax.set_ylabel('True Positive Rate', fontsize = 15)
    ax.set_title('ROC Curve', fontsize = 20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', labelsize=15)
    return fig

# COMMAND ----------

# MAGIC %md
# MAGIC ###d. Precision Recall

# COMMAND ----------

def art_precision_recall_curve(y_test_exp, y_test_prob_exp, y_test_actual, y_test_prob_actual):
    """
    Grafico de Curva Precision-Recall
    """
    precision_exp, recall_exp, thresholds_exp = metrics.precision_recall_curve(y_test_exp, y_test_prob_exp)
    precision_act, recall_act, thresholds_act = metrics.precision_recall_curve(y_test_actual, y_test_prob_actual)

    # Creas la figura y el gráfico
    fig, ax = plt.subplots(figsize=(15,8))
    ax.plot(recall_exp, precision_exp, linewidth=3)
    ax.plot(recall_act, precision_act, linewidth=3)
    ax.legend(['Modelo Challenger', 'Modelo Actual'], fontsize = 15)
    
    ax.set_xlabel('Recall', fontsize = 15)
    ax.set_ylabel('Precision', fontsize = 15)
    ax.set_title('Precision-Recall Curve', fontsize = 20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', labelsize=15)
    return fig

# COMMAND ----------

# MAGIC %md
# MAGIC ###e. Feature Importance

# COMMAND ----------

def art_param_classifier_importance(best_model, X_train, num_features=20):
    """
    Feature importance de los modelos
    """

    # Importancia de features
    classifiers =  best_model.base_estimator.named_steps['classifier']
    sorted_idx = np.argsort(classifiers.feature_importances_)[-num_features:]
    
    # Creación del diccionario de importancia de características {nombre: importancia}
    feature_importances = {X_train.columns[i]: classifiers.feature_importances_[i] for i in sorted_idx[::-1]}
    feature_importances_df = pd.DataFrame(list(feature_importances.items()), columns=['Feature', 'Importance'])

    # Creas la figura y el gráfico
    fig, ax = plt.subplots(figsize=(15,8))
    ax.barh(X_train.columns[sorted_idx], classifiers.feature_importances_[sorted_idx])

    # Configuras las etiquetas y el título
    ax.set_xlabel("Feature Importance", fontsize = 15)
    ax.set_title('Classifier Feature Importance', fontsize = 20)
    
    # Ocultas los bordes superior y derecho
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Configuras las marcas de los ejes
    ax.tick_params(axis='both', labelsize=15)
    
    columns_by_importance = np.array(X_train.columns)[sorted_idx][::-1][0:10]
    
    return fig, feature_importances_df, columns_by_importance

# COMMAND ----------

# MAGIC %md
# MAGIC ###f. Histograma de probabilidades

# COMMAND ----------

def art_param_prob_histogram(y_test_challenger, y_test_actual):
    """
    Figura del histograma de probabilidades de los nuevos versus los antiguos
    """
    fig, ax = plt.subplots(figsize=(15,8))
    mu_prob = np.mean(y_test_challenger)
    sigma_prob = np.std(y_test_challenger)
    median_prob = np.median(y_test_challenger)

    mu_actual = np.mean(y_test_actual)
    sigma_actual = np.std(y_test_actual)
    median_actual = np.median(y_test_actual)
    
    # histograma de los datos
    ax.hist(y_test_challenger, bins=100, density=True, alpha=0.6, color='g')
    ax.set_title('Histograma de probabilidades', fontsize=20)
    ax.hist(y_test_actual, bins=100, density=True, alpha=0.6, color='gray')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(['Modelo Challenger', 'Modelo Actual'],fontsize = 15)
    ax.tick_params (axis = 'both', labelsize = 15)
    return fig, mu_prob, sigma_prob, median_prob, mu_actual, sigma_actual, median_actual

# COMMAND ----------

# MAGIC %md
# MAGIC ## III. Pre-processing

# COMMAND ----------

# MAGIC %md
# MAGIC ### a. Boolean columns
# MAGIC For each column, impute missing values and then convert into ones and zeros.

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import OneHotEncoder as SklearnOneHotEncoder

bool_imputers = []

bool_pipeline = Pipeline(steps=[
    ("cast_type", FunctionTransformer(lambda df: df.astype(object))),
    ("imputers", ColumnTransformer(bool_imputers, remainder="passthrough")),
    ("onehot", SklearnOneHotEncoder(handle_unknown="ignore", drop="first")),
])

bool_transformers = [("boolean", bool_pipeline, bool_cols)]

# COMMAND ----------

# MAGIC %md
# MAGIC ###b. Numerical columns
# MAGIC
# MAGIC Missing values for numerical columns are imputed with **mean** by default.

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

num_imputers_mean = []
num_imputers_zero = []
num_imputers_mean.append(("impute_mean", SimpleImputer(), num_cols_mean))
num_imputers_zero.append(("impute_zero", SimpleImputer(strategy='constant', fill_value=0), num_cols_zero)) 

numerical_pipeline_mean = Pipeline(steps=[
    ("converter", FunctionTransformer(lambda df: df.apply(pd.to_numeric, errors='coerce'))),
    ("imputers", ColumnTransformer(num_imputers_mean)),
    ("standardizer", StandardScaler()),
])

numerical_pipeline_zero = Pipeline(steps=[
    ("converter", FunctionTransformer(lambda df: df.apply(pd.to_numeric, errors='coerce'))),
    ("imputers", ColumnTransformer(num_imputers_zero)),
    ("standardizer", StandardScaler()),
])

numerical_transformers = [("numerical_mean", numerical_pipeline_mean, num_cols_mean),
                          ("numerical_zero", numerical_pipeline_zero, num_cols_zero)]


# COMMAND ----------

# MAGIC %md
# MAGIC ### c. Categorical columns
# MAGIC **Low-cardinality categoricals**<br>
# MAGIC Convert each low-cardinality categorical column into multiple binary columns through one-hot encoding.
# MAGIC For each input categorical column (string or numeric), the number of output columns is equal to the number of unique values in the input column.

# COMMAND ----------

from databricks.automl_runtime.sklearn import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

one_hot_pipeline = Pipeline(steps=[
    ("one_hot_encoder", OneHotEncoder(handle_unknown="indicator")),
])

categorical_one_hot_transformers = [("onehot", one_hot_pipeline, categorical_cols)]

# COMMAND ----------

# MAGIC %md
# MAGIC ###d. Composition

# COMMAND ----------

from sklearn.compose import ColumnTransformer

#transformers = bool_transformers + numerical_transformers + categorical_one_hot_transformers
transformers = bool_transformers + numerical_transformers
preprocessor = ColumnTransformer(transformers, remainder="passthrough", sparse_threshold=1)

# COMMAND ----------

# MAGIC %md
# MAGIC ## III. Train - Validation - Test Split
# MAGIC Datos se dividen en tres sets, usando la siguiente logica:
# MAGIC 1. Train: periodos entre **train_start** y **train_end**
# MAGIC 2. Validation: periodos entre **train_end** (sin considerarlo) y **validation_end**
# MAGIC 3. Test: periodos entre **test_start** y **test_end**

# COMMAND ----------

# Train-Split es por la columna de fecha-periodo
split_train_df = data.loc[data[period_col] <= train_end]
split_val_df = data.loc[  (data[period_col] > train_end)
                        & (data[period_col] <= validation_end)
                        ]
split_test_df = data.loc[data[period_col] > validation_end]

# Separate target column from features and an create datasets acording to parameters
X_train = split_train_df[num_cols_zero+num_cols_mean+bool_cols]
y_train = split_train_df[target_col]

X_val = split_val_df[num_cols_zero+num_cols_mean+bool_cols]
y_val = split_val_df[target_col]

X_test = split_test_df[num_cols_zero+num_cols_mean+bool_cols]
y_test = split_test_df[target_col]

del data
del split_train_df
del split_val_df

# COMMAND ----------

# MAGIC %md
# MAGIC ## IV. Modeling Classification
# MAGIC Guardamos el nombre del modelo

# COMMAND ----------

nom_modelo = type(classifier).__name__

# COMMAND ----------

# MAGIC %md
# MAGIC ###a. Pipeline

# COMMAND ----------

# Instancaindo mis componentes
pipe_model = Pipeline([("preprocessor", preprocessor),
                       ("classifier", classifier)])

# Definiendo el espacio para buscar los hiperparametros
params = {  
          'classifier__learning_rate': [0.01, 0.05, 0.1],
          'classifier__n_estimators':[100, 150],
          'classifier__max_depth': [3, 5],
        #  'classifier__subsample': [0.75, 1.0],
        #    'classifier__colsample_bytree': [0.75, 1.0],
            'classifier__scale_pos_weight': [1], #proportion_0s/proportion_1s
            } 

# Definiendo las etapas a realizar
grid_search = GridSearchCV(pipe_model,
                           params,
                           cv = 2,
                           scoring = ['f1','roc_auc'],
                           refit = 'roc_auc',
                           verbose = 3)


# COMMAND ----------

# MAGIC %md
# MAGIC ###b. Model Registry

# COMMAND ----------

with mlflow.start_run(run_name = name_run) as _D:
    
    #Se entrena modelo
    grid_search.fit(X_train, y_train)
    grid_search_params = grid_search.best_params_

    #Se determina mejor modelo
    best_model = grid_search.best_estimator_

    # Validacion
    val_classifier = CalibratedClassifierCV(best_model, cv="prefit")
    val_classifier.fit(X_val, y_val)
    
    # Registro de modelo (es importante seguir este orden)
    mlflow.sklearn.log_model(val_classifier, artifact_path = name_run)

    # Obtención de prob y proba del conjunto de test
    y_train_prob = val_classifier.predict_proba(X_train)[: ,1]
    y_val_prob = val_classifier.predict_proba(X_val)[: ,1]
    y_test_prob = val_classifier.predict_proba(X_test)[: ,1]
    df_prob_exp = pd.concat([split_test_df[["Te_periodo_ref_po", "Te_rut_po"]].reset_index(drop=True), 
                             y_test.reset_index(drop=True), 
                             pd.DataFrame(y_test_prob, columns=["Td_prob"]).reset_index(drop=True)
                             ], axis=1)
    y_test =  np.array(y_test)

    ## Calculo de Brier Score Loss
    bs_proba = brier_score_loss(y_test, y_test_prob, pos_label=2)

    # ============================================
    # Metricas
    # ============================================
    mlflow.log_metric("train_aucroc", metrics.roc_auc_score(y_train, y_train_prob))
    mlflow.log_metric("train_aucpr", metrics.average_precision_score(y_train, y_train_prob))
    mlflow.log_metric("val_aucroc", metrics.roc_auc_score(y_val, y_val_prob))
    mlflow.log_metric("val_aucpr", metrics.average_precision_score(y_val, y_val_prob))
    mlflow.log_metric("test_aucroc", metrics.roc_auc_score(y_test, y_test_prob))
    mlflow.log_metric("test_aucpr", metrics.average_precision_score(y_test, y_test_prob))
    mlflow.log_metric("brier_score", bs_proba)

    # ============================================
    # Parametros
    # ============================================
    mlflow.log_param('periodo_inicio_train', train_start)
    mlflow.log_param('periodo_fin_train', train_end)
    mlflow.log_param('periodo_inicio_test', test_start)
    mlflow.log_param('periodo_fin_test', test_end)
    mlflow.log_param('seed', seed_value)
    mlflow.log_param('Tabla', data_table)
    mlflow.log_param('Target', target_col)
    mlflow.log_param('Modelo', nom_modelo)

    # ============================================
    # ARTEFACTOS
    # ============================================

    fig_importance, feature_importances_df, column_importance = art_param_classifier_importance(val_classifier, X_train)
    feature_importances_df.to_csv('Feature_Importance.csv', index=False)

    fig_roc = art_roc_curve(y_test, y_test_prob, y_test_actual, y_test_prob_actual)
    fig_pr = art_precision_recall_curve(y_test, y_test_prob, y_test_actual, y_test_prob_actual)
    fig_histograma, mu_proba, sigma_proba, median_proba, mu_proba_old, sigma_proba_old, median_proba_old = art_param_prob_histogram(y_test_prob, y_test_prob_actual)
    fig_calibration = art_calibration_curve_custom(y_test, y_test_actual, y_test_prob, y_test_prob_actual, bins=20)

    ## Lift Deciles
    fig_lift10, cuantiles10, uplift_mean10, uplift_std10, _, _ = art_met_lift(df_prob_exp,
                                                                              df_prob_actual,
                                                                              acumulado=False, 
                                                                              n_cuantil = 10)
    fig_lift10_acum, cuantiles10_acum, uplift_mean10_acum, uplift_std10_acum, _, _ = art_met_lift(df_prob_exp,
                                                                                                  df_prob_actual, acumulado=True, n_cuantil = 10)

    mlflow.log_param('median_proba', median_proba)
    mlflow.log_param('average_proba', mu_proba)
    mlflow.log_param('sigma_proba', sigma_proba)

    mlflow.log_param('median_proba_old', median_proba_old)
    mlflow.log_param('average_proba_old', mu_proba_old)
    mlflow.log_param('sigma_proba_old', sigma_proba_old)

    # # Feature importance
    mlflow.log_param('Column_Importance_1', column_importance[0])
    mlflow.log_param('Column_Importance_2', column_importance[1])
    mlflow.log_param('Column_Importance_3', column_importance[2])
    mlflow.log_param('Column_Importance_4', column_importance[3])
    mlflow.log_param('Column_Importance_5', column_importance[4])

    # # Figuras
    mlflow.log_figure(fig_importance, 'data/Feature_Importance.png')
    mlflow.log_figure(fig_histograma, 'data/Histograma_Proba.png')
    mlflow.log_figure(fig_roc, 'data/Curva_ROC.png')
    mlflow.log_figure(fig_pr, 'data/Curva_PR.png')
    mlflow.log_figure(fig_calibration, 'data/Calibration_Curve.png')


    # Segmentos, en caso que existan en el dataset
    if 'Tc_nuevo_segmento' in X_test.columns:
        df_test = X_test.copy()
        df_test['y_true'] = y_test
        df_test['y_prob'] = y_test_prob

        # Calcular métricas por segmento
        for segment in df_test['Tc_nuevo_segmento'].unique():
            df_segment = df_test[df_test['Tc_nuevo_segmento'] == segment]
            y_true_segment = df_segment['y_true']
            y_prob_segment = df_segment['y_prob']

            if len(y_true_segment) > 0 and len(y_prob_segment) > 0:
                segment_aucroc = metrics.roc_auc_score(y_true_segment, y_prob_segment)
                segment_aucpr = metrics.average_precision_score(y_true_segment, y_prob_segment)
                mlflow.log_metric(f"{segment}_aucroc", segment_aucroc)
                mlflow.log_metric(f"{segment}_aucpr", segment_aucpr)
                
            else:
                pass
    else:
        pass
