# Databricks notebook source
# MAGIC %md
# MAGIC - Ojo con imputar NA, hay dos tipos: tipo aleatorio y otro deterministico
# MAGIC - SUC: ejecutivos de providencia que fuerza a no llenar, versus NA aleatorios, hallar estrategias de imputacion
# MAGIC - Revisar NA y fijar estrateigas de imputacion por variable... reflexion 1-1
# MAGIC
# MAGIC Data profiling -> modelo rapido -> filtro por correlacion -> sobre las ultimas logica de NA <br>
# MAGIC **si vamos a imputar debemos tener logica de imputar**

# COMMAND ----------

# MAGIC %md
# MAGIC # LightGBM Classifier training
# MAGIC - This is an auto-generated notebook.
# MAGIC - To reproduce these results, attach this notebook to a cluster with runtime version **13.3.x-cpu-ml-scala2.12**, and rerun it.
# MAGIC - Compare trials in the [MLflow experiment](#mlflow/experiments/2815528559900208).
# MAGIC - Clone this notebook into your project folder by selecting **File > Clone** in the notebook toolbar.
# MAGIC - By Capacitación

# COMMAND ----------

# MAGIC %md
# MAGIC ##I. Importe Librerias

# COMMAND ----------

import numpy as np
import pandas as pd
import mlflow
import matplotlib.pylab as plt
from sklearn import metrics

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
import datetime
import databricks.automl_runtime

# COMMAND ----------

# MAGIC %md
# MAGIC ##II. Parametros

# COMMAND ----------

# Periodos que entran
train_start = int(dbutils.widgets.get("train_start"))
train_end = int(dbutils.widgets.get("train_end"))
validation_end = int(dbutils.widgets.get("validation_end"))
test_end = int(dbutils.widgets.get("test_end"))

target_col = dbutils.widgets.get("target_col")
data_table = dbutils.widgets.get("data_table")
proportion_1s = 0.1
seed_value = 42
fecha_actual = datetime.datetime.now()
fecha = fecha_actual.strftime("%Y-%m-%d")  
name_run = fecha+"__"+data_table+"__"+target_col
classifier = XGBClassifier()

# COMMAND ----------

# MAGIC %md
# MAGIC ###a. Columnas

# COMMAND ----------

categorical_cols = [col for col in data.columns if 'Tc_' in col or 'Ic_' in col]
num_cols = [col for col in column_names if 'Tc_' in col or 'Ic_' in col]

# COMMAND ----------

num_cols = ["ANT_AUTO_NEW", "AVG_MTO_12M_SAUTO", "AVG_MTO_3M", "AVG_MTO_3M_6M", "AVG_MTO_3M_6M_OTRO", "AVG_MTO_3M_6M_PRT", "AVG_MTO_3M_ESC", "AVG_MTO_3M_MOTORA", "AVG_MTO_3M_OPT", "AVG_MTO_3M_OTRO", "AVG_MTO_3M_SDAD", "AVG_MTO_3M_SGO", "AVG_MTO_PAGOS_PAT_1M", "AVG_MTO_PAGOS_PAT_3M_6M", "AVG_MTO_PAGOS_PAT_6M", "AVG_MTO_PAGO_PEL_1M", "AVG_MTO_PAGO_PGD_6M", "AVG_PAGO_CON_1M", "AVG_PAGO_CON_6M", "AVG_PAGO_CRE_1M", "AVG_PAGO_CRE_3M_6M", "AVG_PAGO_HIP_6M", "AVG_PAGO_SER_PRINC_6M", "AVG_SALDO_CCT_3M", "AVG_SALDO_CCT_3M_6M", "AVG_SALDO_CCT_6M", "AVG_SALDO_LC_1M", "AVG_SALDO_LC_6M", "AVG_SALDO_LEM_6M", "AVG_SALDO_NAC_1M", "AVG_SALDO_NAC_3M", "AVG_SALDO_REVOLVING_1M", "AVG_SALDO_REVOLVING_6M", "AVG_SAL_CRE_1M", "AVG_SAL_CRE_3M", "AVG_SAL_CRE_CON_1M", "AVG_SAL_CRE_HIP_1M", "Cupo_LC_SISTEMA", "DeuLC_vs_cupo_6M", "DeuTC_vs_cupo_6M", "EVOL_MTO_ABONO_CCT_6M_12M", "EVOL_MTO_ABONO_REM_CCT_3M_6M", "EVOL_MTO_ABONO_REM_CCT_6M_12M", "EVOL_MTO_CARGO_CCT_3M_6M", "EVOL_MTO_CARGO_CCT_6M_12M", "EVOL_MTO_COMPRAS_3M_6M", "EVOL_MTO_COMPRAS_6M_12M", "EVOL_MTO_TAR_3M_6M_MOTORA", "EVOL_MTO_TAR_3M_6M_SAUTO", "EVOL_MTO_TAR_3M_6M_SDAD", "EVOL_NUM_ABONO_CCT_3M_6M", "EVOL_NUM_ABONO_CCT_6M_12M", "EVOL_NUM_AVANCES_6M_12M", "EVOL_NUM_CARGO_CCT_3M_6M", "EVOL_NUM_COMPRAS_3M_6M", "EVOL_NUM_INT_6M_12M", "EVOL_NUM_INT_EJE_3M_6M", "EVOL_NUM_INT_EJE_6M_12M", "EVOL_NUM_INT_WEB_6M_12M", "EVOL_PAGO_PEL_3M_6M", "EVOL_PAGO_PGD_3M_6M", "EVOL_SALDO_LC_3M_6M", "EVOL_SALDO_LC_6M_12M", "EVOL_SALDO_LEM_3M_6M", "EVOL_SAL_CRE_3M_6M", "EVOL_SAL_CRE_6M_12M", "EVOL_SAL_CRE_CON_3M_6M", "EVOL_SAL_CRE_CON_6M_12M", "EVOL_SAL_CRE_HIP_3M_6M", "EVOL_SAL_CRE_HIP_6M_12M", "EVOL_SOW_con_6M_12M", "EVOL_cup_lin_fuera_sbif_6M_12M", "EVOL_cupo_disp_sbif_3M_6M", "EVOL_cupo_nac_tc_6M_12M", "EVOL_deu_con_fuera_sbif_6M_12M", "EVOL_deu_hip_fuera_sbif_6M_12M", "EVOL_deuda_con_sbif_3M_6M", "EVOL_deuda_con_sbif_6M_12M", "EVOL_deuda_hip_sbif_3M_6M", "EVOL_deuda_hip_sbif_6M_12M", "EVOL_inver_tot_3M_6M", "EVOL_num_acreed_sbif_3M_6M", "FACT_TC_AVG_1M", "FACT_TC_CUO_AVG_6M", "FACT_TC_CUO_AVG_6M_12M", "FACT_TC_DEU_NAC_AVG_1M", "FACT_TC_MAX_12M", "FACT_TC_PAGO_AVG_1M", "FACT_TC_PAGO_AVG_6M", "FACT_TC_REV_AVG_1M", "FACT_TC_REV_AVG_6M", "IND_GASTA_MOTORA_12M", "MAX_ABONO_CCT_1M", "MAX_ABONO_CCT_3M", "MAX_CARGO_CCT_1M", "MAX_CARGO_CCT_3M", "MAX_DIAS_TC_BLOQUEADA", "MAX_MTO_ABONO_REM_CCT_1M", "MAX_MTO_ABONO_REM_CCT_3M", "MAX_MTO_PAGOS_PAT_12M", "MAX_MTO_PAGO_CTAS_12M", "MAX_MTO_PAGO_PGD_12M", "MAX_NUM_CARGO_CCT_1M", "MAX_SALDO_CCT_1M", "MAX_SALDO_CCT_3M", "MAX_SALDO_CUOTAS_12M", "MAX_SALDO_CUOTAS_1M", "MAX_SALDO_INT_12M", "MAX_SALDO_INT_1M", "MAX_SALDO_LC_12M", "MAX_SALDO_LC_1M", "MAX_SALDO_LC_6M", "MAX_SALDO_LEM_12M", "MAX_SALDO_LEM_1M", "MAX_SALDO_LEM_6M", "MAX_SALDO_NAC_1M", "MAX_SALDO_REVOLVING_12M", "MAX_SALDO_REVOLVING_1M", "MAX_SAL_CRE_12M", "MAX_SAL_CRE_CON_12M", "MTO_AVG_ABONO_CCT_3M", "MTO_AVG_ABONO_CCT_6M", "MTO_AVG_ABONO_INV_CCT_3M", "MTO_AVG_ABONO_INV_CCT_6M", "MTO_AVG_ABONO_REM_CCT_1M", "MTO_AVG_ABONO_REM_CCT_6M", "MTO_AVG_CARGO_CCT_1M", "MTO_AVG_CARGO_CCT_3M", "MTO_AVG_CARGO_CCT_6M", "MTO_AVG_COMPRAS_NAC_1M", "MTO_AVG_COMPRAS_NAC_3M", "MTO_AVG_COMPRAS_NAC_6M", "MTO_MAX_COMPRAS_NAC_3M", "MTO_TRANSF_6M", "MTO_TRANSF_A_BCI_6M", "MTO_TRANSF_SI_MISMO_6M", "NRO_AUTOS_NEW", "NUM_AVG_ABONO_CCT_1M", "NUM_AVG_ABONO_CCT_3M", "NUM_AVG_ABONO_CCT_6M", "NUM_AVG_AVANCES_6M", "NUM_AVG_CARGO_CCT_3M", "NUM_AVG_CARGO_CCT_6M_12M", "NUM_AVG_CARGO_CCT_TC_3M", "NUM_AVG_COMPRAS_NAC_6M", "NUM_INT_EJE_6M", "NUM_INT_WEB_1M", "NUM_INT_WEB_6M", "NUM_MAX_COMPRAS_NAC_12M", "NUM_MAX_COMPRAS_NAC_3M", "NUM_MAX_COMPRAS_NAC_6M", "RATIO_FACT_TC_AVG_1M_6M", "RATIO_MAX_SALDO_NAC_1M_6M", "RATIO_MTO_ABONO_CCT_1M_6M", "RATIO_MTO_COMPRAS_1M_6M", "RATIO_MTO_PAGOS_PAT_1M_6M", "RATIO_NUM_CARGO_CCT_1M_6M", "RATIO_NUM_INT_EJE_1M_6M", "RATIO_NUM_INT_WEB_1M_6M", "RATIO_PAGO_CTAS_1M_6M", "RATIO_PAGO_FACT_TC_1M", "RATIO_PAGO_FACT_TC_6M", "RATIO_PAGO_PEL_1M_6M", "RATIO_PAGO_PGD_1M_6M", "RATIO_PAGO_SER_PRINC_1M_6M", "RATIO_SAL_CRE_1M_6M", "RATIO_cupo_disp_sbif_1M_6M", "RATIO_deuda_con_sbif_1M_6M", "RATIO_deuda_hip_sbif_1M_6M", "RATIO_inver_tot_1M_6M", "ant_primer_cons", "ant_primer_fmu", "ant_primer_hip", "ant_primer_seg", "ant_primera_cct", "ant_primera_cpr", "ant_primera_lc", "ant_primera_tc", "ant_ultima_cct", "ant_ultima_cpr", "ant_ultima_tc", "ant_ultimo_cons", "ant_ultimo_fmu", "ant_ultimo_hip", "ant_ultimo_seg", "antiguedad_global", "capital_total_dap", "cargoCCT_sbif_vs_renta", "conscupo_sbif_vs_renta", "cupo_sbif_vs_renta", "cupolc_vs_renta", "cupotc_vs_renta", "deuda_con_sbif_vs_renta", "deuda_hip_sbif_vs_renta", "dias_aper_ult_reclamo", "dias_resolucion_ult_reclamo", "dias_ult_cierre_reclamo", "dif_minmax_conscupo_sbif", "din_cons_ComPAC", "din_fuera_Transf", "din_fuera_suc", "din_fuera_tdtc", "din_fuga_Transf", "edad", "ind_aum_cupo_fuera", "ind_cct", "ind_com", "ind_cpr", "ind_dap", "ind_fmu", "ind_hip", "ind_lem", "ind_seg", "ind_seg_cesantia", "ind_tc", "linDispBCI", "max_12m_cupo_disp_sbif", "max_12m_cupo_nac_lc", "max_12m_cupo_nac_lem", "max_12m_cupo_nac_tc", "max_12m_deu_com_bci_sbif", "max_12m_deuda_hip_sbif", "max_12m_deuda_mcv_sbif", "max_12m_disp_ldc_bci", "max_12m_inver_tot", "max_12m_marg_con_bci", "max_12m_marg_glob_bci", "max_12m_marg_ldc_bci", "max_12m_marg_tdc_bci", "max_monto_cons", "max_tasa_interes_cons", "med3m_cupo_disp_sbif", "med3m_cupo_nac_lc", "med3m_cupo_nac_lem", "med3m_cupo_nac_tc", "med3m_deuda_con_sbif", "med3m_deuda_hip_sbif", "med3m_num_acreed_sbif", "med3mant_cupo_nac_lc", "med6M_ENDEUD_SBIF", "med6m_SOW_hip", "med6m_conscupo_sbif", "med6m_cup_lin_fuera_sbif", "med6m_cupo_disp_sbif", "med6m_cupo_nac_lc", "med6m_cupo_nac_lem", "med6m_cupo_nac_tc", "med6m_deu_con_fuera_sbif", "med6m_deuda_con_sbif", "med6m_deuda_hip_sbif", "med6mant_cupo_nac_lc", "num_Compras_rubroauto", "num_pat_seg", "num_prod_dist", "num_prod_tot", "prima_total_seg", "proximo_vencimiento_cons", "proximo_vencimiento_dapF", "proximo_vencimiento_seg", "proximo_vencimiento_segauto", "recencia_cierre_com", "recencia_cierre_cons", "recencia_cierre_cpr", "recencia_cierre_hip", "recencia_cierre_lc", "recencia_cierre_seg", "recencia_cierre_tc", "renta", "ult_DeuTC_vs_cupo", "ult_ENDEUD_SBIF", "ult_SOW_con", "ult_SOW_hip", "ult_cup_lin_fuera_sbif", "ult_cupo_disp_sbif", "ult_cupo_nac_lc", "ult_cupo_nac_tc", "ult_deu_con_fuera_sbif", "ult_deu_hip_fuera_sbif", "ult_deuda_con_sbif", "ult_deuda_hip_sbif", "ult_deuda_mcv_sbif", "ult_deuda_mor_sbif", "ult_inver_tot", "ult_marg_con_bci", "ult_num_acreed_sbif", "ult_sald_mes_previo", "ultimo_vencimiento_dapF"]

# COMMAND ----------

bool_cols = ["ind_aum_cupo_fuera", "IND_GASTA_MOTORA_12M"]

# COMMAND ----------

# Juego con columnas de datos
drop_cols = ["Te_inv", "Te_disp", "Te_periodo_ref", "Te_rut", "rut", "party_id", "fecha_ref"] + ["Ic_genero","Ic_estado_civil","Ic_nivel_edu","Ic_per_prof","Ic_comuna","Ic_ciudad","Te_n_fam","Te_n_emp"]
target_col = "Te_inv_disp"

# COMMAND ----------

# MAGIC %md
# MAGIC ###b. Data

# COMMAND ----------

# Datos para particionar
data = spark.sql( f"""
                    SELECT 
                        * 
                    FROM 
                        {data_table}
                    WHERE 
                        fecha_ref >= {train_start}
                        and fecha_ref <= {test_end}
                """).toPandas()

# COMMAND ----------

cat_faltantes = [i for i in categorical_cols if i not in data.columns]
num_faltantes = [i for i in num_cols if i not in data.columns]
bool_faltantes = [i for i in bool_cols if i not in data.columns]
data_sobrantes = [i for i in data.columns if i not in bool_cols+categorical_cols+num_cols+drop_cols]

print("Categoricas Faltantes")
print(cat_faltantes)
print("Numericas Faltantes")
print(num_faltantes)
print("Categoricas")
print(bool_faltantes)
print("Sobrantes")
print(data_sobrantes)

# COMMAND ----------

# MAGIC %md
# MAGIC ##III. Artefactos

# COMMAND ----------

def art_roc_curve(y_test, y_test_prob):
    """
    Grafico de Curva ROC-AUC
    """
    fpr, tpr, thresholds = metrics.roc_curve(y_test, y_test_prob)

    # Creas la figura y el gráfico
    fig, ax = plt.subplots(figsize=(15,8))
    ax.plot(fpr, tpr, linewidth=3)
    ax.set_xlabel('False Positive Rate', fontsize = 15)
    ax.set_ylabel('True Positive Rate', fontsize = 15)
    ax.set_title('ROC Curve', fontsize = 20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', labelsize=15)
    return fig

def art_precision_recall_curve(y_test, y_test_prob):
    """
    Grafico de Curva Precision-Recall
    """
    precision, recall, thresholds = metrics.precision_recall_curve(y_test, y_test_prob)

    # Creas la figura y el gráfico
    fig, ax = plt.subplots(figsize=(15,8))
    ax.plot(recall, precision, linewidth=3)
    ax.set_xlabel('Recall', fontsize = 15)
    ax.set_ylabel('Precision', fontsize = 15)
    ax.set_title('Precision-Recall Curve', fontsize = 20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', labelsize=15)
    return fig

def art_param_lgbm_importance(best_model):
    """
    Feature importance de los modelos
    """

    # Importancia de features
    classifiers =  best_model.base_estimator.named_steps['classifier']
    preprocessor = best_model.base_estimator.named_steps['preprocessor']
    preprocessor_name = preprocessor.get_feature_names_out()
    sorted_idx = np.argsort(classifiers.feature_importances_)

    # Creación del diccionario de importancia de características {nombre: importancia}
    feature_importances = {preproccesor_name[i]: classifiers.feature_importances_[i] for i in sorted_idx[::-1]}
    feature_importances_df = pd.DataFrame(list(feature_importances.items()), columns=['Feature', 'Importance'])

    # Creas la figura y el gráfico
    fig, ax = plt.subplots(figsize=(15,8))
    ax.barh(preproccesor_name[sorted_idx], classifiers.feature_importances_[sorted_idx])
    ax.set_xlabel("Feature Importance", fontsize = 15)
    ax.set_title('Classifier Feature Importance', fontsize = 20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', labelsize=15)    
    columns_by_importance = np.array(preproccesor_name)[sorted_idx][::-1][0:10]
    return fig, feature_importances_df, columns_by_importance

def art_param_prob_histogram(y_test_challenger):
    """
    Figura del histograma de probabilidades de los nuevos
    """
    fig, ax = plt.subplots(figsize=(15,8))
    mu_prob = np.mean(y_test_challenger)
    sigma_prob = np.std(y_test_challenger)
    median_prob = np.median(y_test_challenger)
    
    # histograma de los datos
    ax.hist(y_test_challenger, bins=100, density=True, alpha=0.6, color='g')
    ax.set_title('Histograma de probabilidades', fontsize=20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(['Modelo Challenger'],fontsize = 15)
    ax.tick_params (axis = 'both', labelsize = 15)
    return fig, mu_prob, sigma_prob, median_prob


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

num_imputers = []
num_imputers.append(("impute_mean", SimpleImputer(), num_cols)) # ojo con el promedio

numerical_pipeline = Pipeline(steps=[
    ("converter", FunctionTransformer(lambda df: df.apply(pd.to_numeric, errors='coerce'))),
    ("imputers", ColumnTransformer(num_imputers)),
    ("standardizer", StandardScaler()),
])

numerical_transformers = [("numerical", numerical_pipeline, num_cols)]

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

from sklearn.compose import ColumnTransformer

transformers = bool_transformers + numerical_transformers + categorical_one_hot_transformers
preprocessor = ColumnTransformer(transformers, remainder="passthrough", sparse_threshold=1)

# COMMAND ----------

# MAGIC %md
# MAGIC ## III. Train - Validation - Test Split
# MAGIC The input data is split by **fecha_ref** into 3 sets:
# MAGIC - Train
# MAGIC - Validation
# MAGIC - Test

# COMMAND ----------

# Train-Split es por la columna de fecha-periodo
split_train_df = data.loc[data["fecha_ref"] <= train_end]
split_val_df = data.loc[  (data["fecha_ref"] > train_end)
                        & (data["fecha_ref"] <= validation_end)
                        ]
split_test_df = data.loc[data["fecha_ref"] > validation_end]

# Separate target column from features and an create datasets acording to parameters
X_train = split_train_df.drop([target_col]+drop_cols, axis=1)
y_train = split_train_df[target_col]

X_val = split_val_df.drop([target_col]+drop_cols, axis=1)
y_val = split_val_df[target_col]

X_test = split_test_df.drop([target_col]+drop_cols, axis=1)
y_test = split_test_df[target_col]

del data
del split_train_df
del split_val_df
del split_test_df

# COMMAND ----------

# MAGIC %md
# MAGIC ## IV. Modeling Classification
# MAGIC - Modelo usado correspondiente a LightGBM
# MAGIC - Data

# COMMAND ----------

print(type(classifier).__name__)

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
#            'classifier__n_estimators':[100, 150],
#            'classifier__max_depth': [3, 5],
#            'classifier__subsample': [0.75, 1.0],
#            'classifier__colsample_bytree': [0.75, 1.0],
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
    mlflow.log_param('periodo_inicio_test', train_end)
    mlflow.log_param('periodo_fin_test', test_end)
    mlflow.log_param('seed', seed_value)
    mlflow.log_param('Tabla', data_table)
    mlflow.log_param('Target', target_col)
    mlflow.log_param('Modelo', type(val_classifier).__name__)

    # ============================================
    # ARTEFACTOS
    # ============================================
#    fig_importance, feature_importances_df, column_importance = art_param_lgbm_importance(val_classifier)
#    feature_importances_df.to_csv('Feature_Importance.csv', index=False)
    fig_roc = art_roc_curve(y_test, y_test_prob)
    fig_pr = art_precision_recall_curve(y_test, y_test_prob)
    fig_histograma, mu_proba, sigma_proba, median_proba = art_param_prob_histogram(y_test_prob)
    mlflow.log_param('median_proba', median_proba)
    mlflow.log_param('average_proba', mu_proba)
    mlflow.log_param('sigma_proba', sigma_proba)

    # # Feature importance
    # mlflow.log_param('Column_Importance_1', column_importance[0])
    # mlflow.log_param('Column_Importance_2', column_importance[1])
    # mlflow.log_param('Column_Importance_3', column_importance[2])
    # mlflow.log_param('Column_Importance_4', column_importance[3])
    # mlflow.log_param('Column_Importance_5', column_importance[4])

    # # Figuras
    # mlflow.log_figure(fig_importance, 'data/Feature_Importance.png')
    mlflow.log_figure(fig_histograma, 'data/Histograma_Proba.png')
    mlflow.log_figure(fig_roc, 'data/Curva_ROC.png')
    mlflow.log_figure(fig_pr, 'data/Curva_PR.png')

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
