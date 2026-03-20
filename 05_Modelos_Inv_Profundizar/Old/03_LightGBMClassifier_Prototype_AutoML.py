# Databricks notebook source
# MAGIC %md
# MAGIC # LightGBM Classifier training
# MAGIC - This is an auto-generated notebook.
# MAGIC - To reproduce these results, attach this notebook to a cluster with runtime version **13.3.x-cpu-ml-scala2.12**, and rerun it.
# MAGIC - Compare trials in the [MLflow experiment](#mlflow/experiments/2815528559900208).
# MAGIC - Clone this notebook into your project folder by selecting **File > Clone** in the notebook toolbar.

# COMMAND ----------

# MAGIC %md
# MAGIC ##I. Importe Librerias

# COMMAND ----------

import numpy as np
import pandas as pd
from databricks import feature_store
from pyspark.sql.functions import rand
from pyspark.sql.types import FloatType
import mlflow
import matplotlib.pylab as plt
from sklearn import metrics

# models
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import xgboost as xgb
from scipy.stats import norm
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.calibration import CalibratedClassifierCV
import os
import uuid
import shutil
import pandas as pd
import mlflow
import databricks.automl_runtime
import numpy as np
from databricks import feature_store
from pyspark.sql.functions import rand
from pyspark.sql.types import FloatType
import datetime

# COMMAND ----------

# MAGIC %md
# MAGIC ##II. Parametros

# COMMAND ----------

# Periodos que entran
train_start = 202301
train_end = 202304
validation_end = 202306
test_end = 202308

target_col = "Te_inv_disp"
data_table = "dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_TARGET_CASTED_v2"
proportion_1s = 0.1
seed_value = 42
fecha_actual = datetime.datetime.now()
fecha = fecha_actual.strftime("%Y-%m-%d")  
name_run = fecha+"__"+data_table+"__"+target_col

# COMMAND ----------

# MAGIC %md
# MAGIC ###a. Sampling

# COMMAND ----------

# MAGIC %md
# MAGIC # Query para determinar PO de entrenamiento
# MAGIC query_target_train = f"""SELECT
# MAGIC                         TE_RUT,
# MAGIC                         TE_PERIODO_REF,
# MAGIC                         {target_col}
# MAGIC                         FROM 
# MAGIC                             {data}
# MAGIC                         WHERE 
# MAGIC                             TE_PERIODO_REF BETWEEN {train_start} AND {train_end} """
# MAGIC
# MAGIC # Undersampling
# MAGIC if proportion_1s > 0:
# MAGIC     target_train = spark.sql(query_target_train)
# MAGIC     target_1s = target_train.filter(f"""{target_col}==1""")
# MAGIC     target_0s = target_train.filter(f"""{target_col}==0""")
# MAGIC     tasa_natural_train = target_1s.count()/(target_0s.count()+target_1s.count())
# MAGIC
# MAGIC     # se definen proporciones para undersampling de clase mayoritaria
# MAGIC     proportion_0s = (1-proportion_1s)
# MAGIC     num_1s = target_1s.count()
# MAGIC     num_0s = target_0s.count()
# MAGIC
# MAGIC     num_rows = target_train.count()
# MAGIC     num_rows_undersampling = num_1s/proportion_1s
# MAGIC
# MAGIC     num_rows_undersampling_1s = num_1s #mantendrá su cantidad original
# MAGIC     num_rows_undersampling_0s = int(num_rows_undersampling - num_rows_undersampling_1s)
# MAGIC
# MAGIC     target_1s_undersampling = target_1s # no sufrirá cambios
# MAGIC     target_0s_undersampling = target_0s.orderBy(rand(seed=seed_value)).limit(num_rows_undersampling_0s)
# MAGIC
# MAGIC     target_train_undersampled = target_1s_undersampling.union(target_0s_undersampling)
# MAGIC     target_train = target_train_undersampled
# MAGIC
# MAGIC # Sin Undersampling
# MAGIC else:
# MAGIC     target_train = spark.sql(query_target_train)
# MAGIC     target_1s = target_train.filter('IE_TARGET==1')
# MAGIC     target_0s = target_train.filter('IE_TARGET==0')
# MAGIC     tasa_natural_train = target_1s.count()/(target_0s.count()+target_1s.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ###b. Data

# COMMAND ----------

import mlflow
import os
import uuid
import shutil
import pandas as pd
import mlflow
import databricks.automl_runtime

# Periodos que entran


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

# MAGIC %md
# MAGIC ## II. Pre-processing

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

bool_cols = ["ind_aum_cupo_fuera", "IND_GASTA_MOTORA_12M"]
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

num_cols = ["ANT_AUTO_NEW", "AVG_MTO_12M_SAUTO", "AVG_MTO_3M", "AVG_MTO_3M_6M", "AVG_MTO_3M_6M_OTRO", "AVG_MTO_3M_6M_PRT", "AVG_MTO_3M_ESC", "AVG_MTO_3M_MOTORA", "AVG_MTO_3M_OPT", "AVG_MTO_3M_OTRO", "AVG_MTO_3M_SDAD", "AVG_MTO_3M_SGO", "AVG_MTO_PAGOS_PAT_1M", "AVG_MTO_PAGOS_PAT_3M_6M", "AVG_MTO_PAGOS_PAT_6M", "AVG_MTO_PAGO_PEL_1M", "AVG_MTO_PAGO_PGD_6M", "AVG_PAGO_CON_1M", "AVG_PAGO_CON_6M", "AVG_PAGO_CRE_1M", "AVG_PAGO_CRE_3M_6M", "AVG_PAGO_HIP_6M", "AVG_PAGO_SER_PRINC_6M", "AVG_SALDO_CCT_3M", "AVG_SALDO_CCT_3M_6M", "AVG_SALDO_CCT_6M", "AVG_SALDO_LC_1M", "AVG_SALDO_LC_6M", "AVG_SALDO_LEM_6M", "AVG_SALDO_NAC_1M", "AVG_SALDO_NAC_3M", "AVG_SALDO_REVOLVING_1M", "AVG_SALDO_REVOLVING_6M", "AVG_SAL_CRE_1M", "AVG_SAL_CRE_3M", "AVG_SAL_CRE_CON_1M", "AVG_SAL_CRE_HIP_1M", "Cupo_LC_SISTEMA", "DeuLC_vs_cupo_6M", "DeuTC_vs_cupo_6M", "EVOL_MTO_ABONO_CCT_6M_12M", "EVOL_MTO_ABONO_REM_CCT_3M_6M", "EVOL_MTO_ABONO_REM_CCT_6M_12M", "EVOL_MTO_CARGO_CCT_3M_6M", "EVOL_MTO_CARGO_CCT_6M_12M", "EVOL_MTO_COMPRAS_3M_6M", "EVOL_MTO_COMPRAS_6M_12M", "EVOL_MTO_TAR_3M_6M_MOTORA", "EVOL_MTO_TAR_3M_6M_SAUTO", "EVOL_MTO_TAR_3M_6M_SDAD", "EVOL_NUM_ABONO_CCT_3M_6M", "EVOL_NUM_ABONO_CCT_6M_12M", "EVOL_NUM_AVANCES_6M_12M", "EVOL_NUM_CARGO_CCT_3M_6M", "EVOL_NUM_COMPRAS_3M_6M", "EVOL_NUM_INT_6M_12M", "EVOL_NUM_INT_EJE_3M_6M", "EVOL_NUM_INT_EJE_6M_12M", "EVOL_NUM_INT_WEB_6M_12M", "EVOL_PAGO_PEL_3M_6M", "EVOL_PAGO_PGD_3M_6M", "EVOL_SALDO_LC_3M_6M", "EVOL_SALDO_LC_6M_12M", "EVOL_SALDO_LEM_3M_6M", "EVOL_SAL_CRE_3M_6M", "EVOL_SAL_CRE_6M_12M", "EVOL_SAL_CRE_CON_3M_6M", "EVOL_SAL_CRE_CON_6M_12M", "EVOL_SAL_CRE_HIP_3M_6M", "EVOL_SAL_CRE_HIP_6M_12M", "EVOL_SOW_con_6M_12M", "EVOL_cup_lin_fuera_sbif_6M_12M", "EVOL_cupo_disp_sbif_3M_6M", "EVOL_cupo_nac_tc_6M_12M", "EVOL_deu_con_fuera_sbif_6M_12M", "EVOL_deu_hip_fuera_sbif_6M_12M", "EVOL_deuda_con_sbif_3M_6M", "EVOL_deuda_con_sbif_6M_12M", "EVOL_deuda_hip_sbif_3M_6M", "EVOL_deuda_hip_sbif_6M_12M", "EVOL_inver_tot_3M_6M", "EVOL_num_acreed_sbif_3M_6M", "FACT_TC_AVG_1M", "FACT_TC_CUO_AVG_6M", "FACT_TC_CUO_AVG_6M_12M", "FACT_TC_DEU_NAC_AVG_1M", "FACT_TC_MAX_12M", "FACT_TC_PAGO_AVG_1M", "FACT_TC_PAGO_AVG_6M", "FACT_TC_REV_AVG_1M", "FACT_TC_REV_AVG_6M", "IND_GASTA_MOTORA_12M", "MAX_ABONO_CCT_1M", "MAX_ABONO_CCT_3M", "MAX_CARGO_CCT_1M", "MAX_CARGO_CCT_3M", "MAX_DIAS_TC_BLOQUEADA", "MAX_MTO_ABONO_REM_CCT_1M", "MAX_MTO_ABONO_REM_CCT_3M", "MAX_MTO_PAGOS_PAT_12M", "MAX_MTO_PAGO_CTAS_12M", "MAX_MTO_PAGO_PGD_12M", "MAX_NUM_CARGO_CCT_1M", "MAX_SALDO_CCT_1M", "MAX_SALDO_CCT_3M", "MAX_SALDO_CUOTAS_12M", "MAX_SALDO_CUOTAS_1M", "MAX_SALDO_INT_12M", "MAX_SALDO_INT_1M", "MAX_SALDO_LC_12M", "MAX_SALDO_LC_1M", "MAX_SALDO_LC_6M", "MAX_SALDO_LEM_12M", "MAX_SALDO_LEM_1M", "MAX_SALDO_LEM_6M", "MAX_SALDO_NAC_1M", "MAX_SALDO_REVOLVING_12M", "MAX_SALDO_REVOLVING_1M", "MAX_SAL_CRE_12M", "MAX_SAL_CRE_CON_12M", "MTO_AVG_ABONO_CCT_3M", "MTO_AVG_ABONO_CCT_6M", "MTO_AVG_ABONO_INV_CCT_3M", "MTO_AVG_ABONO_INV_CCT_6M", "MTO_AVG_ABONO_REM_CCT_1M", "MTO_AVG_ABONO_REM_CCT_6M", "MTO_AVG_CARGO_CCT_1M", "MTO_AVG_CARGO_CCT_3M", "MTO_AVG_CARGO_CCT_6M", "MTO_AVG_COMPRAS_NAC_1M", "MTO_AVG_COMPRAS_NAC_3M", "MTO_AVG_COMPRAS_NAC_6M", "MTO_MAX_COMPRAS_NAC_3M", "MTO_TRANSF_6M", "MTO_TRANSF_A_BCI_6M", "MTO_TRANSF_SI_MISMO_6M", "NRO_AUTOS_NEW", "NUM_AVG_ABONO_CCT_1M", "NUM_AVG_ABONO_CCT_3M", "NUM_AVG_ABONO_CCT_6M", "NUM_AVG_AVANCES_6M", "NUM_AVG_CARGO_CCT_3M", "NUM_AVG_CARGO_CCT_6M_12M", "NUM_AVG_CARGO_CCT_TC_3M", "NUM_AVG_COMPRAS_NAC_6M", "NUM_INT_EJE_6M", "NUM_INT_WEB_1M", "NUM_INT_WEB_6M", "NUM_MAX_COMPRAS_NAC_12M", "NUM_MAX_COMPRAS_NAC_3M", "NUM_MAX_COMPRAS_NAC_6M", "RATIO_FACT_TC_AVG_1M_6M", "RATIO_MAX_SALDO_NAC_1M_6M", "RATIO_MTO_ABONO_CCT_1M_6M", "RATIO_MTO_COMPRAS_1M_6M", "RATIO_MTO_PAGOS_PAT_1M_6M", "RATIO_NUM_CARGO_CCT_1M_6M", "RATIO_NUM_INT_EJE_1M_6M", "RATIO_NUM_INT_WEB_1M_6M", "RATIO_PAGO_CTAS_1M_6M", "RATIO_PAGO_FACT_TC_1M", "RATIO_PAGO_FACT_TC_6M", "RATIO_PAGO_PEL_1M_6M", "RATIO_PAGO_PGD_1M_6M", "RATIO_PAGO_SER_PRINC_1M_6M", "RATIO_SAL_CRE_1M_6M", "RATIO_cupo_disp_sbif_1M_6M", "RATIO_deuda_con_sbif_1M_6M", "RATIO_deuda_hip_sbif_1M_6M", "RATIO_inver_tot_1M_6M", "ant_primer_cons", "ant_primer_fmu", "ant_primer_hip", "ant_primer_seg", "ant_primera_cct", "ant_primera_cpr", "ant_primera_lc", "ant_primera_tc", "ant_ultima_cct", "ant_ultima_cpr", "ant_ultima_tc", "ant_ultimo_cons", "ant_ultimo_fmu", "ant_ultimo_hip", "ant_ultimo_seg", "antiguedad_global", "capital_total_dap", "cargoCCT_sbif_vs_renta", "conscupo_sbif_vs_renta", "cupo_sbif_vs_renta", "cupolc_vs_renta", "cupotc_vs_renta", "deuda_con_sbif_vs_renta", "deuda_hip_sbif_vs_renta", "dias_aper_ult_reclamo", "dias_resolucion_ult_reclamo", "dias_ult_cierre_reclamo", "dif_minmax_conscupo_sbif", "din_cons_ComPAC", "din_fuera_Transf", "din_fuera_suc", "din_fuera_tdtc", "din_fuga_Transf", "edad", "ind_aum_cupo_fuera", "ind_cct", "ind_com", "ind_cpr", "ind_dap", "ind_fmu", "ind_hip", "ind_lem", "ind_seg", "ind_seg_cesantia", "ind_tc", "linDispBCI", "max_12m_cupo_disp_sbif", "max_12m_cupo_nac_lc", "max_12m_cupo_nac_lem", "max_12m_cupo_nac_tc", "max_12m_deu_com_bci_sbif", "max_12m_deuda_hip_sbif", "max_12m_deuda_mcv_sbif", "max_12m_disp_ldc_bci", "max_12m_inver_tot", "max_12m_marg_con_bci", "max_12m_marg_glob_bci", "max_12m_marg_ldc_bci", "max_12m_marg_tdc_bci", "max_monto_cons", "max_tasa_interes_cons", "med3m_cupo_disp_sbif", "med3m_cupo_nac_lc", "med3m_cupo_nac_lem", "med3m_cupo_nac_tc", "med3m_deuda_con_sbif", "med3m_deuda_hip_sbif", "med3m_num_acreed_sbif", "med3mant_cupo_nac_lc", "med6M_ENDEUD_SBIF", "med6m_SOW_hip", "med6m_conscupo_sbif", "med6m_cup_lin_fuera_sbif", "med6m_cupo_disp_sbif", "med6m_cupo_nac_lc", "med6m_cupo_nac_lem", "med6m_cupo_nac_tc", "med6m_deu_con_fuera_sbif", "med6m_deuda_con_sbif", "med6m_deuda_hip_sbif", "med6mant_cupo_nac_lc", "num_Compras_rubroauto", "num_pat_seg", "num_prod_dist", "num_prod_tot", "prima_total_seg", "proximo_vencimiento_cons", "proximo_vencimiento_dapF", "proximo_vencimiento_seg", "proximo_vencimiento_segauto", "recencia_cierre_com", "recencia_cierre_cons", "recencia_cierre_cpr", "recencia_cierre_hip", "recencia_cierre_lc", "recencia_cierre_seg", "recencia_cierre_tc", "renta", "ult_DeuTC_vs_cupo", "ult_ENDEUD_SBIF", "ult_SOW_con", "ult_SOW_hip", "ult_cup_lin_fuera_sbif", "ult_cupo_disp_sbif", "ult_cupo_nac_lc", "ult_cupo_nac_tc", "ult_deu_con_fuera_sbif", "ult_deu_hip_fuera_sbif", "ult_deuda_con_sbif", "ult_deuda_hip_sbif", "ult_deuda_mcv_sbif", "ult_deuda_mor_sbif", "ult_inver_tot", "ult_marg_con_bci", "ult_num_acreed_sbif", "ult_sald_mes_previo", "ultimo_vencimiento_dapF"]

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

num_imputers = []
num_imputers.append(("impute_mean", SimpleImputer(), num_cols))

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

categorical_cols = ["ind_cct", "ind_com", "ind_cpr", "ind_hip", "ind_lem", "ind_seg_cesantia", "ind_tc", "num_prod_dist"]

one_hot_imputers = []
one_hot_pipeline = Pipeline(steps=[
    ("imputers", ColumnTransformer(one_hot_imputers, remainder="passthrough")),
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

# Juego con columnas de datos
drop_cols = ["Te_inv", "Te_disp", "Te_periodo_ref", "Te_rut", "rut", "party_id", "fecha_ref"]
target_col = "Te_inv_disp"

# Train-Split es por la columna de fecha-periodo
split_train_df = data.loc[data["fecha_ref"] <= train_end]
split_val_df = data.loc[(data["fecha_ref"] > train_end)&(data["fecha_ref"] <= validation_end)]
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

import lightgbm
from lightgbm import LGBMClassifier

help(LGBMClassifier)

# COMMAND ----------

# MAGIC %md
# MAGIC ###a. Without AutoML

# COMMAND ----------

# Instancaindo mis componentes
lgbmc_classifier = LGBMClassifier()
pipe_model = Pipeline([("preprocessor", preprocessor),
                       ("classifier", lgbmc_classifier)])

# Definiendo el espacio para buscar los hiperparametros
params = {  
            'classifier__learning_rate': [0.01, 0.05, 0.1],
            'classifier__n_estimators':[100, 150],
#            'classifier__max_depth': [3, 5],
#            'classifier__subsample': [0.75, 1.0],
#            'classifier__colsample_bytree': [0.75, 1.0],
            'classifier__scale_pos_weight': [1], #proportion_0s/proportion_1s
            } 

# Definiendo las etapas a realizar
grid_search = GridSearchCV(pipe_model,
                           params,
                           cv = 1,
                           scoring = ['f1','roc_auc'],
                           refit = 'roc_auc',
                           verbose = 3)


# COMMAND ----------

# MAGIC %md
# MAGIC ###b. Model Registry

# COMMAND ----------

fs = feature_store.FeatureStoreClient()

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
#    bs_proba_actual = brier_score_loss(y_test, y_test_actual, pos_label=2)

    ## Metricas de Perfomance
    mlflow.log_metric("train_aucroc", metrics.roc_auc_score(y_train, y_train_prob))
    mlflow.log_metric("train_aucpr", metrics.average_precision_score(y_train, y_train_prob))
    mlflow.log_metric("val_aucroc", metrics.roc_auc_score(y_val, y_val_prob))
    mlflow.log_metric("val_aucpr", metrics.average_precision_score(y_val, y_val_prob))

    mlflow.log_metric("test_aucroc", metrics.roc_auc_score(y_test, y_test_prob))
    mlflow.log_metric("test_aucpr", metrics.average_precision_score(y_test, y_test_prob))
    mlflow.log_metric("brier_score", bs_proba)

    # PARÁMETROS
    mlflow.log_param('periodo_inicio_train', train_start)
    mlflow.log_param('periodo_fin_train', train_end)
    mlflow.log_param('periodo_inicio_test', train_end)
    mlflow.log_param('periodo_fin_test', test_end)
#    mlflow.log_param('tasa_natural_train', tasa_natural_train)
#    mlflow.log_param('proportion_1s', proportion_1s)
    mlflow.log_param('seed', seed_value)
    mlflow.log_param('median_proba', np.median(y_test_prob))
    mlflow.log_param('average_proba', np.mean(y_test_prob))
    mlflow.log_param('Tabla', data_table)
    mlflow.log_param('Target', target_col)


# COMMAND ----------

# MAGIC %md
# MAGIC ###b. AutoML Approach

# COMMAND ----------

# MAGIC %md
# MAGIC #### Define the objective function
# MAGIC The objective function used to find optimal hyperparameters. By default, this notebook only runs
# MAGIC this function once (`max_evals=1` in the `hyperopt.fmin` invocation) with fixed hyperparameters, but
# MAGIC hyperparameters can be tuned by modifying `space`, defined below. `hyperopt.fmin` will then use this
# MAGIC function's return value to search the space to minimize the loss.

# COMMAND ----------

# MAGIC %md
# MAGIC import mlflow
# MAGIC from mlflow.models import Model, infer_signature, ModelSignature
# MAGIC from mlflow.pyfunc import PyFuncModel
# MAGIC from mlflow import pyfunc
# MAGIC import sklearn
# MAGIC from sklearn import set_config
# MAGIC from sklearn.pipeline import Pipeline
# MAGIC from hyperopt import hp, tpe, fmin, STATUS_OK, Trials
# MAGIC
# MAGIC def objective(params):
# MAGIC   with mlflow.start_run(run_name = name_run) as mlflow_run
# MAGIC     lgbmc_classifier = LGBMClassifier(**params)
# MAGIC     model = Pipeline([
# MAGIC         ("preprocessor", preprocessor),
# MAGIC         ("classifier", lgbmc_classifier),
# MAGIC     ])
# MAGIC
# MAGIC     model.fit(X_train, y_train)
# MAGIC
# MAGIC     # Log metrics for the training set
# MAGIC     mlflow_model = Model()
# MAGIC     pyfunc.add_to_model(mlflow_model, loader_module="mlflow.sklearn")
# MAGIC     pyfunc_model = PyFuncModel(model_meta=mlflow_model, model_impl=model)
# MAGIC
# MAGIC     training_eval_result = mlflow.evaluate(
# MAGIC         model=pyfunc_model,
# MAGIC         data=X_train.assign(**{str(target_col):y_train}),
# MAGIC         targets=target_col,
# MAGIC         model_type="classifier",
# MAGIC         evaluator_config = {"log_model_explainability": False,
# MAGIC                             "metric_prefix": "training_"}
# MAGIC     )
# MAGIC     lgbmc_training_metrics = training_eval_result.metrics
# MAGIC
# MAGIC     # Log metrics for the validation set
# MAGIC     val_eval_result = mlflow.evaluate(
# MAGIC         model=pyfunc_model,
# MAGIC         data=X_val.assign(**{str(target_col):y_val}),
# MAGIC         targets=target_col,
# MAGIC         model_type="classifier",
# MAGIC         evaluator_config = {"log_model_explainability": False,
# MAGIC                             "metric_prefix": "val_"  }
# MAGIC     )
# MAGIC     lgbmc_val_metrics = val_eval_result.metrics
# MAGIC
# MAGIC     # Log metrics for the test set
# MAGIC     test_eval_result = mlflow.evaluate(
# MAGIC         model=pyfunc_model,
# MAGIC         data=X_test.assign(**{str(target_col):y_test}),
# MAGIC         targets=target_col,
# MAGIC         model_type="classifier",
# MAGIC         evaluator_config = {"log_model_explainability": False,
# MAGIC                             "metric_prefix": "test_"  }
# MAGIC     )
# MAGIC     lgbmc_test_metrics = test_eval_result.metrics
# MAGIC
# MAGIC     loss = -lgbmc_val_metrics["val_f1_score"]
# MAGIC
# MAGIC     # Truncate metric key names so they can be displayed together
# MAGIC     lgbmc_val_metrics = {k.replace("val_", ""): v for k, v in lgbmc_val_metrics.items()}
# MAGIC     lgbmc_test_metrics = {k.replace("test_", ""): v for k, v in lgbmc_test_metrics.items()}
# MAGIC
# MAGIC     return {
# MAGIC       "loss": loss,
# MAGIC       "status": STATUS_OK,
# MAGIC       "val_metrics": lgbmc_val_metrics,
# MAGIC       "test_metrics": lgbmc_test_metrics,
# MAGIC       "model": model,
# MAGIC       "run": mlflow_run,
# MAGIC     }
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #### Configure the hyperparameter search space
# MAGIC Configure the search space of parameters. Parameters below are all constant expressions but can be
# MAGIC modified to widen the search space. For example, when training a decision tree classifier, to allow
# MAGIC the maximum tree depth to be either 2 or 3, set the key of 'max_depth' to
# MAGIC `hp.choice('max_depth', [2, 3])`. Be sure to also increase `max_evals` in the `fmin` call below.
# MAGIC
# MAGIC See https://docs.databricks.com/applications/machine-learning/automl-hyperparam-tuning/index.html
# MAGIC for more information on hyperparameter tuning as well as
# MAGIC http://hyperopt.github.io/hyperopt/getting-started/search_spaces/ for documentation on supported
# MAGIC search expressions.
# MAGIC
# MAGIC For documentation on parameters used by the model in use, please see:
# MAGIC https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html
# MAGIC
# MAGIC NOTE: The above URL points to a stable version of the documentation corresponding to the last
# MAGIC released version of the package. The documentation may differ slightly for the package version
# MAGIC used by this notebook.

# COMMAND ----------

space = {
  # "colsample_bytree": 0.5585156438100877,
  # "lambda_l1": 15.598786441548214,
  # "lambda_l2": 103.23491638022098,
  # "learning_rate": 0.10245858963966506,
  # "max_bin": 472,
  "max_depth": 1,
  # "min_child_samples": 155,
  # "n_estimators": 214,
  # "num_leaves": 732,
  # "path_smooth": 57.49691453138419,
  # "subsample": 0.7232008248587474,
  "random_state": 58130816,
}

# COMMAND ----------

# MAGIC %md
# MAGIC #### Run trials
# MAGIC When widening the search space and training multiple models, switch to `SparkTrials` to parallelize
# MAGIC training on Spark:
# MAGIC ```
# MAGIC from hyperopt import SparkTrials
# MAGIC trials = SparkTrials()
# MAGIC ```
# MAGIC
# MAGIC NOTE: While `Trials` starts an MLFlow run for each set of hyperparameters, `SparkTrials` only starts
# MAGIC one top-level run; it will start a subrun for each set of hyperparameters.
# MAGIC
# MAGIC See http://hyperopt.github.io/hyperopt/scaleout/spark/ for more info.

# COMMAND ----------

# MAGIC %md
# MAGIC from hyperopt import SparkTrials
# MAGIC trials = SparkTrials()
# MAGIC
# MAGIC fmin(objective,
# MAGIC      space=space,
# MAGIC      algo=tpe.suggest,
# MAGIC      max_evals=1,  # Increase this when widening the hyperparameter search space.
# MAGIC      trials=trials)
# MAGIC
# MAGIC best_result = trials.best_trial["result"]
# MAGIC model = best_result["model"]
# MAGIC mlflow_run = best_result["run"]
# MAGIC
# MAGIC display(
# MAGIC   pd.DataFrame(
# MAGIC     [best_result["val_metrics"], best_result["test_metrics"]],
# MAGIC     index=["validation", "test"]))
# MAGIC
# MAGIC set_config(display="diagram")
# MAGIC model

# COMMAND ----------

# MAGIC %md
# MAGIC ## V. Feature importance
# MAGIC
# MAGIC SHAP is a game-theoretic approach to explain machine learning models, providing a summary plot
# MAGIC of the relationship between features and model output. Features are ranked in descending order of
# MAGIC importance, and impact/color describe the correlation between the feature and the target variable.
# MAGIC - Generating SHAP feature importance is a very memory intensive operation, so to ensure that AutoML can run trials without
# MAGIC   running out of memory, we disable SHAP by default.<br />
# MAGIC   You can set the flag defined below to `shap_enabled = True` and re-run this notebook to see the SHAP plots.
# MAGIC - To reduce the computational overhead of each trial, a single example is sampled from the validation set to explain.<br />
# MAGIC   For more thorough results, increase the sample size of explanations, or provide your own examples to explain.
# MAGIC - SHAP cannot explain models using data with nulls; if your dataset has any, both the background data and
# MAGIC   examples to explain will be imputed using the mode (most frequent values). This affects the computed
# MAGIC   SHAP values, as the imputed samples may not match the actual data distribution.
# MAGIC
# MAGIC For more information on how to read Shapley values, see the [SHAP documentation](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/An%20introduction%20to%20explainable%20AI%20with%20Shapley%20values.html).

# COMMAND ----------

# MAGIC %md
# MAGIC # Set this flag to True and re-run the notebook to see the SHAP plots
# MAGIC shap_enabled = True

# COMMAND ----------

if shap_enabled:
    mlflow.autolog(disable=True)
    mlflow.sklearn.autolog(disable=True)
    from shap import KernelExplainer, summary_plot
    # SHAP cannot explain models using data with nulls.
    # To enable SHAP to succeed, both the background data and examples to explain are imputed with the mode (most frequent values).
    mode = X_train.mode().iloc[0]

    # Sample background data for SHAP Explainer. Increase the sample size to reduce variance.
    train_sample = X_train.sample(n=min(100, X_train.shape[0]), random_state=58130816).fillna(mode)

    # Sample some rows from the validation set to explain. Increase the sample size for more thorough results.
    example = X_val.sample(n=min(100, X_val.shape[0]), random_state=58130816).fillna(mode)

    # Use Kernel SHAP to explain feature importance on the sampled rows from the validation set.
    predict = lambda x: model.predict(pd.DataFrame(x, columns=X_train.columns))
    explainer = KernelExplainer(predict, train_sample, link="identity")
    shap_values = explainer.shap_values(example, l1_reg=False, nsamples=500)
    summary_plot(shap_values, example, class_names=model.classes_)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inference
# MAGIC [The MLflow Model Registry](https://docs.databricks.com/applications/mlflow/model-registry.html) is a collaborative hub where teams can share ML models, work together from experimentation to online testing and production, integrate with approval and governance workflows, and monitor ML deployments and their performance. The snippets below show how to add the model trained in this notebook to the model registry and to retrieve it later for inference.
# MAGIC
# MAGIC > **NOTE:** The `model_uri` for the model already trained in this notebook can be found in the cell below
# MAGIC
# MAGIC ### Register to Model Registry
# MAGIC ```
# MAGIC model_name = "Example"
# MAGIC
# MAGIC model_uri = f"runs:/{ mlflow_run.info.run_id }/model"
# MAGIC registered_model_version = mlflow.register_model(model_uri, model_name)
# MAGIC ```
# MAGIC
# MAGIC ### Load from Model Registry
# MAGIC ```
# MAGIC model_name = "Example"
# MAGIC model_version = registered_model_version.version
# MAGIC
# MAGIC model_uri=f"models:/{model_name}/{model_version}"
# MAGIC model = mlflow.pyfunc.load_model(model_uri=model_uri)
# MAGIC model.predict(input_X)
# MAGIC ```
# MAGIC
# MAGIC ### Load model without registering
# MAGIC ```
# MAGIC model_uri = f"runs:/{ mlflow_run.info.run_id }/model"
# MAGIC
# MAGIC model = mlflow.pyfunc.load_model(model_uri=model_uri)
# MAGIC model.predict(input_X)
# MAGIC ```

# COMMAND ----------

# model_uri for the generated model
print(f"runs:/{ mlflow_run.info.run_id }/model")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Confusion matrix for validation data
# MAGIC
# MAGIC We show the confusion matrix of the model on the validation data.
# MAGIC
# MAGIC For the plots evaluated on the training and the test data, check the artifacts on the MLflow run page.

# COMMAND ----------

# MAGIC %md
# MAGIC # Click the link to see the MLflow run page
# MAGIC displayHTML(f"<a href=#mlflow/experiments/2815528559900208/runs/{ mlflow_run.info.run_id }/artifactPath/model> Link to model run page </a>")

# COMMAND ----------

# MAGIC %md
# MAGIC import uuid
# MAGIC from IPython.display import Image
# MAGIC
# MAGIC # Create temp directory to download MLflow model artifact
# MAGIC eval_temp_dir = os.path.join(os.environ["SPARK_LOCAL_DIRS"], "tmp", str(uuid.uuid4())[:8])
# MAGIC os.makedirs(eval_temp_dir, exist_ok=True)
# MAGIC
# MAGIC # Download the artifact
# MAGIC eval_path = mlflow.artifacts.download_artifacts(run_id=mlflow_run.info.run_id, dst_path=eval_temp_dir)

# COMMAND ----------

# MAGIC %md
# MAGIC eval_confusion_matrix_path = os.path.join(eval_path, "val_confusion_matrix.png")
# MAGIC display(Image(filename=eval_confusion_matrix_path))