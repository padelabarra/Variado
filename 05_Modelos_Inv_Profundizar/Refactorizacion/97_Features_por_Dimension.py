# Databricks notebook source
# MAGIC %md
# MAGIC #Tablones por Dimensión
# MAGIC Para cada dimensión de variables dentro de las variables analizadas, se hizo un **_feature selection_** por dimensión, para poder elegir finalmente todas la variables que construyen el tablon final.<br>
# MAGIC Se tienen **diez** dimensiones, que corresponden a las siguientes:
# MAGIC - Bienes Raices
# MAGIC - Cuentas Corrientes
# MAGIC - D&A
# MAGIC - Demograficas
# MAGIC - Deuda
# MAGIC - Disparos Competencia
# MAGIC - Feature Store
# MAGIC - Indicadores
# MAGIC - Inversiones
# MAGIC - Recencia Inv
# MAGIC - Relacionados
# MAGIC - Mercados
# MAGIC
# MAGIC Toda la lógica de features se encuentra guardada en el siguiente [Google Sheet](https://docs.google.com/spreadsheets/d/1rVdKBnl9GQJ6aG5oEe0M6KnR5gpZyjudJsWmcfU0AqY/edit?gid=1938450906#gid=1938450906).<br>
# MAGIC El resultado de los analisis se encuentra en los experimentos dentro de Databricks llamados [03_Experiment](https://adb-7184861004951232.12.azuredatabricks.net/ml/experiments/3649842703527877?o=7184861004951232&searchFilter=&orderByKey=attributes.start_time&orderByAsc=false&startTime=ALL&lifecycleFilter=Active&modelVersionFilter=All+Runs&datasetsFilter=W10%3D). <br>**Cada experimento cuenta con sus propios artefactos (un feature importance por corrida, que es de donde se selecciono las features por dimensiones).**

# COMMAND ----------

# MAGIC %md
# MAGIC ##I. Crear Tablones por Dimensión

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_BIENES AS (
# MAGIC   SELECT 
# MAGIC     Te_monto_vehi_AVG_3m
# MAGIC     ,	Te_n_bbrr_part_AVG_3m
# MAGIC     ,	Te_n_bbrr_otros_MAX_12m
# MAGIC     ,	Te_monto_bbrr_part_MAX_3m
# MAGIC     ,	Te_n_bbrr_AVG_12m
# MAGIC     ,	Te_monto_bbrr_otros_MAX_3m
# MAGIC     ,	Te_monto_bbrr_part_AVG_3m
# MAGIC     ,	Te_n_vehi_AVG_12m
# MAGIC     ,	Te_n_vehi_MAX_6m
# MAGIC     ,	Te_n_vehi_AVG_3m
# MAGIC     ,	Te_monto_bbrr_otros_AVG_12m
# MAGIC     ,	Te_n_vehi_AVG_6m
# MAGIC     ,	Te_n_bbrr_com_AVG_3m
# MAGIC     ,	Te_n_bbrr_part_MAX_6m
# MAGIC     ,	Te_monto_bbrr_com_MAX_12m
# MAGIC     ,	Te_monto_bbrr_otros_AVG_3m
# MAGIC     ,	Te_monto_bbrr_part_AVG_12m
# MAGIC     ,	Te_monto_bbrr_MAX_12m
# MAGIC     ,	Te_monto_bbrr_part_MAX_12m
# MAGIC     ,	Te_n_bbrr_com_AVG_6m
# MAGIC     ,	Te_n_bbrr_MAX_12m
# MAGIC     ,	Te_monto_bbrr_com_AVG_12m
# MAGIC     ,	Te_monto_bbrr_com_AVG_6m
# MAGIC     ,	Te_monto_vehi_MAX_6m
# MAGIC     ,	Te_n_bbrr_com_MAX_12m
# MAGIC     ,	Te_n_vehi_MAX_12m
# MAGIC     ,	Te_n_bbrr_otros_MAX_3m
# MAGIC     ,	Te_monto_bbrr_AVG_3m
# MAGIC     ,	Te_monto_vehi_MAX_12m
# MAGIC     ,	Te_n_bbrr_com_AVG_12m
# MAGIC     ,	Te_monto_vehi_AVG_6m
# MAGIC     ,	Te_monto_vehi_AVG_12m
# MAGIC     ,	Te_n_bbrr_otros_AVG_6m
# MAGIC     ,	Te_n_bbrr_part_MAX_3m
# MAGIC     ,	Te_n_bbrr_otros_AVG_12m
# MAGIC     ,	Te_n_bbrr_AVG_6m
# MAGIC     ,	Te_monto_bbrr_MAX_6m
# MAGIC     ,	Te_monto_bbrr_com_MAX_3m
# MAGIC     ,	Te_n_bbrr_com_MAX_3m
# MAGIC     ,	Te_monto_vehi_MAX_3m
# MAGIC     ,	Te_monto_bbrr_otros_MAX_12m
# MAGIC     ,	Te_n_bbrr_otros_MAX_6m
# MAGIC     ,	Te_n_bbrr_com_MAX_6m
# MAGIC     ,	Te_monto_bbrr_com_AVG_3m
# MAGIC     ,	Te_n_bbrr_MAX_3m
# MAGIC     ,	Te_n_bbrr_part_AVG_6m
# MAGIC     ,	Te_monto_bbrr_otros_AVG_6m
# MAGIC     ,	Te_monto_bbrr_com_MAX_6m
# MAGIC     ,	Te_n_bbrr_AVG_3m
# MAGIC     ,	Te_n_bbrr_MAX_6m
# MAGIC     ,	Te_monto_bbrr_MAX_3m
# MAGIC     ,	Te_n_bbrr_otros_AVG_3m
# MAGIC     ,	Te_monto_bbrr_AVG_6m
# MAGIC     ,	Te_monto_bbrr_AVG_12m
# MAGIC     ,	Te_n_bbrr_part_AVG_12m
# MAGIC     ,	Te_n_vehi_MAX_3m
# MAGIC     ,	Te_monto_bbrr_otros_MAX_6m
# MAGIC     ,	Te_monto_bbrr_part_AVG_6m
# MAGIC     ,	Te_n_bbrr_part_MAX_12m
# MAGIC     ,	Te_monto_bbrr_part_MAX_6m
# MAGIC     , Te_inv_disp
# MAGIC     , Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_CTAS_CORRIENTES AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC     ,	ID_EVOL_CUPO_NAC_TC_6M_12M
# MAGIC     ,	ID_NUM_INT_1M
# MAGIC     ,	ID_MAX_SALDO_CCT_12M
# MAGIC     ,	ID_MAX_SALDO_CCT_1M
# MAGIC     ,	ID_MAX_ABONO_CCT_1M
# MAGIC     ,	ID_MAX_SALDO_CCT_3M
# MAGIC     ,	ID_AVG_SALDO_CCT_1M
# MAGIC     ,	ID_EVOL_INVER_TOT_6M_12M
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_DATA_ANALYTICS AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC     ,	Te_tier_encuesta
# MAGIC     ,	Td_r_12m
# MAGIC     ,	Td_r_1m
# MAGIC     ,	Td_r_3m
# MAGIC     ,	Td_r_6m
# MAGIC     ,	Td_r_ytd
# MAGIC     ,	Te_tier_portafolio
# MAGIC     ,	Te_tier_sofisticacion
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_DEMOGRAFICAS AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC     ,	IE_EDAD
# MAGIC     ,	ID_RENTA
# MAGIC     ,	ID_ANTIGUEDAD_GLOBAL
# MAGIC     ,	Te_edad
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_DEUDA AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC     ,	ID_ULT_ENDEUD_SBIF
# MAGIC     ,	Te_num_acreededores
# MAGIC     ,	Td_deuda_ext
# MAGIC     ,	Td_mora_vencida_60_90d
# MAGIC     ,	Td_mora_castigada_90d
# MAGIC     ,	Td_deuda_SF_ind
# MAGIC     ,	Td_deuda_SF_dir
# MAGIC     ,	Te_monto_linea_sistema
# MAGIC     ,	Td_mora_castigada_90d_AVG_3m
# MAGIC     ,	Td_deuda_SF_ind_MAX_3m
# MAGIC     ,	Te_monto_linea_sistema_AVG_3m
# MAGIC     ,	Td_mora_castigada_90d_MAX_3m
# MAGIC     ,	Td_deuda_SF_dir_MAX_3m
# MAGIC     ,	Td_deuda_SF_dir_AVG_3m
# MAGIC     ,	Te_num_acreededores_AVG_3m
# MAGIC     ,	Td_mora_vencida_60_90d_AVG_3m
# MAGIC     ,	Td_deuda_SF_ind_AVG_3m
# MAGIC     ,	Te_monto_linea_sistema_MAX_3m
# MAGIC     ,	Td_mora_vencida_60_90d_MAX_3m
# MAGIC     ,	Te_num_acreededores_MAX_3m
# MAGIC     ,	Td_deuda_SF_ind_MAX_6m
# MAGIC     ,	Td_mora_vencida_60_90d_AVG_6m
# MAGIC     ,	Te_monto_linea_sistema_AVG_6m
# MAGIC     ,	Te_monto_linea_sistema_MAX_6m
# MAGIC     ,	Td_mora_vencida_60_90d_MAX_6m
# MAGIC     ,	Td_mora_castigada_90d_MAX_6m
# MAGIC     ,	Td_deuda_SF_ind_AVG_6m
# MAGIC     ,	Td_mora_castigada_90d_AVG_6m
# MAGIC     ,	Td_deuda_SF_dir_AVG_6m
# MAGIC     ,	Te_num_acreededores_MAX_6m
# MAGIC     ,	Te_num_acreededores_AVG_6m
# MAGIC     ,	Td_deuda_SF_dir_MAX_6m
# MAGIC     ,	Td_deuda_SF_dir_AVG_12m
# MAGIC     ,	Td_deuda_SF_ind_MAX_12m
# MAGIC     ,	Td_mora_vencida_60_90d_MAX_12m
# MAGIC     ,	Te_monto_linea_sistema_AVG_12m
# MAGIC     ,	Td_mora_castigada_90d_AVG_12m
# MAGIC     ,	Te_monto_linea_sistema_MAX_12m
# MAGIC     ,	Td_mora_vencida_60_90d_AVG_12m
# MAGIC     ,	Te_num_acreededores_AVG_12m
# MAGIC     ,	Td_mora_castigada_90d_MAX_12m
# MAGIC     ,	Td_deuda_SF_dir_MAX_12m
# MAGIC     ,	Te_num_acreededores_MAX_12m
# MAGIC     ,	Td_deuda_SF_ind_AVG_12m
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_DISPAROS AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC     , Te_n_disp_cdb_SUM_3m
# MAGIC     ,	Te_monto_disp_agf_AVG_3m
# MAGIC     ,	Te_monto_disp_wm_AVG_3m
# MAGIC     ,	Te_monto_entr_otros_AVG_3m
# MAGIC     ,	Te_monto_entr_cdb_AVG_3m
# MAGIC     ,	Te_monto_disp_cdb_AVG_3m
# MAGIC     ,	Te_monto_entr_agf_MAX_3m
# MAGIC     ,	Te_monto_AVG_3m
# MAGIC     ,	Te_n_disp_MAX_3m
# MAGIC     ,	Te_n_entr_agf_MAX_3m
# MAGIC     ,	Te_monto_disp_cdb_MAX_3m
# MAGIC     ,	Te_monto_entr_cdb_MAX_3m
# MAGIC     ,	Te_monto_entr_agf_AVG_3m
# MAGIC     ,	Te_n_entr_MAX_3m
# MAGIC     ,	Te_monto_disp_otros_SUM_3m
# MAGIC     ,	Te_n_disp_AVG_3m
# MAGIC     ,	Te_monto_MAX_3m
# MAGIC     ,	Te_monto_disp_cdb_SUM_3m
# MAGIC     ,	Te_n_entr_cdb_MAX_3m
# MAGIC     ,	Te_n_entr_agf_AVG_3m
# MAGIC     ,	Te_n_entr_AVG_3m
# MAGIC     ,	Te_monto_entr_wm_AVG_3m
# MAGIC     ,	Te_n_entr_wm_MAX_3m
# MAGIC     ,	Te_n_disp_agf_AVG_3m
# MAGIC     ,	Te_n_disp_otros_MAX_3m
# MAGIC     ,	Te_monto_entr_MAX_3m
# MAGIC     ,	Te_monto_disp_agf_MAX_3m
# MAGIC     ,	Te_monto_disp_otros_AVG_3m
# MAGIC     ,	Te_n_disp_wm_AVG_3m
# MAGIC     ,	Te_n_disp_SUM_3m
# MAGIC     ,	Te_n_entr_otros_MAX_3m
# MAGIC     ,	Te_monto_disp_wm_SUM_3m
# MAGIC     ,	Te_n_entr_cdb_AVG_3m
# MAGIC     ,	Te_n_disp_cdb_AVG_3m
# MAGIC     ,	Te_n_disp_agf_SUM_3m
# MAGIC     ,	Te_monto_SUM_3m
# MAGIC     ,	Te_monto_disp_agf_SUM_3m
# MAGIC     ,	Te_monto_disp_AVG_3m
# MAGIC     ,	Te_n_entr_otros_AVG_3m
# MAGIC     ,	Te_n_disp_wm_SUM_3m
# MAGIC     ,	Te_n_disp_otros_SUM_3m
# MAGIC     ,	Te_n_entr_wm_AVG_3m
# MAGIC     ,	Te_n_disp_agf_MAX_3m
# MAGIC     ,	Te_monto_disp_wm_MAX_3m
# MAGIC     ,	Te_monto_entr_wm_MAX_3m
# MAGIC     ,	Te_n_disp_otros_AVG_3m
# MAGIC     ,	Te_monto_entr_AVG_3m
# MAGIC     ,	Te_monto_disp_otros_MAX_3m
# MAGIC     ,	Te_monto_disp_MAX_3m
# MAGIC     ,	Te_n_disp_cdb_MAX_3m
# MAGIC     ,	Te_n_disp_wm_MAX_3m
# MAGIC     ,	Te_monto_entr_otros_MAX_3m
# MAGIC     ,	Te_n_entr_otros_AVG_6m
# MAGIC     ,	Te_n_entr_wm_AVG_6m
# MAGIC     ,	Te_monto_entr_MAX_6m
# MAGIC     ,	Te_n_disp_otros_AVG_6m
# MAGIC     ,	Te_monto_disp_cdb_AVG_6m
# MAGIC     ,	Te_monto_entr_wm_AVG_6m
# MAGIC     ,	Te_monto_entr_cdb_AVG_6m
# MAGIC     ,	Te_n_disp_MAX_6m
# MAGIC     ,	Te_n_entr_cdb_MAX_6m
# MAGIC     ,	Te_n_disp_AVG_6m
# MAGIC     ,	Te_n_entr_cdb_AVG_6m
# MAGIC     ,	Te_monto_AVG_6m
# MAGIC     ,	Te_monto_disp_wm_SUM_6m
# MAGIC     ,	Te_monto_disp_cdb_SUM_6m
# MAGIC     ,	Te_monto_disp_otros_SUM_6m
# MAGIC     ,	Te_monto_entr_otros_AVG_6m
# MAGIC     ,	Te_monto_disp_agf_MAX_6m
# MAGIC     ,	Te_n_entr_AVG_6m
# MAGIC     ,	Te_monto_disp_otros_AVG_6m
# MAGIC     ,	Te_n_entr_MAX_6m
# MAGIC     ,	Te_n_disp_SUM_6m
# MAGIC     ,	Te_n_disp_agf_MAX_6m
# MAGIC     ,	Te_monto_disp_AVG_6m
# MAGIC     ,	Te_monto_disp_otros_MAX_6m
# MAGIC     ,	Te_monto_disp_wm_MAX_6m
# MAGIC     ,	Te_n_disp_cdb_MAX_6m
# MAGIC     ,	Te_monto_disp_MAX_6m
# MAGIC     ,	Te_n_disp_otros_SUM_6m
# MAGIC     ,	Te_n_entr_otros_MAX_6m
# MAGIC     ,	Te_n_disp_wm_MAX_6m
# MAGIC     ,	Te_monto_MAX_6m
# MAGIC     ,	Te_n_disp_otros_MAX_6m
# MAGIC     ,	Te_n_entr_wm_MAX_6m
# MAGIC     ,	Te_monto_entr_otros_MAX_6m
# MAGIC     ,	Te_monto_disp_agf_AVG_6m
# MAGIC     ,	Te_n_disp_wm_SUM_6m
# MAGIC     ,	Te_monto_entr_cdb_MAX_6m
# MAGIC     ,	Te_monto_SUM_6m
# MAGIC     ,	Te_n_entr_agf_AVG_6m
# MAGIC     ,	Te_n_disp_agf_SUM_6m
# MAGIC     ,	Te_n_disp_cdb_SUM_6m
# MAGIC     ,	Te_n_disp_agf_AVG_6m
# MAGIC     ,	Te_n_entr_agf_MAX_6m
# MAGIC     ,	Te_n_disp_cdb_AVG_6m
# MAGIC     ,	Te_n_disp_wm_AVG_6m
# MAGIC     ,	Te_monto_disp_agf_SUM_6m
# MAGIC     ,	Te_monto_entr_agf_MAX_6m
# MAGIC     ,	Te_monto_disp_wm_AVG_6m
# MAGIC     ,	Te_monto_entr_wm_MAX_6m
# MAGIC     ,	Te_monto_disp_cdb_MAX_6m
# MAGIC     ,	Te_monto_entr_agf_AVG_6m
# MAGIC     ,	Te_monto_entr_AVG_6m
# MAGIC     ,	Te_n_disp_AVG_12m
# MAGIC     ,	Te_monto_disp_otros_SUM_12m
# MAGIC     ,	Te_monto_disp_wm_SUM_12m
# MAGIC     ,	Te_monto_disp_cdb_AVG_12m
# MAGIC     ,	Te_monto_entr_wm_AVG_12m
# MAGIC     ,	Te_monto_entr_cdb_MAX_12m
# MAGIC     ,	Te_n_disp_agf_AVG_12m
# MAGIC     ,	Te_n_entr_wm_MAX_12m
# MAGIC     ,	Te_n_entr_MAX_12m
# MAGIC     ,	Te_monto_entr_wm_MAX_12m
# MAGIC     ,	Te_monto_disp_agf_MAX_12m
# MAGIC     ,	Te_monto_disp_otros_AVG_12m
# MAGIC     ,	Te_monto_entr_AVG_12m
# MAGIC     ,	Te_monto_AVG_12m
# MAGIC     ,	Te_n_entr_agf_AVG_12m
# MAGIC     ,	Te_n_entr_AVG_12m
# MAGIC     ,	Te_monto_entr_cdb_AVG_12m
# MAGIC     ,	Te_n_disp_SUM_12m
# MAGIC     ,	Te_n_disp_cdb_SUM_12m
# MAGIC     ,	Te_n_entr_otros_MAX_12m
# MAGIC     ,	Te_monto_disp_wm_MAX_12m
# MAGIC     ,	Te_n_disp_otros_MAX_12m
# MAGIC     ,	Te_n_entr_otros_AVG_12m
# MAGIC     ,	Te_n_entr_cdb_AVG_12m
# MAGIC     ,	Te_n_disp_MAX_12m
# MAGIC     ,	Te_monto_entr_agf_AVG_12m
# MAGIC     ,	Te_n_disp_agf_MAX_12m
# MAGIC     ,	Te_monto_disp_agf_SUM_12m
# MAGIC     ,	Te_monto_disp_cdb_SUM_12m
# MAGIC     ,	Te_monto_entr_MAX_12m
# MAGIC     ,	Te_n_disp_cdb_MAX_12m
# MAGIC     ,	Te_monto_entr_otros_MAX_12m
# MAGIC     ,	Te_n_disp_otros_SUM_12m
# MAGIC     ,	Te_monto_disp_wm_AVG_12m
# MAGIC     ,	Te_monto_entr_agf_MAX_12m
# MAGIC     ,	Te_n_entr_cdb_MAX_12m
# MAGIC     ,	Te_monto_disp_agf_AVG_12m
# MAGIC     ,	Te_n_disp_agf_SUM_12m
# MAGIC     ,	Te_n_disp_wm_AVG_12m
# MAGIC     ,	Te_monto_disp_otros_MAX_12m
# MAGIC     ,	Te_n_disp_wm_MAX_12m
# MAGIC     ,	Te_monto_SUM_12m
# MAGIC     ,	Te_monto_MAX_12m
# MAGIC     ,	Te_n_disp_cdb_AVG_12m
# MAGIC     ,	Te_n_entr_wm_AVG_12m
# MAGIC     ,	Te_monto_entr_otros_AVG_12m
# MAGIC     ,	Te_monto_disp_AVG_12m
# MAGIC     ,	Te_n_entr_agf_MAX_12m
# MAGIC     ,	Te_n_disp_wm_SUM_12m
# MAGIC     ,	Te_n_disp_otros_AVG_12m
# MAGIC     ,	Te_monto_disp_MAX_12m
# MAGIC     ,	Te_monto_disp_cdb_MAX_12m
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_FEATURE_STORE AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC     ,	ID_AUM_ESTIMADA
# MAGIC     ,	ID_EVOL_INVER_TOT_3M_6M
# MAGIC     ,	ID_FM_DEPOSITO_EFECTIVO_RENTABILIDAD_360D
# MAGIC     ,	ID_FM_COMPETITIVO_RENTABILIDAD_360D
# MAGIC     ,	ID_FM_GGD_AHORRO_RENTABILIDAD_360D
# MAGIC     ,	ID_FM_COMPETITIVO_RENTABILIDAD_90D
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_INDICADORES AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC ,	Te_Per_Ind_Mono_Cpr
# MAGIC ,	Te_Per_Cant_Cct
# MAGIC ,	Te_Per_Ind_Mono_Inv
# MAGIC ,	Te_Per_Cant_Inv
# MAGIC ,	Te_Per_Ind_Cct
# MAGIC ,	Te_Per_Ind_Mono_Tdc
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_INVERSIONES AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC ,	ID_ANT_ULTIMO_FMU
# MAGIC ,	ID_PROM_SALDO_DAP_12M
# MAGIC ,	ID_FM_COMPETITIVO_RENTABILIDAD_30D
# MAGIC ,	ID_MAX_SALDO_FM_12M
# MAGIC ,	Te_aum_MIN_12m
# MAGIC ,	Te_dap_MAX_12m
# MAGIC ,	Te_dap
# MAGIC ,	Te_dap_MIN_12m
# MAGIC ,	Te_ffmm_MIN_6m
# MAGIC ,	Te_aum_MAX_6m
# MAGIC ,	Te_aum_AVG_6m
# MAGIC ,	Te_dap_MAX_6m
# MAGIC ,	Te_ffmm_MIN_12m
# MAGIC ,	Te_cbd_MAX_3m
# MAGIC ,	Te_aum_MAX_12m
# MAGIC ,	Te_aum_AVG_12m
# MAGIC ,	Te_cbd_MIN_12m
# MAGIC ,	Te_ffmm_MAX_3m
# MAGIC ,	Te_cbd_AVG_12m
# MAGIC ,	Te_dap_AVG_6m
# MAGIC ,	Te_ffmm
# MAGIC ,	Te_dap_MIN_6m
# MAGIC ,	Te_aum
# MAGIC ,	Te_cbd_MAX_6m
# MAGIC ,	Te_dap_MIN_3m
# MAGIC ,	Te_cbd_MIN_6m
# MAGIC ,	Te_aum_MIN_6m
# MAGIC ,	Te_cbd_AVG_3m
# MAGIC ,	TE_evol_aum_6m_3m
# MAGIC ,	Te_ffmm_AVG_6m
# MAGIC ,	Te_ffmm_AVG_3m
# MAGIC ,	Te_ffmm_MIN_3m
# MAGIC ,	Te_dap_AVG_12m
# MAGIC ,	Te_dap_MAX_3m
# MAGIC ,	Te_cbd_MAX_12m
# MAGIC ,	Te_ffmm_AVG_12m
# MAGIC ,	Te_ffmm_MAX_6m
# MAGIC ,	Te_dap_AVG_3m
# MAGIC ,	Te_ffmm_MAX_12m
# MAGIC ,	Te_aum_AVG_3m
# MAGIC ,	Te_cbd_MIN_3m
# MAGIC ,	Te_aum_MIN_3m
# MAGIC ,	Te_aum_MAX_3m
# MAGIC ,	Te_cbd
# MAGIC ,	Te_cbd_AVG_6m
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_RECENCIA_INVERSIONES AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC ,	Te_dias_desde_ult_resc_rv
# MAGIC ,	Te_dias_desde_primera_resc_rv
# MAGIC ,	Te_dias_desde_ult_inv_rv
# MAGIC ,	Te_dias_desde_primera_inv_rv
# MAGIC ,	Te_dias_desde_ult_inv_fm
# MAGIC ,	Te_dias_desde_primera_inv_fm
# MAGIC ,	Te_dias_desde_ult_resc_fm
# MAGIC ,	Te_dias_desde_primera_resc_fm
# MAGIC ,	Te_dias_desde_ult_resc_dap
# MAGIC ,	Te_dias_desde_primera_resc_dap
# MAGIC ,	Te_dias_desde_ult_inv_dap
# MAGIC ,	Te_dias_desde_primera_inv_dap
# MAGIC ,	Te_dias_desde_ult_inv
# MAGIC ,	Te_dias_desde_primera_inv
# MAGIC ,	Te_dias_desde_primera_resc
# MAGIC ,	Te_dias_desde_ult_resc
# MAGIC ,	ID_ANT_INVERSIONES
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_RELACIONADOS AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC ,	Te_n_soc_socio
# MAGIC ,	Te_n_soc_total
# MAGIC ,	Te_n_fam_hijos
# MAGIC ,	Te_n_fam_relacionados
# MAGIC ,	Te_n_fam_nuclear
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_DIM_MERCADOS AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC     ,	ECH_Open
# MAGIC     ,	ACWI_Open
# MAGIC     ,	SPY_Open
# MAGIC     ,	EEM_Open
# MAGIC     ,	ILF_Open
# MAGIC     ,	EMB_Open
# MAGIC     ,	CEMB_Open
# MAGIC     ,	LEMB_Open
# MAGIC     ,	USDCLP_X_Open
# MAGIC     ,	`^TNX_Open` 
# MAGIC     ,	`^VIX_Open`
# MAGIC     ,	HG_F_Open
# MAGIC     ,	`BTC-USD_Open`
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS features
# MAGIC )

# COMMAND ----------

# MAGIC %md
# MAGIC ##II. Tablón Final de Features

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_FEATURES_MODELO AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_po
# MAGIC     , Te_periodo_ref_po
# MAGIC     , Te_inv_disp
# MAGIC   ,	Te_n_bbrr_otros_MAX_12m
# MAGIC   ,	Te_n_bbrr_AVG_12m
# MAGIC   ,	Te_n_vehi_AVG_12m
# MAGIC   ,	Te_monto_bbrr_otros_AVG_12m
# MAGIC   ,	Te_monto_bbrr_com_MAX_12m
# MAGIC   ,	Te_monto_bbrr_part_AVG_12m
# MAGIC   ,	Te_monto_bbrr_MAX_12m
# MAGIC   ,	Te_monto_bbrr_part_MAX_12m
# MAGIC   ,	Te_n_bbrr_MAX_12m
# MAGIC   ,	Te_monto_bbrr_com_AVG_12m
# MAGIC   ,	Te_n_bbrr_com_MAX_12m
# MAGIC   ,	Te_n_vehi_MAX_12m
# MAGIC   ,	Te_monto_vehi_MAX_12m
# MAGIC   ,	Te_n_bbrr_com_AVG_12m
# MAGIC   ,	Te_monto_vehi_AVG_12m
# MAGIC   ,	Te_n_bbrr_otros_AVG_12m
# MAGIC   ,	Te_monto_bbrr_otros_MAX_12m
# MAGIC   ,	Te_monto_bbrr_AVG_12m
# MAGIC   ,	Te_n_bbrr_part_AVG_12m
# MAGIC   ,	Te_n_bbrr_part_MAX_12m
# MAGIC   ,	ID_MAX_SALDO_CCT_12M
# MAGIC   ,	ID_MAX_SALDO_CCT_1M
# MAGIC   ,	ID_MAX_ABONO_CCT_1M
# MAGIC   ,	ID_AVG_SALDO_CCT_1M
# MAGIC   ,	ID_EVOL_INVER_TOT_6M_12M
# MAGIC   ,	Td_r_12m
# MAGIC   ,	Td_r_1m
# MAGIC   ,	Td_r_ytd
# MAGIC   ,	Te_tier_sofisticacion
# MAGIC   ,	Te_num_acreededores
# MAGIC   ,	Td_mora_vencida_60_90d
# MAGIC   ,	Td_mora_castigada_90d
# MAGIC   ,	Td_deuda_SF_ind
# MAGIC   ,	Td_deuda_SF_dir
# MAGIC   ,	Te_monto_linea_sistema
# MAGIC   ,	Td_deuda_SF_dir_AVG_12m
# MAGIC   ,	Td_deuda_SF_ind_MAX_12m
# MAGIC   ,	Td_mora_vencida_60_90d_MAX_12m
# MAGIC   ,	Te_monto_linea_sistema_AVG_12m
# MAGIC   ,	Td_mora_castigada_90d_AVG_12m
# MAGIC   ,	Te_monto_linea_sistema_MAX_12m
# MAGIC   ,	Td_mora_vencida_60_90d_AVG_12m
# MAGIC   ,	Te_num_acreededores_AVG_12m
# MAGIC   ,	Td_mora_castigada_90d_MAX_12m
# MAGIC   ,	Td_deuda_SF_dir_MAX_12m
# MAGIC   ,	Te_num_acreededores_MAX_12m
# MAGIC   ,	Td_deuda_SF_ind_AVG_12m
# MAGIC   ,	Te_monto_AVG_3m
# MAGIC   ,	Te_n_disp_MAX_3m
# MAGIC   ,	Te_n_disp_AVG_3m
# MAGIC   ,	Te_monto_MAX_3m
# MAGIC   ,	Te_n_disp_SUM_3m
# MAGIC   ,	Te_monto_SUM_3m
# MAGIC   ,	Te_monto_disp_AVG_3m
# MAGIC   ,	Te_monto_entr_cdb_AVG_6m
# MAGIC   ,	Te_n_disp_MAX_6m
# MAGIC   ,	Te_n_disp_AVG_6m
# MAGIC   ,	Te_monto_AVG_6m
# MAGIC   ,	Te_n_disp_SUM_6m
# MAGIC   ,	Te_monto_disp_MAX_6m
# MAGIC   ,	Te_monto_MAX_6m
# MAGIC   ,	Te_monto_SUM_6m
# MAGIC   ,	Te_n_disp_AVG_12m
# MAGIC   ,	Te_n_entr_MAX_12m
# MAGIC   ,	Te_n_disp_SUM_12m
# MAGIC   ,	Te_n_disp_MAX_12m
# MAGIC   ,	Te_monto_SUM_12m
# MAGIC   ,	Te_monto_MAX_12m
# MAGIC   ,	Te_monto_disp_MAX_12m
# MAGIC   ,	ID_AUM_ESTIMADA
# MAGIC   ,	ID_EVOL_INVER_TOT_3M_6M
# MAGIC   ,	Te_dap
# MAGIC   ,	Te_cbd_MAX_3m
# MAGIC   ,	Te_ffmm_MAX_3m
# MAGIC   ,	Te_ffmm
# MAGIC   ,	Te_dap_MIN_3m
# MAGIC   ,	Te_cbd_AVG_3m
# MAGIC   ,	TE_evol_aum_6m_3m
# MAGIC   ,	Te_ffmm_AVG_3m
# MAGIC   ,	Te_ffmm_MIN_3m
# MAGIC   ,	Te_dap_MAX_3m
# MAGIC   ,	Te_dap_AVG_3m
# MAGIC   ,	Te_ffmm_MAX_12m
# MAGIC   ,	Te_aum_AVG_3m
# MAGIC   ,	Te_cbd_MIN_3m
# MAGIC   ,	Te_aum_MIN_3m
# MAGIC   ,	Te_aum_MAX_3m
# MAGIC   ,	Te_cbd
# MAGIC   ,	Te_dias_desde_ult_inv_fm
# MAGIC   ,	Te_dias_desde_primera_inv_fm
# MAGIC   ,	Te_dias_desde_ult_resc_dap
# MAGIC   ,	Te_dias_desde_ult_inv
# MAGIC   ,	Te_dias_desde_primera_inv
# MAGIC   ,	Te_dias_desde_primera_resc
# MAGIC   ,	Te_dias_desde_ult_resc
# MAGIC   ,	ID_ANT_INVERSIONES
# MAGIC   ,	ECH_Open
# MAGIC   ,	ACWI_Open
# MAGIC   ,	EEM_Open
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_FEATURES_MODELO