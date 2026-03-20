# Databricks notebook source
# MAGIC %md
# MAGIC # LightGBM Classifier training
# MAGIC - This is an auto-generated notebook.
# MAGIC - To reproduce these results, attach this notebook to a cluster with runtime version **13.3.x-cpu-ml-scala2.12**, and rerun it.
# MAGIC - Compare trials in the [MLflow experiment](#mlflow/experiments/2050298146660809).
# MAGIC - Clone this notebook into your project folder by selecting **File > Clone** in the notebook toolbar.

# COMMAND ----------

import mlflow
import databricks.automl_runtime

target_col = "Te_inv_disp"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Data
# MAGIC > **NOTE:** The dataset loaded below is a sample of the original dataset. Try to run AutoML with a cluster with memory-optimized instance types to increase the sample size.
# MAGIC Stratified sampling using pyspark's [sampleBy](https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.sql.DataFrameStatFunctions.sampleBy.html)
# MAGIC method is used to ensure that the distribution of the target column is retained.
# MAGIC <br/>
# MAGIC > Rows were sampled with a sampling fraction of **0.01039535442883872**

# COMMAND ----------

import mlflow
import os
import uuid
import shutil
import pandas as pd

# Create temp directory to download input data from MLflow
input_temp_dir = os.path.join(os.environ["SPARK_LOCAL_DIRS"], "tmp", str(uuid.uuid4())[:8])
os.makedirs(input_temp_dir)


# Download the artifact and read it into a pandas DataFrame
input_data_path = mlflow.artifacts.download_artifacts(run_id="456b1b6192f64e38bf67d26d154858ab", artifact_path="data", dst_path=input_temp_dir)

df_loaded = pd.read_parquet(os.path.join(input_data_path, "training_data"))
# Delete the temp data
shutil.rmtree(input_temp_dir)

# Preview data
df_loaded.head(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Select supported columns
# MAGIC Select only the columns that are supported. This allows us to train a model that can predict on a dataset that has extra columns that are not used in training.
# MAGIC `["n_Firma_Mandato", "n_simulacion_DAP", "INV_MIN_SALDO_DAP_RESCATE_12M", "RECENCY_COTIZACION", "n_click_sitio_inv", "n_simulacion_FFMM_3M", "n_propuesta_inv_6M", "n_Firma_Mandato_3M", "RATIO_NUM_COT_1M_12M", "SUC_A_VEH", "n_intencion_mail_inv_6M", "INV_MIN_SALDO_FM_T5_12M", "NUM_COT_3M_6M", "n_propuesta_inv_3M", "tipo_banca", "F_Soap", "n_simulacion_FFMM", "n_intencion_mail_inv", "NUM_COT_3M", "NUM_COT_1M", "mor_vcd_cas_act", "EVOL_NUM_COTIZ_3M_6M", "NUM_COT_12M", "RATIO_PAGO_PAC_SER_PRINC_1M_6M", "n_propuesta_inv", "RATIO_MTO_CARGO_VOL_CCT_1M_6M", "n_click_sitio_inv_3M", "n_simulacion_FFMM_6M", "n_intencion_mail_inv_3M", "n_simulacion_DAP_6M", "RATIO_MTO_CARGO_CTAS_CCT_1M_6M", "IND_COT_1M", "INV_MIN_SALDO_DAP_RESCATE_6M", "n_simulacion_DAP_3M", "SUC_A_BR", "recencia_cierre_fmu", "n_click_sitio_inv_6M", "n_Firma_Mandato_6M", "INV_MIN_SALDO_DAP_RESCATE_3M", "SUC_A_AAD"]` are dropped in the pipelines. See the Alerts tab of the AutoML Experiment page for details on why these columns are dropped.

# COMMAND ----------

from databricks.automl_runtime.sklearn.column_selector import ColumnSelector
supported_cols = ["fm_gran_valor_rentabilidad_30d", "porc_gasto_isapre_12m", "NUM_AVG_AVANCES_6M", "MAX_CARGO_CCT_3M", "porc_trx_compras_12m", "ult_DeuLC_vs_cupo", "INV_PROM_SALDO_DAP_INVERTIDO_12M", "ant_ultimo_hip", "FACT_TC_PAGO_AVG_1M", "AVG_PAGO_CON_6M", "usd_dolar_var_porcentual", "FACT_TC_REV_AVG_3M", "EVOL_NUM_COMPRAS_3M_6M", "AVG_MTO_PAGO_PGD_6M", "CANT_SIMUL_3M", "RATIO_RENT_TOTAL_3M", "EVOL_MTO_TAR_3M_6M_PRT", "EVOL_FACT_TC_AVG_3M_6M", "INV_MAX_SALDO_FM_T2_6M", "NUM_INT_WEB_6M", "MTO_AVG_CARGO_CCT_6M", "INT_CMP", "AVG_MTO_3M_PISTA", "din_auto_rubroPAC", "exito_camp_tar", "antiguedad_eje_gic", "MTO_MAX_COMPRAS_NAC_3M", "RATIO_num_acreed_sbif_1M_6M", "AVG_SAL_CRE_HIP_1M", "MAX_SALDO_LEM_12M", "INV_PROM_SALDO_DAP_6M", "vd_rubro21_viajes", "MAX_CARGO_CCT_1M", "INV_MAX_SALDO_FM_TNULL_12M", "NUM_AVG_AVANCES_3M", "RATIO_SAUTO_TOTAL_12M", "med3mant_cupo_nac_lc", "EVOL_num_acreed_sbif_6M_12M", "ticket_prom_moda", "fm_ggd20_rentabilidad_90d", "MTO_AVG_ABONO_INV_CCT_1M", "fm_eficiente_rentabilidad_30d", "MtoUltMes_SimCon", "recencia_cierre_lc", "porc_trx_viajes_12m", "NRO_AUTOS_USADO", "AVG_MTO_3M_EST", "din_fuga_prof", "CANT_BANCOS", "n_simulacion_acciones_6M", "MTO_AVG_ABONO_CCT_1M", "estimacion_Renta_TOT", "fm_competitivo_rentabilidad_30d", "MAX_SALDO_LC_12M", "RATIO_PISTA_TOTAL_12M", "EVOL_cupo_nac_tc_6M_12M", "porc_gasto_otros_12m", "num_Compras_rubroauto", "RATIO_MOTORA_TOTAL_12M", "MAX_NUM_AVANCES_12M", "cupolc_vs_renta", "din_fuera_ComPAC", "INV_MAX_SALDO_FM_T7_6M", "din_auto_comuna", "sum6m_consumo", "ult_SOW_cupo", "RATIO_NUM_AVANCES_1M_6M", "IND_GASTA_SDAD_12M", "recencia_cierre_hip", "INV_MAX_SALDO_ACC_RESCATE_3M", "IND_PREPAGOS_PARCIAL_6M", "fm_ggd_ahorro_rentabilidad_90d", "NumUlt6Mes_SimConWeb", "INV_PROP_ACC_CARTERA", "max_12m_deuda_con_sbif", "ult_deuda_mor_sbif", "RATIO_PAGO_SER_PRINC_1M_6M", "din_cons_Int", "est_civil", "NUM_MAX_COMPRAS_NAC_12M", "AVG_PAGO_PAC_SER_PRINC_1M", "porc_gasto_combustible_12m", "INV_PROM_SALDO_FM_T7_6M", "MAX_SALDO_INT_12M", "max_12m_deuda_hip_sbif", "INV_MAX_SALDO_FM_INVERTIDO_12M", "ind_seg_multipro", "EVOL_MTO_CARGO_VOL_CCT_6M_12M", "EVOL_AVG_SALDO_REV_6M_12M", "CANT_SIMUL_12M", "NRO_AUTOS", "n_simulacion_acciones", "RATIO_PAGO_FACT_TC_1M", "ES_EMPRESARIO_BCI", "INV_MAX_SALDO_FM_T4_3M", "AVG_PAGO_CRE_3M", "PETROLEO_VAR_PORCENTUAL", "var_tasa_media_dap_30d", "INV_MIN_SALDO_FM_TNULL_12M", "med3m_deuda_mcv_sbif", "vd_rubro21_deporte", "INV_MAX_SALDO_FM_RESCATE_3M", "ant_ultima_cct", "AVG_PAGO_CRE_3M_6M", "ult_sald_mes_previo", "ant_ultima_lem", "fm_estrategia_uf_rentabilidad_30d", "din_auto_Transf", "EVOL_MTO_TAR_3M_6M", "din_cons_niv_educ", "dias_ult_cierre_reclamo", "INV_PROM_SALDO_FM_TNULL_12M", "RATIO_MTO_CARGO_CCT_1M_6M", "ANT_AUTO_NEW", "INV_MIN_SALDO_FM_T6_12M", "INV_MAX_SALDO_ACC_12M", "AVG_SALDO_CCT_3M_6M", "IND_GASTA_SAUTO_12M", "RATIO_CUO_DEUDA_TC_1M", "cupo_nac_disponible_var_extra", "max_12m_marg_tdc_bci", "din_auto_prof", "proximo_vencimiento_cons", "EVOL_AVG_SALDO_NAC_6M_12M", "IND_GASTA_ESC_12M", "EVOL_MTO_ABONO_REM_CCT_6M_12M", "EVOL_PAGO_PEL_3M_6M", "vd_rubro11_viajes", "RATIO_OTRO_TOTAL_3M", "INV_PROM_SALDO_DAP_RESCATE_3M", "INV_PROM_SALDO_FM_INVERTIDO_6M", "MTO_AVG_CARGO_VOL_CCT_6M", "MTO_AVG_CARGO_VOL_CCT_1M", "AVG_MTO_3M_SDAD", "INV_MAX_SALDO_FM_T2_12M", "ult_deuda_mcv_sbif", "FACT_TC_REV_MAX_12M", "MONTO_TC_MES_ANT", "max_12m_marg_con_bci", "med3m_num_acreed_sbif", "EVOL_num_acreed_sbif_3M_6M", "AVG_PAGO_HIP_1M", "NumUlt6Mes_SimConErr", "max_monto_cons", "max_12m_disp_con_bci", "ult_SOW_con", "MTO_TRANSF_6M", "FACT_TC_REV_AVG_1M", "fm_express_rentabilidad_90d", "INV_MAX_SALDO_FM_T8_12M", "RENTABILIDAD_FFMM_PONDERADO_30D", "INV_MAX_SALDO_FM_TNULL_6M", "vd_codcom2_gourmet", "EVOL_AVG_SALDO_NAC_3M_6M", "IND_OTRO", "IND_GASTA_OPT_12M", "vd_codcom2_deporte", "INV_MAX_SALDO_FM_APV_6M", "vd_rubro21_gourmet", "monto_PAG_autopistas", "RATIO_COM_TOTAL_12M", "INT_PRE_APROB", "max_12m_aumento_acre_cupo", "antiguedad_ultima_tc", "INV_PROP_FM_T2T8_CARTERA", "MTO_MAX_AVANCES_CUOTAS_12M", "ind_com", "MAX_SALDO_SBGNP_3M", "med6m_SOW_hip", "sum24m_aumento_cupo1", "INV_MAX_SALDO_FM_T1_6M", "EVOL_SOW_con_6M_12M", "INV_PROM_SALDO_TOTAL_3M", "din_auto_Int", "IND_GASTA_PISTA_12M", "fm_express_rentabilidad_360d", "INV_PROM_SALDO_FM_T6_12M", "TIENE_OFERTA_RIESGO_MEST_ANT", "INV_MIN_SALDO_FM_T8_6M", "porc_gasto_cultura_12m", "Cupo_LC_SISTEMA", "RATIO_EST_TOTAL_12M", "RATIO_ESC_TOTAL_12M", "RATIO_PAGO_PAC_1M_6M", "NUM_INT_WEB_1M", "SUM_AVALUO", "INV_PROM_SALDO_DAP_INVERTIDO_3M", "MAX_SALDO_CUOTAS_1M", "porc_trx_mascotas_12m", "INV_MIN_SALDO_ACC_12M", "INV_PROM_SALDO_ACC_3M", "ant_ultima_lc", "ant_inversiones", "EVOL_deu_con_fuera_sbif_6M_12M", "INV_MIN_SALDO_TOTAL_6M", "RATIO_MAX_SALDO_REV_1M_6M", "AVG_MTO_3M_6M_SGO", "MTO_AVG_ABONO_INV_CCT_6M", "EVOL_SAL_CRE_3M_6M", "proximo_vencimiento_seg", "AVG_MTO_12M_PISTA", "MAX_MTO_PAGO_CTAS_12M", "INV_MAX_SALDO_FM_T7_3M", "recencia_cierre_seg", "INV_PROM_SALDO_FM_T4_3M", "EVOL_AVG_SALDO_REV_3M_6M", "EVOL_MTO_PAGOS_PAT_3M_6M", "INV_PROM_SALDO_FM_RESCATE_3M", "MAX_MTO_ABONO_REM_CCT_3M", "Promedio_Cred_cons_6M", "PROM_3M_MONTO_TC_MES", "ant_ultima_cpr", "din_auto_ComPAC", "porc_gasto_entretencion_12m", "ult_cupo_disp_sbif", "NUM_INT_6M", "MTO_MAX_AVANCES_EFECTIVO_3M", "N_PROP", "max_12m_cupo_nac_lc", "fm_gran_valor_rentabilidad_360d", "banca", "RECENCIA_BLOQUEO", "din_fuga_niv_educ", "ant_primera_lem", "TIENE_OFERTA_RIESGO_3M", "INV_MAX_SALDO_ACC_3M", "ult_deu_hip_fuera_sbif", "num_cuotas_contrato", "med6m_num_acreed_sbif", "din_auto_region", "ind_seg_auto", "Institutions_Registed_Debt_Nbr", "RATIO_PISTA_TOTAL_3M", "INV_PROM_SALDO_FM_T4_12M", "AVG_MTO_PAGOS_PAT_1M", "vd_rubro12_gourmet", "ANT_MaxSeg", "PROM_3M_MONTO_OFERTA_CCA_MES_ANT", "EVOL_deuda_con_sbif_3M_6M", "RATIO_SDAD_TOTAL_3M", "EVOL_SOW_hip_6M_12M", "AVG_MTO_3M_6M_SDAD", "ult_marg_con_bci", "MTO_MAX_AVANCES_EFECTIVO_12M", "INV_PROP_FM_CARTERA", "cargoCCT_sbif_vs_renta", "EVOL_NUM_INT_WEB_6M_12M", "fm_dolar_cash_rentabilidad_360d", "nivel_educ", "IND_GASTA_RENT_12M", "AVG_SALDO_REVOLVING_3M", "med3m_deuda_con_sbif", "INV_PROM_SALDO_FM_APV_6M", "recencia_pago_convenio", "AVG_SALDO_REVOLVING_6M", "AVG_MTO_3M_COM", "MAX_SALDO_LEM_6M", "trx_mdp_12m", "PROM_6M_MONTO_OFERTA_CCA_MES_ANT", "MTO_AVG_COMPRAS_6M_NBA", "fm_ggd_ahorro_rentabilidad_360d", "med3m_cupo_nac_lem", "MTO_AVG_COMPRAS_NAC_3M", "ant_ultimo_com", "ES_SOC_INV_BCI", "fm_dolar_cash_rentabilidad_90d", "fm_competitivo_rentabilidad_90d", "INV_MIN_SALDO_ACC_INVERTIDO_3M", "edad_hijo_mayor", "EVOL_deuda_hip_sbif_6M_12M", "RATIO_OPT_TOTAL_3M", "ind_seg_cesantia", "AVG_MTO_3M_6M_OTRO", "CANT_INT", "MAX_SALDO_LC_6M", "INV_MIN_SALDO_FM_T1_3M", "INV_MAX_SALDO_FM_INVERTIDO_6M", "INV_MIN_SALDO_FM_TNULL_3M", "INV_MAX_SALDO_DAP_INVERTIDO_12M", "INT_EMAIL", "RATIO_PRT_TOTAL_3M", "ANT_MinSeg", "porc_trx_ferreteriayconstruccion_12m", "INV_MIN_SALDO_ACC_RESCATE_3M", "ult_ENDEUD_SBIF", "cupo_sbif_vs_renta", "MAX_ABONO_CCT_1M", "med3m_cupo_disp_sbif", "MTO_TRANSF_A_SEG_6M", "porc_trx_farmacias_12m", "din_fuga_tdtc", "INV_PROM_SALDO_FM_12M", "NUM_AVG_ABONO_CCT_3M", "RATIO_SDAD_TOTAL_12M", "INV_PROM_SALDO_DAP_RESCATE_6M", "max_12m_disp_tdc_bci", "vd_profesion_moda", "n_reclamos_6m", "AVG_MTO_SIMUL_12M", "AVG_CAMPANIAS_TC_EJECUTIVO_1M", "MAX_SAL_CRE_HIP_12M", "INV_MIN_SALDO_FM_RESCATE_12M", "din_auto_suc", "INV_MAX_SALDO_FM_TNULL_3M", "ind_cons", "max_tasa_interes_cons", "ant_primer_hip", "INV_MIN_SALDO_FM_6M", "vd_comuna_deporte", "FACT_TC_CUO_MAX_12M", "RATIO_NUM_COMPRAS_1M_6M", "porc_gasto_mascotas_12m", "vd_profesion_viajes", "RATIO_OPT_TOTAL_12M", "EVOL_MTO_ABONO_CCT_3M_6M", "INV_MIN_SALDO_FM_T7_3M", "fm_ggd20_rentabilidad_30d", "ult_num_acreed_sbif", "EVOL_MTO_TAR_3M_6M_SAUTO", "evol_prom_TC_3M", "EVOL_NUM_INT_6M_12M", "EVOL_SAL_CRE_CON_6M_12M", "EVOL_MTO_TAR_3M_6M_OTRO", "RATIO_NUM_INT_1M_6M", "INV_PROM_SALDO_FM_RESCATE_12M", "CANT_HIP", "max24m_aumento_cupo", "EVOL_NUM_ABONO_CCT_6M_12M", "AVG_PAGO_CON_1M", "max_12m_marg_ldc_bci", "INV_PROM_SALDO_TOTAL_6M", "AVG_MTO_SIMUL_6M", "MTO_AVG_CARGO_CTAS_CCT_6M", "MAX_MTO_PAGO_PEL_12M", "INV_MAX_SALDO_FM_T5_6M", "NUM_AVG_COMPRAS_NAC_1M", "fm_deposito_efectivo_rentabilidad_360d", "porc_trx_isapre_12m", "EVOL_NUM_CARGO_CCT_3M_6M", "monto_PAG_munipalidad", "EVOL_SALDO_LC_3M_6M", "porc_gasto_servicios_12m", "TOTAL_OFERTA_RIESGO_MEST_ANT", "RATIO_PAGO_FACT_TC_6M", "porc_trx_deporte_12m", "ult_cup_lin_fuera_sbif", "INV_PROM_SALDO_ACC_INVERTIDO_3M", "ult_cupo_nac_lem", "fm_express_rentabilidad_30d", "aval_BR_MM", "INV_MIN_SALDO_FM_INVERTIDO_12M", "aum_estimada", "IND_GASTA_SLD_12M", "fm_gran_valor_rentabilidad_90d", "proximo_vencimiento_segauto", "ant_ultimo_dap", "MTO_AVG_CARGO_CCT_1M", "AVG_MTO_PAGOS_PAT_3M_6M", "din_fuga_eje", "vd_rubro11_gourmet", "Num_anticipos_6_meses", "max_12m_num_acreed_sbif", "MAX_MTO_PAGO_PAC_12M", "INV_MIN_SALDO_TOTAL_12M", "MTO_AVG_ABONO_CCT_3M", "capital_total_dap", "PROP", "INV_MAX_SALDO_TOTAL_6M", "AVG_MTO_12M", "MAX_SALDO_SBGNP_1M", "INV_PROM_SALDO_FM_3M", "vd_rubro11_salud", "din_fuera_eje", "EVOL_MTO_CARGO_VOL_CCT_3M_6M", "NUM_AVG_AVANCES_1M", "EVOL_MTO_TAR_3M_6M_COM", "EVOL_PAGO_PGD_3M_6M", "Ipsa_var_porcentual", "MAX_MTO_PAGO_PGD_12M", "renta_interna", "INV_PROM_SALDO_FM_T8_3M", "MAX_SAL_CRE_12M", "INV_PROM_SALDO_FM_APV_3M", "din_cons_rubroPAC", "INV_MIN_SALDO_TOTAL_3M", "AVG_SAL_CRE_3M", "RATIO_PAGO_CRE_HIP_1M_6M", "INV_PROM_SALDO_ACC_INVERTIDO_12M", "med6m_cup_lin_fuera_sbif", "ind_cont_consumo_fuera", "SUM_NUM_PROTESTO_6M", "INV_MAX_SALDO_DAP_3M", "maxsaldo12_renta", "fm_eficiente_rentabilidad_360d", "INT_CLICK_WEB", "INV_MIN_SALDO_FM_T4_12M", "med6m_marg_glob_bci", "TIENE_OFERTA_RIESGO_6M", "INV_MIN_SALDO_ACC_INVERTIDO_6M", "AVG_SAL_CRE_CON_1M", "RATIO_PAGO_CTAS_1M_6M", "EVOL_NUM_COMPRAS_NAC_6M_12M_NBA", "EVOL_MTO_TAR_3M_6M_RENT", "porc_gasto_moda_12m", "AVG_MTO_3M_6M_PISTA", "AVG_MTO_3M_6M_RENT", "comuna", "INV_MIN_SALDO_FM_T5_6M", "INV_PROM_SALDO_FM_TNULL_3M", "INV_PROM_SALDO_FM_APV_12M", "INV_MAX_SALDO_DAP_RESCATE_12M", "INV_MAX_SALDO_FM_RESCATE_12M", "INV_MIN_SALDO_DAP_12M", "PROM_3M_MONTO_OFERTA_LD_MES_ANT", "ind_seg_accid", "n_acepta_campana", "din_fuera_niv_educ", "EVOL_deuda_hip_sbif_3M_6M", "MtoUlt3Mes_SimConWeb", "MaxAnoFab_VM", "INV_MIN_SALDO_ACC_3M", "RATIO_PRT_TOTAL_12M", "NUM_AVG_INT_TC_PAGOS_6M", "AVG_SALDO_LC_6M", "porc_trx_moda_12m", "MTO_TRANSF_SI_MISMO_6M", "RATIO_inver_tot_1M_6M", "INV_PROM_SALDO_FM_INVERTIDO_12M", "MTO_MAX_COMPRAS_NAC_12M", "INV_PROM_SALDO_ACC_RESCATE_3M", "NUM_MAX_COMPRAS_NAC_3M", "AVG_MTO_12M_SAUTO", "RENTABILIDAD_FFMM_PONDERADO_90D", "AVG_MTO_3M_MOTORA", "max_12m_inver_tot", "EVOL_deuda_con_sbif_6M_12M", "ticket_prom_deporte", "INV_MAX_SALDO_TOTAL_3M", "ticket_prom_gourmet", "NUM_MAX_COMPRAS_12M_NBA", "FACT_TC_DEU_NAC_AVG_6M", "RATIO_SAL_CRE_CON_1M_6M", "MONTO_HIP", "med6m_cupo_nac_tc", "porc_trx_transporte_12m", "RATIO_SAL_CRE_1M_6M", "EVOL_MTO_TAR_3M_6M_PISTA", "max_12m_cupo_nac_tc", "EVOL_PAGO_PAC_3M_6M", "INV_MIN_SALDO_FM_3M", "IND_GASTA_EST_12M", "PROM_3M_TOTAL_OFERTA_RIESGO", "INV_PROM_SALDO_DAP_3M", "INV_MAX_SALDO_FM_T5_3M", "max_12m_deu_com_bci_sbif", "med6m_marg_con_bci", "sum12m_aumento_cupo", "vd_rubro22_deporte", "INV_MIN_SALDO_FM_T3_3M", "INV_MIN_SALDO_FM_T3_6M", "recencia_cierre_lem", "AVG_SALDO_CCT_1M", "ant_primer_dap", "MTO_MAX_AVANCES_EFECTIVO_1M", "fm_deposito_efectivo_rentabilidad_30d", "INV_PROM_SALDO_FM_T2_3M", "PROM_MONT_TRANSF_INV_12M", "RATIO_MTO_COMPRAS_1M_6M_NBA", "porc_gasto_salud_12m", "EVOL_NUM_COMPRAS_6M_12M", "EVOL_SAL_CRE_HIP_3M_6M", "med6m_deuda_con_sbif", "porc_trx_educacion_12m", "din_cons_suc", "INV_MAX_SALDO_FM_T6_12M", "PROM_6M_MONTO_OFERTA_LD_MES_ANT", "din_fuera_tdtc", "ind_cons_VcdCast", "OFERTACCACHIPUF", "din_fuga_comuna", "INV_MIN_SALDO_DAP_INVERTIDO_3M", "EVOL_MTO_CARGO_CCT_3M_6M", "INV_MAX_SALDO_TOTAL_12M", "ind_tc_no_bloq_mor", "porc_trx_restaurantes_12m", "RATIO_NUM_ABONO_CCT_1M_6M", "CANT_SIMUL_0M", "ant_primer_fmu", "MAX_SAL_CRE_CON_12M", "Tasa_FED_Porcentual", "ind_cpr", "CATEGORIA_INVERSION", "MTO_AVG_COMPRAS_NAC_6M", "vd_profesion_deporte", "FACT_TC_CUO_AVG_6M", "din_fuera_region", "INV_MIN_SALDO_FM_12M", "AVG_SALDO_LEM_1M", "din_fuera_Int", "ind_seg_hogar", "vd_codcom2_viajes", "INV_MIN_SALDO_DAP_3M", "med6m_conscupo_sbif", "INV_MAX_SALDO_ACC_INVERTIDO_3M", "MTO_TRANSF_A_SEG_1M", "deuda_con_sbif_vs_renta", "Promedio_uso_TC_6M", "EVOL_NUM_INT_WEB_3M_6M", "vd_codcom1_gourmet", "ind_lc", "EVOL_MTO_TAR_3M_6M_SGO", "renta", "INV_MIN_SALDO_FM_RESCATE_3M", "ind_cred_vig", "MTO_AVG_ABONO_REM_CCT_1M", "RATIO_PAGO_PEL_1M_6M", "recencia_cierre_tc", "OFERTANUEVOCHIPUF", "vd_comuna_gourmet", "AVG_SALDO_NAC_1M", "num_prod_tot", "NUM_AVG_TX_TC_3M_NBA", "AVG_SALDO_CCT_3M", "MtoUlt6Mes_SimConWeb", "ES_EMPRESARIO_BASE_FUERA", "fm_eficiente_rentabilidad_90d", "EVOL_deu_hip_fuera_sbif_6M_12M", "INV_MAX_SALDO_DAP_12M", "INV_PROM_SALDO_FM_T5_3M", "RATIO_SAL_CRE_HIP_1M_6M", "AVG_MTO_12M_OTRO", "AVG_MTO_PAGO_PEL_1M", "EVOL_NUM_INT_3M_6M", "AVG_MTO_12M_SDAD", "vd_codcom1_deporte", "INV_MIN_SALDO_FM_T5_3M", "porc_trx_otros_12m", "INV_MAX_SALDO_FM_T7_12M", "antiguedad_global", "INV_PROM_SALDO_FM_T5_6M", "EVOL_inver_tot_3M_6M", "max_n_tc_vig_12m", "din_fuga_region", "AVG_SALDO_CCT_6M", "RATIO_EST_TOTAL_3M", "INV_MAX_SALDO_DAP_RESCATE_3M", "INV_MIN_SALDO_DAP_INVERTIDO_12M", "recencia_cierre_cons", "vd_codcom2_salud", "ind12m_aumento_acre_cupo", "din_cons_prof", "din_fuera_Transf", "AVG_SALDO_LC_1M", "MAX_NUM_CARGO_CCT_1M", "porc_trx_automotriz_12m", "med3m_cupo_nac_lc", "INV_MIN_SALDO_FM_T4_3M", "NUM_AVG_CARGO_CCT_6M", "vd_rubro22_viajes", "MIN_MTO_SIMUL_12M", "cupotc_vs_renta", "FACT_TC_AVG_6M", "INV_PROM_SALDO_FM_T3_12M", "din_auto_niv_educ", "CON_SEGURO_EN_RENOV", "MTO_AVG_AVANCES_EFECTIVO_6M", "evento_riesgo", "AVG_MTO_3M_OPT", "EVOL_MTO_CARGO_CTAS_CCT_3M_6M", "EVOL_MTO_ABONO_REM_CCT_3M_6M", "EVOL_cupo_disp_sbif_3M_6M", "INV_PROM_SALDO_ACC_RESCATE_12M", "INV_MAX_SALDO_DAP_RESCATE_6M", "INV_MIN_SALDO_FM_APV_6M", "NUM_MAX_COMPRAS_NAC_12M_NBA", "MAX_SALDO_CUOTAS_12M", "FACT_TC_DEU_NAC_AVG_3M_6M", "ant_primer_cons", "Mortgage_Debt_Amt", "AVG_MTO_PAGO_CTAS_6M", "med3mant_saldo_nac_tc_nba", "AVG_MTO_PAGOS_PAT_6M", "NRO_AUTOS_NEW", "ant_primer_com", "MTO_TRANSF_A_BCI_1M", "MAX_DIAS_TC_BLOQUEADA", "RATIO_FACT_TC_AVG_1M_6M", "MtoUltMes_SimConWeb", "recencia_cierre_com", "med6m_deu_hip_fuera_sbif", "porc_gasto_farmacias_12m", "AVG_MTO_12M_EST", "proximo_vencimiento_dapF", "med6m_deu_con_fuera_sbif", "med3mant_saldo_int_tc_nba", "INV_PROM_SALDO_ACC_RESCATE_6M", "INV_MAX_SALDO_FM_T6_3M", "F_SegOn", "NUM_AVG_CARGO_CCT_3M_6M", "INV_PROM_SALDO_FM_T2_12M", "COUNT_TC", "med6m_deuda_hip_sbif", "NUM_AVG_INT_TC_AVANCE_TOT_3M", "AVG_MTO_12M_OPT", "EVOL_SAL_CRE_HIP_6M_12M", "MAX_SALDO_LEM_1M", "MTO_AVG_ABONO_INV_CCT_3M", "AVG_MTO_3M_PRT", "NUM_AVG_CARGO_CCT_6M_12M", "sum24m_aumento_cupo", "INV_MAX_SALDO_FM_12M", "EVOL_MTO_TAR_3M_6M_SDAD", "din_cons_eje", "vd_rubro21_salud", "INV_MAX_SALDO_ACC_RESCATE_12M", "porc_gasto_restaurantes_12m", "RATIO_AUT_TOTAL_3M", "INV_MIN_SALDO_FM_INVERTIDO_3M", "AVG_MTO_SIMUL_1M", "INV_PROM_SALDO_FM_T8_6M", "Total_bienes_MM", "AVG_MTO_3M_6M_COM", "vd_rubro22_gourmet", "FACT_TC_DEU_NAC_AVG_1M", "EVOL_MTO_CARGO_CTAS_CCT_6M_12M", "ult_inver_tot", "RATIO_MTO_ABONO_CCT_1M_6M", "MAX_SALDO_INT_1M", "AVG_PAGO_SER_PRINC_6M", "med6mant_cupo_nac_lc", "TPM_VAR_PORCENTUAL", "RATIO_deuda_con_sbif_1M_6M", "dif_minmax_conscupo_sbif", "INV_MIN_SALDO_FM_T1_6M", "MAX_SALDO_CCT_12M", "AVG_MTO_3M_ESC", "EVOL_NUM_ABONO_CCT_3M_6M", "AVG_MTO_3M_6M_EST", "MTO_AVG_CARGO_CTAS_CCT_1M", "porc_gasto_casaydecoracion_12m", "INV_MIN_SALDO_ACC_RESCATE_12M", "ult_deuda_con_sbif", "EVOL_SOW_cupo_6M_12M", "SUM_PROP", "IND_TENENCIA_AUTO", "MTO_MAX_AVANCES_CUOTAS_3M", "monto_PAG_seguros", "med6m_inver_tot", "INV_PROM_SALDO_FM_T8_12M", "AVG_SAL_CRE_CON_6M", "porc_gasto_supermercado_12m", "RATIO_AUT_TOTAL_12M", "MTO_AVG_ABONO_REM_CCT_3M", "INV_PROM_SALDO_FM_T3_3M", "AVG_MTO_PAGO_CTAS_1M", "SowLinDisp", "aval_maxBR_MM", "NUM_AVG_COMPRAS_3M_NBA", "n_acepta_campana_6M", "INV_PROM_SALDO_ACC_6M", "SIMUL_WEB", "INV_MAX_SALDO_FM_INVERTIDO_3M", "porc_gasto_ferreteriayconstruccion_12m", "EVOL_MTO_COMPRAS_3M_6M_NBA", "INV_MIN_SALDO_FM_APV_12M", "IND_GASTA_PRT_12M", "INV_MIN_SALDO_FM_INVERTIDO_6M", "INV_MAX_SALDO_FM_T1_3M", "AVG_MTO_PAGO_PAC_6M", "EVOL_MTO_TAR_3M_6M_OPT", "EVOL_MTO_ABONO_CCT_6M_12M", "INV_MIN_SALDO_FM_T4_6M", "IND_GASTA_COM_12M", "MAX_SALDO_REVOLVING_1M", "RENTABILIDAD_FFMM_PONDERADO_360D", "N_TRANSF_INV_12M", "DeuTC_vs_cupo_6M", "RATIO_NUM_CARGO_CCT_1M_6M", "AVG_MTO_PAGO_PEL_6M", "AVG_PAGO_CRE_1M", "porc_gasto_cuidadopersonal_12m", "INV_MAX_SALDO_FM_T1_12M", "IND_PREPAGOS_TOTAL_6M", "AVG_MTO_3M_RENT", "EVOL_FACT_TC_AVG_6M_12M", "RATIO_MTO_COMPRAS_1M_6M", "EVOL_NUM_COMPRAS_6M_12M_NBA", "INV_MIN_SALDO_FM_T6_3M", "Ult36Mes_Leak", "med6m_SOW_cupo", "IND_PREPAGOS_6M", "RATIO_SGO_TOTAL_12M", "din_fuga_Transf", "INV_PROM_SALDO_FM_T1_6M", "edad", "SIMUL_EVE", "EVOL_NUM_COMPRAS_3M_6M_NBA", "prima_total_seg", "AVG_MTO_3M_6M_OPT", "din_auto_eje", "ind_dap", "dias_aper_ult_reclamo", "INV_MAX_SALDO_FM_T4_6M", "med3m_deuda_hip_sbif", "INV_MIN_SALDO_DAP_INVERTIDO_6M", "AVG_MTO_3M_6M_SAUTO", "RATIO_NUM_INT_WEB_1M_6M", "AVG_SALDO_NAC_6M", "RATIO_RENT_TOTAL_12M", "INV_MIN_SALDO_FM_T1_12M", "INV_MAX_SALDO_FM_3M", "ind_cct", "INV_MIN_SALDO_FM_TNULL_6M", "MTO_TRANSF_A_BCI_6M", "INV_PROM_SALDO_FM_T5_12M", "ind_fmu", "porc_gasto_educacion_12m", "INV_PROM_SALDO_FM_T1_3M", "vd_rubro12_moda", "antiguedad_primer_contrato", "vd_rubro22_moda", "FACT_TC_PAGO_AVG_6M", "AVG_MTO_3M_6M", "AVG_SAL_CRE_1M", "vd_codcom1_salud", "exito_camp_cons", "fm_estrategia_uf_rentabilidad_360d", "AVG_MTO_3M_SAUTO", "INV_PROM_SALDO_DAP_12M", "med3m_inver_tot", "MAX_SALDO_NAC_12M", "INV_MAX_SALDO_FM_T8_3M", "porc_trx_casaydecoracion_12m", "uso_cupo_nac_var_extra", "MAX_SALDO_REVOLVING_12M", "vd_rubro12_viajes", "INV_PROM_SALDO_FM_T2_6M", "CANT_D", "porc_trx_cuidadopersonal_12m", "EVOL_cup_lin_fuera_sbif_6M_12M", "INV_MAX_SALDO_FM_APV_3M", "MTO_AVG_ABONO_REM_CCT_6M", "MTO_AVG_COMPRAS_NAC_6M_NBA", "aval_maxBRhab", "INV_MAX_SALDO_ACC_RESCATE_6M", "EVOL_PAGO_SER_PRINC_3M_6M", "INV_PROM_SALDO_FM_T6_6M", "IPC_VAR_PORCENTUAL", "MTO_AVG_ABONO_CCT_6M", "EVOL_MTO_COMPRAS_3M_6M", "ant_ultima_tc", "EVOL_SALDO_LC_6M_12M", "med6m_deuda_mcv_sbif", "ult_deuda_hip_sbif", "FACT_TC_CUO_AVG_6M_12M", "MTO_TRANSF_1M", "INV_PROM_SALDO_FM_RESCATE_6M", "EVOL_ENDEUD_6M_12M", "INV_MIN_SALDO_ACC_RESCATE_6M", "EVOL_SALDO_LEM_3M_6M", "INV_MIN_SALDO_FM_T2_12M", "vd_comuna_salud", "INV_MIN_SALDO_FM_T3_12M", "FACT_TC_REV_AVG_6M", "INV_MIN_SALDO_ACC_INVERTIDO_12M", "porc_gasto_transporte_12m", "deuda_hip_sbif_vs_renta", "NUM_AVG_CARGO_CCT_3M", "fm_estrategia_uf_rentabilidad_90d", "din_fuga_Int", "MAX_MTO_PAGOS_PAT_12M", "sum24m_consumo1", "ant_primera_cpr", "NUM_INT_EJE_6M", "RATIO_MAX_SALDO_NAC_1M_6M", "vd_rubro11_deporte", "INV_MAX_SALDO_DAP_INVERTIDO_3M", "porc_trx_entretencion_12", "ant_primera_cct", "max_12m_marg_glob_bci", "ant_ultimo_fmu", "med6m_cupo_nac_lc", "NUM_AVG_ABONO_CCT_1M", "ant_primera_lc", "ult_cupo_nac_lc", "din_fuga_suc", "porc_gasto_gourmet_12m", "vd_profesion_salud", "EVOL_SALDO_LEM_6M_12M", "AVG_MTO_3M_OTRO", "INV_MIN_SALDO_FM_T7_6M", "MTO_MAX_COMPRAS_12M_NBA", "INV_MAX_SALDO_FM_T3_6M", "med6m_SOW_con", "AVG_MTO_12M_SGO", "INV_MAX_SALDO_ACC_INVERTIDO_12M", "vd_rubro12_deporte", "meses_faltantes_cred", "AVG_SALDO_LEM_6M", "INV_MAX_SALDO_FM_T6_6M", "med6m_cupo_nac_lem", "din_auto_tdtc", "linDispBCI", "sit_laboral", "vinculacion", "NUM_INT_EJE_1M", "AVG_MTO_3M_6M_PRT", "F_SegMP", "NUM_AVG_COMPRAS_NAC_3M", "ult_SOW_hip", "vd_comuna_viajes", "vd_rubro12_salud", "vd_comuna_moda", "ind_lem", "ult_cupo_nac_tc", "INV_PROM_SALDO_FM_TNULL_6M", "RATIO_COM_TOTAL_3M", "vd_rubro21_moda", "MTO_AVG_COMPRAS_3M_NBA", "vd_profesion_gourmet", "fm_de_personas_rentabilidad_90d", "INV_MAX_SALDO_FM_RESCATE_6M", "NUM_AVG_CARGO_CCT_TC_3M", "sum6m_aumento_cupo", "INV_MIN_SALDO_FM_T2_3M", "NUM_AVG_COMPRAS_NAC_6M", "RATIO_SLD_TOTAL_12M", "ult_deu_con_fuera_sbif", "din_cons_region", "MONTO_OFERTA_LD_MES_ANT", "porc_trx_salud_12m", "med6M_ENDEUD_SBIF", "INV_PROM_SALDO_FM_T1_12M", "edad_hijo_menor", "ant_primer_seg", "porc_trx_servicios_12m", "recencia_cierre_cct", "RATIO_MTO_PAGOS_PAT_1M_6M", "MAX_SALDO_CCT_1M", "vd_codcom1_viajes", "RATIO_deuda_hip_sbif_1M_6M", "EVOL_MTO_TAR_3M_6M_ESC", "NUM_AVG_CARGO_CCT_1M", "MTO_AVG_COMPRAS_NAC_1M", "fm_de_personas_rentabilidad_30d", "porc_trx_alimentacion_12m", "RATIO_MOTORA_TOTAL_3M", "EVOL_MTO_TAR_3M_6M_MOTORA", "porc_gasto_deporte_12m", "AVG_SAL_CRE_6M", "MTO_TRANSF_SI_MISMO_1M", "AVG_MTO_12M_RENT", "fm_ggd_ahorro_rentabilidad_30d", "MONTO_OFERTA_CCA_MES_ANT", "max_12m_cupo_nac_lem", "EVOL_cupo_nac_lc_6M_12M", "Avg6_MtoPat", "ind24m_prepago", "n_acepta_campana_3M", "din_fuga_rubroPAC", "INV_MAX_SALDO_DAP_INVERTIDO_6M", "max_6m_cupo_int_tc_nba", "ind_hip", "AVG_PAGO_SER_PRINC_1M", "Tipo_Camp", "INV_PROM_SALDO_ACC_12M", "INV_MIN_SALDO_FM_T8_3M", "din_fuera_prof", "INV_MAX_SALDO_ACC_6M", "fm_ggd20_rentabilidad_360d", "INV_MAX_SALDO_FM_T8_6M", "BANCA_AGRUP", "n_hijos", "INV_MIN_SALDO_FM_T6_6M", "EVOL_NUM_AVANCES_3M_6M", "F_SegAu", "din_cons_tdtc", "EVOL_MTO_CARGO_CCT_6M_12M", "EVOL_SAL_CRE_6M_12M", "med6m_cupo_disp_sbif", "din_fuera_suc", "INV_MIN_SALDO_ACC_6M", "FACT_TC_AVG_1M", "INV_PROM_SALDO_FM_T7_12M", "EVOL_PAGO_CTAS_3M_6M", "PROM_6M_MONTO_TC_MES_", "NUM_AVG_CARGO_CCT_TC_3M_NBA", "max_12m_deuda_mcv_sbif", "N_EMPRESAS_BCI", "var_tasa_mediana_dap_30d", "fm_de_personas_rentabilidad_360d", "vd_codcom2_moda", "ind_tc", "INV_PROM_SALDO_FM_INVERTIDO_3M", "RATIO_PAGO_PGD_1M_6M", "sum24m_dismin_cupo", "MTO_TRANSF_A_INV_1M", "INV_MIN_SALDO_DAP_6M", "ind_aum_cupo_fuera", "EVOL_MTO_COMPRAS_6M_12M", "RATIO_SAUTO_TOTAL_3M", "AVG_MTO_12M_PRT", "BCI_PRINC", "AVG_MTO_12M_COM", "vd_rubro11_moda", "EVOL_NUM_INT_EJE_3M_6M", "RATIO_SGO_TOTAL_3M", "porc_trx_combustible_12m", "sum12m_consumo", "INV_PROM_SALDO_ACC_INVERTIDO_6M", "Porcentaje_Financiamiento", "ind_seg", "INV_MAX_SALDO_FM_T3_12M", "dias_resolucion_ult_reclamo", "porc_trx_gourmet_12m", "MAX_MTO_SIMUL_12M", "NUM_MAX_AVANCES_CUOTAS_12M", "DeuLC_vs_cupo_6M", "AVG_SALDO_REVOLVING_1M", "AVG_MTO_PAGO_PGD_1M", "AVG_MTO_3M_SGO", "MTO_MAX_AVANCES_EFECTIVO_6M", "INV_MAX_SALDO_FM_6M", "MAX_MTO_ABONO_REM_CCT_1M", "MAX_MTO_ABONO_REM_CCT_12M", "porc_gasto_compras_12m", "NUM_AVG_INT_TC_AVANCE_TOT_12M", "AVG_PAGO_PAC_SER_PRINC_6M", "sum24m_consumo", "INV_MIN_SALDO_FM_RESCATE_6M", "RATIO_ESC_TOTAL_3M", "IND_GASTA_MOTORA_12M", "conscupo_sbif_vs_renta", "AVG_PROP", "din_cons_Transf", "EVOL_SAL_CRE_CON_3M_6M", "MAX_TASACION", "MAX_SALDO_CCT_3M", "N_EMPRESAS_BASE_FUERA", "porc_trx_supermercado_12m", "SOL_SUC", "INV_MAX_SALDO_DAP_6M", "NUM_INT_1M", "INV_PROP_FM_T1_CARTERA", "INV_MAX_SALDO_FM_T2_3M", "RATIO_NUM_INT_EJE_1M_6M", "INV_MIN_SALDO_FM_APV_3M", "AVG_PAGO_HIP_6M", "INV_MAX_SALDO_FM_T5_12M", "ticket_prom_salud", "ult_marg_glob_bci", "max_12m_disp_ldc_bci", "INV_PROM_SALDO_DAP_INVERTIDO_6M", "EVOL_MTO_TAR_3M_6M_EST", "INV_PROM_SALDO_FM_T6_3M", "num_prod_dist", "din_fuera_rubroPAC", "INV_PROM_SALDO_FM_T3_6M", "num_pat_seg", "n_reclamos_12m", "avaluo_VM", "ultimo_vencimiento_dapF", "RATIO_cupo_disp_sbif_1M_6M", "AVG_MTO_3M", "ant_primera_tc", "recencia_cierre_dap", "vd_codcom1_moda", "AVG_SALDO_NAC_3M", "RATIO_HJOS_TOTAL_12M", "SUM_NUM_PROTESTO_1M", "NUM_MAX_COMPRAS_NAC_1M", "din_fuera_comuna", "sum24m_prepago", "din_cons_comuna", "ticket_prom_viajes", "RATIO_VIAJ_TOTAL_12M", "EVOL_inver_tot_6M_12M", "ANT_AUTO_OLD", "INV_MAX_SALDO_FM_T3_3M", "INV_MIN_SALDO_FM_T2_6M", "EVOL_PAGO_PAC_SER_PRINC_3M_6M", "AVG_MTO_3M_6M_ESC", "fm_deposito_efectivo_rentabilidad_90d", "AVG_MTO_SIMUL_3M", "IND_GASTA_OTRO_12M", "max_12m_cupo_disp_sbif", "NUM_MAX_COMPRAS_NAC_6M", "RATIO_SALDO_LEM_1M_6M", "INV_MAX_SALDO_FM_APV_12M", "AVG_MTO_SIMUL_0M", "MAX_ABONO_CCT_3M", "ult_DeuTC_vs_cupo", "EVOL_NUM_INT_EJE_6M_12M", "INV_PROM_SALDO_FM_T7_3M", "AVG_MTO_12M_MOTORA", "NUM_AVG_ABONO_CCT_6M", "vd_rubro22_salud", "NRO_TC_BLOQ", "fm_competitivo_rentabilidad_360d", "cobre_VAR_PORCENTUAL", "din_fuga_ComPAC", "AVG_MTO_12M_ESC", "Cuota_trimestral", "INV_PROM_SALDO_FM_T4_6M", "EVOL_cupo_disp_sbif_6M_12M", "porc_gasto_viajes_12m", "max_6m_cupo_nac_tc_nba", "ANT_SegAp", "fm_dolar_cash_rentabilidad_30d", "RATIO_OTRO_TOTAL_12M", "porc_trx_cultura_12m", "CANT_SIMUL_6M", "EVOL_NUM_AVANCES_6M_12M", "INV_PROM_SALDO_TOTAL_12M", "IND_GASTA_SGO_12M", "din_cons_ComPAC", "INV_MIN_SALDO_FM_T7_12M", "PROM_6M_TOTAL_OFERTA_RIESGO", "INV_PROP_DAP_CARTERA", "MAX_SALDO_LC_1M", "INV_MAX_SALDO_FM_T4_12M", "porc_gasto_automotriz_12m", "ant_ultimo_seg", "F_SegAP", "INV_PROM_SALDO_FM_6M", "MAX_SALDO_SBGNP_12M", "IND_FILTRO_RIESGO", "AVG_MTO_3M_6M_MOTORA", "ant_ultimo_cons", "FACT_TC_MAX_12M", "INV_MIN_SALDO_FM_T8_12M", "recencia_cierre_cpr", "RATIO_SALDO_LC_1M_6M", "AVG_MTO_PAGO_PAC_1M", "INV_PROM_SALDO_DAP_RESCATE_12M", "max24m_consumo", "IND_ViajeChip_3M", "NUM_MAX_COMPRAS_3M_NBA", "MTO_AVG_CARGO_CCT_3M", "exito_camp_seg", "porc_gasto_alimentacion_12m", "med3m_cupo_nac_tc", "INV_MAX_SALDO_ACC_INVERTIDO_6M", "CANT_SIMUL_1M", "n_simulacion_acciones_3M", "MAX_SALDO_NAC_1M", "MTO_TRANSF_A_INV_6M"]
col_selector = ColumnSelector(supported_cols)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preprocessors

# COMMAND ----------

# MAGIC %md
# MAGIC ### Boolean columns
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

bool_transformers = [("boolean", bool_pipeline, ["IND_GASTA_COM_12M", "Tipo_Camp", "IND_GASTA_SDAD_12M", "INT_EMAIL", "IND_OTRO", "IND_GASTA_OPT_12M", "F_SegAu", "SOL_SUC", "IND_PREPAGOS_TOTAL_6M", "ind_tc_no_bloq_mor", "F_SegMP", "INT_CMP", "TIENE_OFERTA_RIESGO_3M", "IND_GASTA_SLD_12M", "IND_PREPAGOS_6M", "INT_PRE_APROB", "CATEGORIA_INVERSION", "SIMUL_EVE", "IND_GASTA_SGO_12M", "CON_SEGURO_EN_RENOV", "ES_EMPRESARIO_BCI", "evento_riesgo", "ind_aum_cupo_fuera", "IND_GASTA_PISTA_12M", "F_SegAP", "TIENE_OFERTA_RIESGO_MEST_ANT", "IND_TENENCIA_AUTO", "IND_GASTA_EST_12M", "IND_GASTA_RENT_12M", "ind_cont_consumo_fuera", "IND_GASTA_SAUTO_12M", "TIENE_OFERTA_RIESGO_6M", "INT_CLICK_WEB", "IND_GASTA_ESC_12M", "SIMUL_WEB", "ES_EMPRESARIO_BASE_FUERA", "ES_SOC_INV_BCI", "IND_GASTA_PRT_12M", "IND_GASTA_OTRO_12M", "F_SegOn", "IND_GASTA_MOTORA_12M"])]

# COMMAND ----------

# MAGIC %md
# MAGIC ### Numerical columns
# MAGIC
# MAGIC Missing values for numerical columns are imputed with mean by default.

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

num_imputers = []
num_imputers.append(("impute_mean", SimpleImputer(), ["ANT_AUTO_NEW", "ANT_AUTO_OLD", "ANT_MaxSeg", "ANT_MinSeg", "ANT_SegAp", "AVG_CAMPANIAS_TC_EJECUTIVO_1M", "AVG_MTO_12M", "AVG_MTO_12M_COM", "AVG_MTO_12M_ESC", "AVG_MTO_12M_EST", "AVG_MTO_12M_MOTORA", "AVG_MTO_12M_OPT", "AVG_MTO_12M_OTRO", "AVG_MTO_12M_PISTA", "AVG_MTO_12M_PRT", "AVG_MTO_12M_RENT", "AVG_MTO_12M_SAUTO", "AVG_MTO_12M_SDAD", "AVG_MTO_12M_SGO", "AVG_MTO_3M", "AVG_MTO_3M_6M", "AVG_MTO_3M_6M_COM", "AVG_MTO_3M_6M_ESC", "AVG_MTO_3M_6M_EST", "AVG_MTO_3M_6M_MOTORA", "AVG_MTO_3M_6M_OPT", "AVG_MTO_3M_6M_OTRO", "AVG_MTO_3M_6M_PISTA", "AVG_MTO_3M_6M_PRT", "AVG_MTO_3M_6M_RENT", "AVG_MTO_3M_6M_SAUTO", "AVG_MTO_3M_6M_SDAD", "AVG_MTO_3M_6M_SGO", "AVG_MTO_3M_COM", "AVG_MTO_3M_ESC", "AVG_MTO_3M_EST", "AVG_MTO_3M_MOTORA", "AVG_MTO_3M_OPT", "AVG_MTO_3M_OTRO", "AVG_MTO_3M_PISTA", "AVG_MTO_3M_PRT", "AVG_MTO_3M_RENT", "AVG_MTO_3M_SAUTO", "AVG_MTO_3M_SDAD", "AVG_MTO_3M_SGO", "AVG_MTO_PAGOS_PAT_1M", "AVG_MTO_PAGOS_PAT_3M_6M", "AVG_MTO_PAGOS_PAT_6M", "AVG_MTO_PAGO_CTAS_1M", "AVG_MTO_PAGO_CTAS_6M", "AVG_MTO_PAGO_PAC_1M", "AVG_MTO_PAGO_PAC_6M", "AVG_MTO_PAGO_PEL_1M", "AVG_MTO_PAGO_PEL_6M", "AVG_MTO_PAGO_PGD_1M", "AVG_MTO_PAGO_PGD_6M", "AVG_MTO_SIMUL_0M", "AVG_MTO_SIMUL_12M", "AVG_MTO_SIMUL_1M", "AVG_MTO_SIMUL_3M", "AVG_MTO_SIMUL_6M", "AVG_PAGO_CON_1M", "AVG_PAGO_CON_6M", "AVG_PAGO_CRE_1M", "AVG_PAGO_CRE_3M", "AVG_PAGO_CRE_3M_6M", "AVG_PAGO_HIP_1M", "AVG_PAGO_HIP_6M", "AVG_PAGO_PAC_SER_PRINC_1M", "AVG_PAGO_PAC_SER_PRINC_6M", "AVG_PAGO_SER_PRINC_1M", "AVG_PAGO_SER_PRINC_6M", "AVG_PROP", "AVG_SALDO_CCT_1M", "AVG_SALDO_CCT_3M", "AVG_SALDO_CCT_3M_6M", "AVG_SALDO_CCT_6M", "AVG_SALDO_LC_1M", "AVG_SALDO_LC_6M", "AVG_SALDO_LEM_1M", "AVG_SALDO_LEM_6M", "AVG_SALDO_NAC_1M", "AVG_SALDO_NAC_3M", "AVG_SALDO_NAC_6M", "AVG_SALDO_REVOLVING_1M", "AVG_SALDO_REVOLVING_3M", "AVG_SALDO_REVOLVING_6M", "AVG_SAL_CRE_1M", "AVG_SAL_CRE_3M", "AVG_SAL_CRE_6M", "AVG_SAL_CRE_CON_1M", "AVG_SAL_CRE_CON_6M", "AVG_SAL_CRE_HIP_1M", "Avg6_MtoPat", "BCI_PRINC", "CANT_BANCOS", "CANT_D", "CANT_HIP", "CANT_INT", "CANT_SIMUL_0M", "CANT_SIMUL_12M", "CANT_SIMUL_1M", "CANT_SIMUL_3M", "CANT_SIMUL_6M", "CON_SEGURO_EN_RENOV", "COUNT_TC", "Cuota_trimestral", "Cupo_LC_SISTEMA", "DeuLC_vs_cupo_6M", "DeuTC_vs_cupo_6M", "ES_EMPRESARIO_BASE_FUERA", "ES_EMPRESARIO_BCI", "ES_SOC_INV_BCI", "EVOL_AVG_SALDO_NAC_3M_6M", "EVOL_AVG_SALDO_NAC_6M_12M", "EVOL_AVG_SALDO_REV_3M_6M", "EVOL_AVG_SALDO_REV_6M_12M", "EVOL_ENDEUD_6M_12M", "EVOL_FACT_TC_AVG_3M_6M", "EVOL_FACT_TC_AVG_6M_12M", "EVOL_MTO_ABONO_CCT_3M_6M", "EVOL_MTO_ABONO_CCT_6M_12M", "EVOL_MTO_ABONO_REM_CCT_3M_6M", "EVOL_MTO_ABONO_REM_CCT_6M_12M", "EVOL_MTO_CARGO_CCT_3M_6M", "EVOL_MTO_CARGO_CCT_6M_12M", "EVOL_MTO_CARGO_CTAS_CCT_3M_6M", "EVOL_MTO_CARGO_CTAS_CCT_6M_12M", "EVOL_MTO_CARGO_VOL_CCT_3M_6M", "EVOL_MTO_CARGO_VOL_CCT_6M_12M", "EVOL_MTO_COMPRAS_3M_6M", "EVOL_MTO_COMPRAS_3M_6M_NBA", "EVOL_MTO_COMPRAS_6M_12M", "EVOL_MTO_PAGOS_PAT_3M_6M", "EVOL_MTO_TAR_3M_6M", "EVOL_MTO_TAR_3M_6M_COM", "EVOL_MTO_TAR_3M_6M_ESC", "EVOL_MTO_TAR_3M_6M_EST", "EVOL_MTO_TAR_3M_6M_MOTORA", "EVOL_MTO_TAR_3M_6M_OPT", "EVOL_MTO_TAR_3M_6M_OTRO", "EVOL_MTO_TAR_3M_6M_PISTA", "EVOL_MTO_TAR_3M_6M_PRT", "EVOL_MTO_TAR_3M_6M_RENT", "EVOL_MTO_TAR_3M_6M_SAUTO", "EVOL_MTO_TAR_3M_6M_SDAD", "EVOL_MTO_TAR_3M_6M_SGO", "EVOL_NUM_ABONO_CCT_3M_6M", "EVOL_NUM_ABONO_CCT_6M_12M", "EVOL_NUM_AVANCES_3M_6M", "EVOL_NUM_AVANCES_6M_12M", "EVOL_NUM_CARGO_CCT_3M_6M", "EVOL_NUM_COMPRAS_3M_6M", "EVOL_NUM_COMPRAS_3M_6M_NBA", "EVOL_NUM_COMPRAS_6M_12M", "EVOL_NUM_COMPRAS_6M_12M_NBA", "EVOL_NUM_COMPRAS_NAC_6M_12M_NBA", "EVOL_NUM_INT_3M_6M", "EVOL_NUM_INT_6M_12M", "EVOL_NUM_INT_EJE_3M_6M", "EVOL_NUM_INT_EJE_6M_12M", "EVOL_NUM_INT_WEB_3M_6M", "EVOL_NUM_INT_WEB_6M_12M", "EVOL_PAGO_CTAS_3M_6M", "EVOL_PAGO_PAC_3M_6M", "EVOL_PAGO_PAC_SER_PRINC_3M_6M", "EVOL_PAGO_PEL_3M_6M", "EVOL_PAGO_PGD_3M_6M", "EVOL_PAGO_SER_PRINC_3M_6M", "EVOL_SALDO_LC_3M_6M", "EVOL_SALDO_LC_6M_12M", "EVOL_SALDO_LEM_3M_6M", "EVOL_SALDO_LEM_6M_12M", "EVOL_SAL_CRE_3M_6M", "EVOL_SAL_CRE_6M_12M", "EVOL_SAL_CRE_CON_3M_6M", "EVOL_SAL_CRE_CON_6M_12M", "EVOL_SAL_CRE_HIP_3M_6M", "EVOL_SAL_CRE_HIP_6M_12M", "EVOL_SOW_con_6M_12M", "EVOL_SOW_cupo_6M_12M", "EVOL_SOW_hip_6M_12M", "EVOL_cup_lin_fuera_sbif_6M_12M", "EVOL_cupo_disp_sbif_3M_6M", "EVOL_cupo_disp_sbif_6M_12M", "EVOL_cupo_nac_lc_6M_12M", "EVOL_cupo_nac_tc_6M_12M", "EVOL_deu_con_fuera_sbif_6M_12M", "EVOL_deu_hip_fuera_sbif_6M_12M", "EVOL_deuda_con_sbif_3M_6M", "EVOL_deuda_con_sbif_6M_12M", "EVOL_deuda_hip_sbif_3M_6M", "EVOL_deuda_hip_sbif_6M_12M", "EVOL_inver_tot_3M_6M", "EVOL_inver_tot_6M_12M", "EVOL_num_acreed_sbif_3M_6M", "EVOL_num_acreed_sbif_6M_12M", "FACT_TC_AVG_1M", "FACT_TC_AVG_6M", "FACT_TC_CUO_AVG_6M", "FACT_TC_CUO_AVG_6M_12M", "FACT_TC_CUO_MAX_12M", "FACT_TC_DEU_NAC_AVG_1M", "FACT_TC_DEU_NAC_AVG_3M_6M", "FACT_TC_DEU_NAC_AVG_6M", "FACT_TC_MAX_12M", "FACT_TC_PAGO_AVG_1M", "FACT_TC_PAGO_AVG_6M", "FACT_TC_REV_AVG_1M", "FACT_TC_REV_AVG_3M", "FACT_TC_REV_AVG_6M", "FACT_TC_REV_MAX_12M", "F_SegAP", "F_SegAu", "F_SegMP", "F_SegOn", "IND_FILTRO_RIESGO", "IND_GASTA_COM_12M", "IND_GASTA_ESC_12M", "IND_GASTA_EST_12M", "IND_GASTA_MOTORA_12M", "IND_GASTA_OPT_12M", "IND_GASTA_OTRO_12M", "IND_GASTA_PISTA_12M", "IND_GASTA_PRT_12M", "IND_GASTA_RENT_12M", "IND_GASTA_SAUTO_12M", "IND_GASTA_SDAD_12M", "IND_GASTA_SGO_12M", "IND_GASTA_SLD_12M", "IND_OTRO", "IND_PREPAGOS_6M", "IND_PREPAGOS_PARCIAL_6M", "IND_PREPAGOS_TOTAL_6M", "IND_TENENCIA_AUTO", "IND_ViajeChip_3M", "INT_CLICK_WEB", "INT_CMP", "INT_EMAIL", "INT_PRE_APROB", "INV_MAX_SALDO_ACC_12M", "INV_MAX_SALDO_ACC_3M", "INV_MAX_SALDO_ACC_6M", "INV_MAX_SALDO_ACC_INVERTIDO_12M", "INV_MAX_SALDO_ACC_INVERTIDO_3M", "INV_MAX_SALDO_ACC_INVERTIDO_6M", "INV_MAX_SALDO_ACC_RESCATE_12M", "INV_MAX_SALDO_ACC_RESCATE_3M", "INV_MAX_SALDO_ACC_RESCATE_6M", "INV_MAX_SALDO_DAP_12M", "INV_MAX_SALDO_DAP_3M", "INV_MAX_SALDO_DAP_6M", "INV_MAX_SALDO_DAP_INVERTIDO_12M", "INV_MAX_SALDO_DAP_INVERTIDO_3M", "INV_MAX_SALDO_DAP_INVERTIDO_6M", "INV_MAX_SALDO_DAP_RESCATE_12M", "INV_MAX_SALDO_DAP_RESCATE_3M", "INV_MAX_SALDO_DAP_RESCATE_6M", "INV_MAX_SALDO_FM_12M", "INV_MAX_SALDO_FM_3M", "INV_MAX_SALDO_FM_6M", "INV_MAX_SALDO_FM_APV_12M", "INV_MAX_SALDO_FM_APV_3M", "INV_MAX_SALDO_FM_APV_6M", "INV_MAX_SALDO_FM_INVERTIDO_12M", "INV_MAX_SALDO_FM_INVERTIDO_3M", "INV_MAX_SALDO_FM_INVERTIDO_6M", "INV_MAX_SALDO_FM_RESCATE_12M", "INV_MAX_SALDO_FM_RESCATE_3M", "INV_MAX_SALDO_FM_RESCATE_6M", "INV_MAX_SALDO_FM_T1_12M", "INV_MAX_SALDO_FM_T1_3M", "INV_MAX_SALDO_FM_T1_6M", "INV_MAX_SALDO_FM_T2_12M", "INV_MAX_SALDO_FM_T2_3M", "INV_MAX_SALDO_FM_T2_6M", "INV_MAX_SALDO_FM_T3_12M", "INV_MAX_SALDO_FM_T3_3M", "INV_MAX_SALDO_FM_T3_6M", "INV_MAX_SALDO_FM_T4_12M", "INV_MAX_SALDO_FM_T4_3M", "INV_MAX_SALDO_FM_T4_6M", "INV_MAX_SALDO_FM_T5_12M", "INV_MAX_SALDO_FM_T5_3M", "INV_MAX_SALDO_FM_T5_6M", "INV_MAX_SALDO_FM_T6_12M", "INV_MAX_SALDO_FM_T6_3M", "INV_MAX_SALDO_FM_T6_6M", "INV_MAX_SALDO_FM_T7_12M", "INV_MAX_SALDO_FM_T7_3M", "INV_MAX_SALDO_FM_T7_6M", "INV_MAX_SALDO_FM_T8_12M", "INV_MAX_SALDO_FM_T8_3M", "INV_MAX_SALDO_FM_T8_6M", "INV_MAX_SALDO_FM_TNULL_12M", "INV_MAX_SALDO_FM_TNULL_3M", "INV_MAX_SALDO_FM_TNULL_6M", "INV_MAX_SALDO_TOTAL_12M", "INV_MAX_SALDO_TOTAL_3M", "INV_MAX_SALDO_TOTAL_6M", "INV_MIN_SALDO_ACC_12M", "INV_MIN_SALDO_ACC_3M", "INV_MIN_SALDO_ACC_6M", "INV_MIN_SALDO_ACC_INVERTIDO_12M", "INV_MIN_SALDO_ACC_INVERTIDO_3M", "INV_MIN_SALDO_ACC_INVERTIDO_6M", "INV_MIN_SALDO_ACC_RESCATE_12M", "INV_MIN_SALDO_ACC_RESCATE_3M", "INV_MIN_SALDO_ACC_RESCATE_6M", "INV_MIN_SALDO_DAP_12M", "INV_MIN_SALDO_DAP_3M", "INV_MIN_SALDO_DAP_6M", "INV_MIN_SALDO_DAP_INVERTIDO_12M", "INV_MIN_SALDO_DAP_INVERTIDO_3M", "INV_MIN_SALDO_DAP_INVERTIDO_6M", "INV_MIN_SALDO_FM_12M", "INV_MIN_SALDO_FM_3M", "INV_MIN_SALDO_FM_6M", "INV_MIN_SALDO_FM_APV_12M", "INV_MIN_SALDO_FM_APV_3M", "INV_MIN_SALDO_FM_APV_6M", "INV_MIN_SALDO_FM_INVERTIDO_12M", "INV_MIN_SALDO_FM_INVERTIDO_3M", "INV_MIN_SALDO_FM_INVERTIDO_6M", "INV_MIN_SALDO_FM_RESCATE_12M", "INV_MIN_SALDO_FM_RESCATE_3M", "INV_MIN_SALDO_FM_RESCATE_6M", "INV_MIN_SALDO_FM_T1_12M", "INV_MIN_SALDO_FM_T1_3M", "INV_MIN_SALDO_FM_T1_6M", "INV_MIN_SALDO_FM_T2_12M", "INV_MIN_SALDO_FM_T2_3M", "INV_MIN_SALDO_FM_T2_6M", "INV_MIN_SALDO_FM_T3_12M", "INV_MIN_SALDO_FM_T3_3M", "INV_MIN_SALDO_FM_T3_6M", "INV_MIN_SALDO_FM_T4_12M", "INV_MIN_SALDO_FM_T4_3M", "INV_MIN_SALDO_FM_T4_6M", "INV_MIN_SALDO_FM_T5_3M", "INV_MIN_SALDO_FM_T5_6M", "INV_MIN_SALDO_FM_T6_12M", "INV_MIN_SALDO_FM_T6_3M", "INV_MIN_SALDO_FM_T6_6M", "INV_MIN_SALDO_FM_T7_12M", "INV_MIN_SALDO_FM_T7_3M", "INV_MIN_SALDO_FM_T7_6M", "INV_MIN_SALDO_FM_T8_12M", "INV_MIN_SALDO_FM_T8_3M", "INV_MIN_SALDO_FM_T8_6M", "INV_MIN_SALDO_FM_TNULL_12M", "INV_MIN_SALDO_FM_TNULL_3M", "INV_MIN_SALDO_FM_TNULL_6M", "INV_MIN_SALDO_TOTAL_12M", "INV_MIN_SALDO_TOTAL_3M", "INV_MIN_SALDO_TOTAL_6M", "INV_PROM_SALDO_ACC_12M", "INV_PROM_SALDO_ACC_3M", "INV_PROM_SALDO_ACC_6M", "INV_PROM_SALDO_ACC_INVERTIDO_12M", "INV_PROM_SALDO_ACC_INVERTIDO_3M", "INV_PROM_SALDO_ACC_INVERTIDO_6M", "INV_PROM_SALDO_ACC_RESCATE_12M", "INV_PROM_SALDO_ACC_RESCATE_3M", "INV_PROM_SALDO_ACC_RESCATE_6M", "INV_PROM_SALDO_DAP_12M", "INV_PROM_SALDO_DAP_3M", "INV_PROM_SALDO_DAP_6M", "INV_PROM_SALDO_DAP_INVERTIDO_12M", "INV_PROM_SALDO_DAP_INVERTIDO_3M", "INV_PROM_SALDO_DAP_INVERTIDO_6M", "INV_PROM_SALDO_DAP_RESCATE_12M", "INV_PROM_SALDO_DAP_RESCATE_3M", "INV_PROM_SALDO_DAP_RESCATE_6M", "INV_PROM_SALDO_FM_12M", "INV_PROM_SALDO_FM_3M", "INV_PROM_SALDO_FM_6M", "INV_PROM_SALDO_FM_APV_12M", "INV_PROM_SALDO_FM_APV_3M", "INV_PROM_SALDO_FM_APV_6M", "INV_PROM_SALDO_FM_INVERTIDO_12M", "INV_PROM_SALDO_FM_INVERTIDO_3M", "INV_PROM_SALDO_FM_INVERTIDO_6M", "INV_PROM_SALDO_FM_RESCATE_12M", "INV_PROM_SALDO_FM_RESCATE_3M", "INV_PROM_SALDO_FM_RESCATE_6M", "INV_PROM_SALDO_FM_T1_12M", "INV_PROM_SALDO_FM_T1_3M", "INV_PROM_SALDO_FM_T1_6M", "INV_PROM_SALDO_FM_T2_12M", "INV_PROM_SALDO_FM_T2_3M", "INV_PROM_SALDO_FM_T2_6M", "INV_PROM_SALDO_FM_T3_12M", "INV_PROM_SALDO_FM_T3_3M", "INV_PROM_SALDO_FM_T3_6M", "INV_PROM_SALDO_FM_T4_12M", "INV_PROM_SALDO_FM_T4_3M", "INV_PROM_SALDO_FM_T4_6M", "INV_PROM_SALDO_FM_T5_12M", "INV_PROM_SALDO_FM_T5_3M", "INV_PROM_SALDO_FM_T5_6M", "INV_PROM_SALDO_FM_T6_12M", "INV_PROM_SALDO_FM_T6_3M", "INV_PROM_SALDO_FM_T6_6M", "INV_PROM_SALDO_FM_T7_12M", "INV_PROM_SALDO_FM_T7_3M", "INV_PROM_SALDO_FM_T7_6M", "INV_PROM_SALDO_FM_T8_12M", "INV_PROM_SALDO_FM_T8_3M", "INV_PROM_SALDO_FM_T8_6M", "INV_PROM_SALDO_FM_TNULL_12M", "INV_PROM_SALDO_FM_TNULL_3M", "INV_PROM_SALDO_FM_TNULL_6M", "INV_PROM_SALDO_TOTAL_12M", "INV_PROM_SALDO_TOTAL_3M", "INV_PROM_SALDO_TOTAL_6M", "INV_PROP_ACC_CARTERA", "INV_PROP_DAP_CARTERA", "INV_PROP_FM_CARTERA", "INV_PROP_FM_T1_CARTERA", "INV_PROP_FM_T2T8_CARTERA", "IPC_VAR_PORCENTUAL", "Institutions_Registed_Debt_Nbr", "Ipsa_var_porcentual", "MAX_ABONO_CCT_1M", "MAX_ABONO_CCT_3M", "MAX_CARGO_CCT_1M", "MAX_CARGO_CCT_3M", "MAX_DIAS_TC_BLOQUEADA", "MAX_MTO_ABONO_REM_CCT_12M", "MAX_MTO_ABONO_REM_CCT_1M", "MAX_MTO_ABONO_REM_CCT_3M", "MAX_MTO_PAGOS_PAT_12M", "MAX_MTO_PAGO_CTAS_12M", "MAX_MTO_PAGO_PAC_12M", "MAX_MTO_PAGO_PEL_12M", "MAX_MTO_PAGO_PGD_12M", "MAX_MTO_SIMUL_12M", "MAX_NUM_AVANCES_12M", "MAX_NUM_CARGO_CCT_1M", "MAX_SALDO_CCT_12M", "MAX_SALDO_CCT_1M", "MAX_SALDO_CCT_3M", "MAX_SALDO_CUOTAS_12M", "MAX_SALDO_CUOTAS_1M", "MAX_SALDO_INT_12M", "MAX_SALDO_INT_1M", "MAX_SALDO_LC_12M", "MAX_SALDO_LC_1M", "MAX_SALDO_LC_6M", "MAX_SALDO_LEM_12M", "MAX_SALDO_LEM_1M", "MAX_SALDO_LEM_6M", "MAX_SALDO_NAC_12M", "MAX_SALDO_NAC_1M", "MAX_SALDO_REVOLVING_12M", "MAX_SALDO_REVOLVING_1M", "MAX_SALDO_SBGNP_12M", "MAX_SALDO_SBGNP_1M", "MAX_SALDO_SBGNP_3M", "MAX_SAL_CRE_12M", "MAX_SAL_CRE_CON_12M", "MAX_SAL_CRE_HIP_12M", "MAX_TASACION", "MIN_MTO_SIMUL_12M", "MONTO_HIP", "MONTO_OFERTA_CCA_MES_ANT", "MONTO_OFERTA_LD_MES_ANT", "MONTO_TC_MES_ANT", "MTO_AVG_ABONO_CCT_1M", "MTO_AVG_ABONO_CCT_3M", "MTO_AVG_ABONO_CCT_6M", "MTO_AVG_ABONO_INV_CCT_1M", "MTO_AVG_ABONO_INV_CCT_3M", "MTO_AVG_ABONO_INV_CCT_6M", "MTO_AVG_ABONO_REM_CCT_1M", "MTO_AVG_ABONO_REM_CCT_3M", "MTO_AVG_ABONO_REM_CCT_6M", "MTO_AVG_AVANCES_EFECTIVO_6M", "MTO_AVG_CARGO_CCT_1M", "MTO_AVG_CARGO_CCT_3M", "MTO_AVG_CARGO_CCT_6M", "MTO_AVG_CARGO_CTAS_CCT_1M", "MTO_AVG_CARGO_CTAS_CCT_6M", "MTO_AVG_CARGO_VOL_CCT_1M", "MTO_AVG_CARGO_VOL_CCT_6M", "MTO_AVG_COMPRAS_3M_NBA", "MTO_AVG_COMPRAS_6M_NBA", "MTO_AVG_COMPRAS_NAC_1M", "MTO_AVG_COMPRAS_NAC_3M", "MTO_AVG_COMPRAS_NAC_6M", "MTO_AVG_COMPRAS_NAC_6M_NBA", "MTO_MAX_AVANCES_CUOTAS_12M", "MTO_MAX_AVANCES_CUOTAS_3M", "MTO_MAX_AVANCES_EFECTIVO_12M", "MTO_MAX_AVANCES_EFECTIVO_1M", "MTO_MAX_AVANCES_EFECTIVO_3M", "MTO_MAX_AVANCES_EFECTIVO_6M", "MTO_MAX_COMPRAS_12M_NBA", "MTO_MAX_COMPRAS_NAC_12M", "MTO_MAX_COMPRAS_NAC_3M", "MTO_TRANSF_1M", "MTO_TRANSF_6M", "MTO_TRANSF_A_BCI_1M", "MTO_TRANSF_A_BCI_6M", "MTO_TRANSF_A_INV_1M", "MTO_TRANSF_A_INV_6M", "MTO_TRANSF_A_SEG_1M", "MTO_TRANSF_A_SEG_6M", "MTO_TRANSF_SI_MISMO_1M", "MTO_TRANSF_SI_MISMO_6M", "MaxAnoFab_VM", "Mortgage_Debt_Amt", "MtoUlt3Mes_SimConWeb", "MtoUlt6Mes_SimConWeb", "MtoUltMes_SimCon", "MtoUltMes_SimConWeb", "NRO_AUTOS", "NRO_AUTOS_NEW", "NRO_AUTOS_USADO", "NRO_TC_BLOQ", "NUM_AVG_ABONO_CCT_1M", "NUM_AVG_ABONO_CCT_3M", "NUM_AVG_ABONO_CCT_6M", "NUM_AVG_AVANCES_1M", "NUM_AVG_AVANCES_3M", "NUM_AVG_AVANCES_6M", "NUM_AVG_CARGO_CCT_1M", "NUM_AVG_CARGO_CCT_3M", "NUM_AVG_CARGO_CCT_3M_6M", "NUM_AVG_CARGO_CCT_6M", "NUM_AVG_CARGO_CCT_6M_12M", "NUM_AVG_CARGO_CCT_TC_3M", "NUM_AVG_CARGO_CCT_TC_3M_NBA", "NUM_AVG_COMPRAS_3M_NBA", "NUM_AVG_COMPRAS_NAC_1M", "NUM_AVG_COMPRAS_NAC_3M", "NUM_AVG_COMPRAS_NAC_6M", "NUM_AVG_INT_TC_AVANCE_TOT_12M", "NUM_AVG_INT_TC_AVANCE_TOT_3M", "NUM_AVG_INT_TC_PAGOS_6M", "NUM_AVG_TX_TC_3M_NBA", "NUM_INT_1M", "NUM_INT_6M", "NUM_INT_EJE_1M", "NUM_INT_EJE_6M", "NUM_INT_WEB_1M", "NUM_INT_WEB_6M", "NUM_MAX_AVANCES_CUOTAS_12M", "NUM_MAX_COMPRAS_12M_NBA", "NUM_MAX_COMPRAS_3M_NBA", "NUM_MAX_COMPRAS_NAC_12M", "NUM_MAX_COMPRAS_NAC_12M_NBA", "NUM_MAX_COMPRAS_NAC_1M", "NUM_MAX_COMPRAS_NAC_3M", "NUM_MAX_COMPRAS_NAC_6M", "N_EMPRESAS_BASE_FUERA", "N_EMPRESAS_BCI", "N_PROP", "N_TRANSF_INV_12M", "NumUlt6Mes_SimConErr", "NumUlt6Mes_SimConWeb", "Num_anticipos_6_meses", "OFERTACCACHIPUF", "OFERTANUEVOCHIPUF", "PETROLEO_VAR_PORCENTUAL", "PROM_3M_MONTO_OFERTA_CCA_MES_ANT", "PROM_3M_MONTO_OFERTA_LD_MES_ANT", "PROM_3M_MONTO_TC_MES", "PROM_3M_TOTAL_OFERTA_RIESGO", "PROM_6M_MONTO_OFERTA_CCA_MES_ANT", "PROM_6M_MONTO_OFERTA_LD_MES_ANT", "PROM_6M_MONTO_TC_MES_", "PROM_6M_TOTAL_OFERTA_RIESGO", "PROM_MONT_TRANSF_INV_12M", "PROP", "Promedio_Cred_cons_6M", "Promedio_uso_TC_6M", "RATIO_AUT_TOTAL_12M", "RATIO_AUT_TOTAL_3M", "RATIO_COM_TOTAL_12M", "RATIO_COM_TOTAL_3M", "RATIO_CUO_DEUDA_TC_1M", "RATIO_ESC_TOTAL_12M", "RATIO_ESC_TOTAL_3M", "RATIO_EST_TOTAL_12M", "RATIO_EST_TOTAL_3M", "RATIO_FACT_TC_AVG_1M_6M", "RATIO_HJOS_TOTAL_12M", "RATIO_MAX_SALDO_NAC_1M_6M", "RATIO_MAX_SALDO_REV_1M_6M", "RATIO_MOTORA_TOTAL_12M", "RATIO_MOTORA_TOTAL_3M", "RATIO_MTO_ABONO_CCT_1M_6M", "RATIO_MTO_CARGO_CCT_1M_6M", "RATIO_MTO_COMPRAS_1M_6M", "RATIO_MTO_COMPRAS_1M_6M_NBA", "RATIO_MTO_PAGOS_PAT_1M_6M", "RATIO_NUM_ABONO_CCT_1M_6M", "RATIO_NUM_AVANCES_1M_6M", "RATIO_NUM_CARGO_CCT_1M_6M", "RATIO_NUM_COMPRAS_1M_6M", "RATIO_NUM_INT_1M_6M", "RATIO_NUM_INT_EJE_1M_6M", "RATIO_NUM_INT_WEB_1M_6M", "RATIO_OPT_TOTAL_12M", "RATIO_OPT_TOTAL_3M", "RATIO_OTRO_TOTAL_12M", "RATIO_OTRO_TOTAL_3M", "RATIO_PAGO_CRE_HIP_1M_6M", "RATIO_PAGO_CTAS_1M_6M", "RATIO_PAGO_FACT_TC_1M", "RATIO_PAGO_FACT_TC_6M", "RATIO_PAGO_PAC_1M_6M", "RATIO_PAGO_PEL_1M_6M", "RATIO_PAGO_PGD_1M_6M", "RATIO_PAGO_SER_PRINC_1M_6M", "RATIO_PISTA_TOTAL_12M", "RATIO_PISTA_TOTAL_3M", "RATIO_PRT_TOTAL_12M", "RATIO_PRT_TOTAL_3M", "RATIO_RENT_TOTAL_12M", "RATIO_RENT_TOTAL_3M", "RATIO_SALDO_LC_1M_6M", "RATIO_SALDO_LEM_1M_6M", "RATIO_SAL_CRE_1M_6M", "RATIO_SAL_CRE_CON_1M_6M", "RATIO_SAL_CRE_HIP_1M_6M", "RATIO_SAUTO_TOTAL_12M", "RATIO_SAUTO_TOTAL_3M", "RATIO_SDAD_TOTAL_12M", "RATIO_SDAD_TOTAL_3M", "RATIO_SGO_TOTAL_12M", "RATIO_SGO_TOTAL_3M", "RATIO_SLD_TOTAL_12M", "RATIO_VIAJ_TOTAL_12M", "RATIO_cupo_disp_sbif_1M_6M", "RATIO_deuda_con_sbif_1M_6M", "RATIO_deuda_hip_sbif_1M_6M", "RATIO_inver_tot_1M_6M", "RATIO_num_acreed_sbif_1M_6M", "RECENCIA_BLOQUEO", "RENTABILIDAD_FFMM_PONDERADO_30D", "RENTABILIDAD_FFMM_PONDERADO_360D", "RENTABILIDAD_FFMM_PONDERADO_90D", "SIMUL_EVE", "SIMUL_WEB", "SOL_SUC", "SUM_AVALUO", "SUM_NUM_PROTESTO_1M", "SUM_NUM_PROTESTO_6M", "SUM_PROP", "SowLinDisp", "TIENE_OFERTA_RIESGO_3M", "TIENE_OFERTA_RIESGO_6M", "TIENE_OFERTA_RIESGO_MEST_ANT", "TOTAL_OFERTA_RIESGO_MEST_ANT", "TPM_VAR_PORCENTUAL", "Tasa_FED_Porcentual", "Total_bienes_MM", "Ult36Mes_Leak", "ant_inversiones", "ant_primer_com", "ant_primer_cons", "ant_primer_dap", "ant_primer_fmu", "ant_primer_hip", "ant_primer_seg", "ant_primera_cct", "ant_primera_cpr", "ant_primera_lc", "ant_primera_lem", "ant_primera_tc", "ant_ultima_cct", "ant_ultima_cpr", "ant_ultima_lc", "ant_ultima_lem", "ant_ultima_tc", "ant_ultimo_com", "ant_ultimo_cons", "ant_ultimo_dap", "ant_ultimo_fmu", "ant_ultimo_hip", "ant_ultimo_seg", "antiguedad_eje_gic", "antiguedad_global", "antiguedad_primer_contrato", "antiguedad_ultima_tc", "aum_estimada", "aval_BR_MM", "aval_maxBR_MM", "aval_maxBRhab", "avaluo_VM", "capital_total_dap", "cargoCCT_sbif_vs_renta", "cobre_VAR_PORCENTUAL", "comuna", "conscupo_sbif_vs_renta", "cupo_nac_disponible_var_extra", "cupo_sbif_vs_renta", "cupolc_vs_renta", "cupotc_vs_renta", "deuda_con_sbif_vs_renta", "deuda_hip_sbif_vs_renta", "dias_aper_ult_reclamo", "dias_resolucion_ult_reclamo", "dias_ult_cierre_reclamo", "dif_minmax_conscupo_sbif", "din_auto_ComPAC", "din_auto_Int", "din_auto_Transf", "din_auto_comuna", "din_auto_eje", "din_auto_niv_educ", "din_auto_prof", "din_auto_region", "din_auto_rubroPAC", "din_auto_suc", "din_auto_tdtc", "din_cons_ComPAC", "din_cons_Int", "din_cons_Transf", "din_cons_comuna", "din_cons_eje", "din_cons_niv_educ", "din_cons_prof", "din_cons_region", "din_cons_rubroPAC", "din_cons_suc", "din_cons_tdtc", "din_fuera_ComPAC", "din_fuera_Int", "din_fuera_Transf", "din_fuera_comuna", "din_fuera_eje", "din_fuera_niv_educ", "din_fuera_prof", "din_fuera_region", "din_fuera_rubroPAC", "din_fuera_suc", "din_fuera_tdtc", "din_fuga_ComPAC", "din_fuga_Int", "din_fuga_Transf", "din_fuga_comuna", "din_fuga_eje", "din_fuga_niv_educ", "din_fuga_prof", "din_fuga_region", "din_fuga_rubroPAC", "din_fuga_suc", "din_fuga_tdtc", "edad", "edad_hijo_mayor", "edad_hijo_menor", "est_civil", "estimacion_Renta_TOT", "evento_riesgo", "evol_prom_TC_3M", "exito_camp_cons", "exito_camp_seg", "exito_camp_tar", "fm_competitivo_rentabilidad_30d", "fm_competitivo_rentabilidad_360d", "fm_competitivo_rentabilidad_90d", "fm_de_personas_rentabilidad_30d", "fm_de_personas_rentabilidad_360d", "fm_de_personas_rentabilidad_90d", "fm_deposito_efectivo_rentabilidad_30d", "fm_deposito_efectivo_rentabilidad_360d", "fm_deposito_efectivo_rentabilidad_90d", "fm_dolar_cash_rentabilidad_30d", "fm_dolar_cash_rentabilidad_360d", "fm_dolar_cash_rentabilidad_90d", "fm_eficiente_rentabilidad_30d", "fm_eficiente_rentabilidad_360d", "fm_eficiente_rentabilidad_90d", "fm_estrategia_uf_rentabilidad_30d", "fm_estrategia_uf_rentabilidad_360d", "fm_estrategia_uf_rentabilidad_90d", "fm_express_rentabilidad_30d", "fm_express_rentabilidad_360d", "fm_express_rentabilidad_90d", "fm_ggd20_rentabilidad_30d", "fm_ggd20_rentabilidad_360d", "fm_ggd20_rentabilidad_90d", "fm_ggd_ahorro_rentabilidad_30d", "fm_ggd_ahorro_rentabilidad_360d", "fm_ggd_ahorro_rentabilidad_90d", "fm_gran_valor_rentabilidad_30d", "fm_gran_valor_rentabilidad_360d", "fm_gran_valor_rentabilidad_90d", "ind12m_aumento_acre_cupo", "ind24m_prepago", "ind_aum_cupo_fuera", "ind_cct", "ind_com", "ind_cons", "ind_cons_VcdCast", "ind_cont_consumo_fuera", "ind_cpr", "ind_cred_vig", "ind_dap", "ind_fmu", "ind_hip", "ind_lc", "ind_lem", "ind_seg", "ind_seg_accid", "ind_seg_auto", "ind_seg_cesantia", "ind_seg_hogar", "ind_seg_multipro", "ind_tc", "ind_tc_no_bloq_mor", "linDispBCI", "max24m_aumento_cupo", "max24m_consumo", "max_12m_aumento_acre_cupo", "max_12m_cupo_disp_sbif", "max_12m_cupo_nac_lc", "max_12m_cupo_nac_lem", "max_12m_cupo_nac_tc", "max_12m_deu_com_bci_sbif", "max_12m_deuda_con_sbif", "max_12m_deuda_hip_sbif", "max_12m_deuda_mcv_sbif", "max_12m_disp_con_bci", "max_12m_disp_ldc_bci", "max_12m_disp_tdc_bci", "max_12m_inver_tot", "max_12m_marg_con_bci", "max_12m_marg_glob_bci", "max_12m_marg_ldc_bci", "max_12m_marg_tdc_bci", "max_12m_num_acreed_sbif", "max_6m_cupo_int_tc_nba", "max_6m_cupo_nac_tc_nba", "max_monto_cons", "max_n_tc_vig_12m", "max_tasa_interes_cons", "maxsaldo12_renta", "med3m_cupo_disp_sbif", "med3m_cupo_nac_lc", "med3m_cupo_nac_lem", "med3m_cupo_nac_tc", "med3m_deuda_con_sbif", "med3m_deuda_hip_sbif", "med3m_deuda_mcv_sbif", "med3m_inver_tot", "med3m_num_acreed_sbif", "med3mant_cupo_nac_lc", "med3mant_saldo_int_tc_nba", "med3mant_saldo_nac_tc_nba", "med6M_ENDEUD_SBIF", "med6m_SOW_con", "med6m_SOW_cupo", "med6m_SOW_hip", "med6m_conscupo_sbif", "med6m_cup_lin_fuera_sbif", "med6m_cupo_disp_sbif", "med6m_cupo_nac_lc", "med6m_cupo_nac_lem", "med6m_cupo_nac_tc", "med6m_deu_con_fuera_sbif", "med6m_deu_hip_fuera_sbif", "med6m_deuda_con_sbif", "med6m_deuda_hip_sbif", "med6m_deuda_mcv_sbif", "med6m_inver_tot", "med6m_marg_con_bci", "med6m_marg_glob_bci", "med6m_num_acreed_sbif", "med6mant_cupo_nac_lc", "meses_faltantes_cred", "monto_PAG_autopistas", "monto_PAG_munipalidad", "monto_PAG_seguros", "n_acepta_campana", "n_acepta_campana_3M", "n_acepta_campana_6M", "n_hijos", "n_reclamos_12m", "n_reclamos_6m", "n_simulacion_acciones", "n_simulacion_acciones_3M", "n_simulacion_acciones_6M", "nivel_educ", "num_Compras_rubroauto", "num_cuotas_contrato", "num_pat_seg", "num_prod_dist", "num_prod_tot", "porc_gasto_alimentacion_12m", "porc_gasto_automotriz_12m", "porc_gasto_casaydecoracion_12m", "porc_gasto_combustible_12m", "porc_gasto_compras_12m", "porc_gasto_cuidadopersonal_12m", "porc_gasto_cultura_12m", "porc_gasto_deporte_12m", "porc_gasto_educacion_12m", "porc_gasto_entretencion_12m", "porc_gasto_farmacias_12m", "porc_gasto_ferreteriayconstruccion_12m", "porc_gasto_gourmet_12m", "porc_gasto_isapre_12m", "porc_gasto_mascotas_12m", "porc_gasto_moda_12m", "porc_gasto_otros_12m", "porc_gasto_restaurantes_12m", "porc_gasto_salud_12m", "porc_gasto_servicios_12m", "porc_gasto_supermercado_12m", "porc_gasto_transporte_12m", "porc_gasto_viajes_12m", "porc_trx_alimentacion_12m", "porc_trx_automotriz_12m", "porc_trx_casaydecoracion_12m", "porc_trx_combustible_12m", "porc_trx_compras_12m", "porc_trx_cuidadopersonal_12m", "porc_trx_cultura_12m", "porc_trx_deporte_12m", "porc_trx_educacion_12m", "porc_trx_entretencion_12", "porc_trx_farmacias_12m", "porc_trx_ferreteriayconstruccion_12m", "porc_trx_gourmet_12m", "porc_trx_isapre_12m", "porc_trx_mascotas_12m", "porc_trx_moda_12m", "porc_trx_otros_12m", "porc_trx_restaurantes_12m", "porc_trx_salud_12m", "porc_trx_servicios_12m", "porc_trx_supermercado_12m", "porc_trx_transporte_12m", "porc_trx_viajes_12m", "prima_total_seg", "proximo_vencimiento_cons", "proximo_vencimiento_dapF", "proximo_vencimiento_seg", "proximo_vencimiento_segauto", "recencia_cierre_cct", "recencia_cierre_com", "recencia_cierre_cons", "recencia_cierre_cpr", "recencia_cierre_dap", "recencia_cierre_hip", "recencia_cierre_lc", "recencia_cierre_lem", "recencia_cierre_seg", "recencia_cierre_tc", "recencia_pago_convenio", "renta", "renta_interna", "sit_laboral", "sum12m_aumento_cupo", "sum12m_consumo", "sum24m_aumento_cupo", "sum24m_aumento_cupo1", "sum24m_consumo", "sum24m_consumo1", "sum24m_dismin_cupo", "sum24m_prepago", "sum6m_aumento_cupo", "sum6m_consumo", "ticket_prom_deporte", "ticket_prom_gourmet", "ticket_prom_moda", "ticket_prom_salud", "ticket_prom_viajes", "trx_mdp_12m", "ult_DeuLC_vs_cupo", "ult_DeuTC_vs_cupo", "ult_ENDEUD_SBIF", "ult_SOW_con", "ult_SOW_cupo", "ult_SOW_hip", "ult_cup_lin_fuera_sbif", "ult_cupo_disp_sbif", "ult_cupo_nac_lc", "ult_cupo_nac_lem", "ult_cupo_nac_tc", "ult_deu_con_fuera_sbif", "ult_deu_hip_fuera_sbif", "ult_deuda_con_sbif", "ult_deuda_hip_sbif", "ult_deuda_mcv_sbif", "ult_deuda_mor_sbif", "ult_inver_tot", "ult_marg_con_bci", "ult_marg_glob_bci", "ult_num_acreed_sbif", "ult_sald_mes_previo", "ultimo_vencimiento_dapF", "usd_dolar_var_porcentual", "uso_cupo_nac_var_extra", "var_tasa_media_dap_30d", "var_tasa_mediana_dap_30d", "vd_codcom1_deporte", "vd_codcom1_gourmet", "vd_codcom1_moda", "vd_codcom1_salud", "vd_codcom1_viajes", "vd_codcom2_deporte", "vd_codcom2_gourmet", "vd_codcom2_moda", "vd_codcom2_salud", "vd_codcom2_viajes", "vd_comuna_deporte", "vd_comuna_gourmet", "vd_comuna_moda", "vd_comuna_salud", "vd_comuna_viajes", "vd_profesion_deporte", "vd_profesion_gourmet", "vd_profesion_moda", "vd_profesion_salud", "vd_profesion_viajes", "vd_rubro11_deporte", "vd_rubro11_gourmet", "vd_rubro11_moda", "vd_rubro11_salud", "vd_rubro11_viajes", "vd_rubro12_deporte", "vd_rubro12_gourmet", "vd_rubro12_moda", "vd_rubro12_salud", "vd_rubro12_viajes", "vd_rubro21_deporte", "vd_rubro21_gourmet", "vd_rubro21_moda", "vd_rubro21_salud", "vd_rubro21_viajes", "vd_rubro22_deporte", "vd_rubro22_gourmet", "vd_rubro22_moda", "vd_rubro22_salud", "vd_rubro22_viajes", "vinculacion"]))

numerical_pipeline = Pipeline(steps=[
    ("converter", FunctionTransformer(lambda df: df.apply(pd.to_numeric, errors='coerce'))),
    ("imputers", ColumnTransformer(num_imputers)),
    ("standardizer", StandardScaler()),
])

numerical_transformers = [("numerical", numerical_pipeline, ["fm_gran_valor_rentabilidad_30d", "porc_gasto_isapre_12m", "NUM_AVG_AVANCES_6M", "MAX_CARGO_CCT_3M", "porc_trx_compras_12m", "ult_DeuLC_vs_cupo", "INV_PROM_SALDO_DAP_INVERTIDO_12M", "ant_ultimo_hip", "FACT_TC_PAGO_AVG_1M", "AVG_PAGO_CON_6M", "usd_dolar_var_porcentual", "EVOL_FACT_TC_AVG_3M_6M", "FACT_TC_REV_AVG_3M", "EVOL_NUM_COMPRAS_3M_6M", "AVG_MTO_PAGO_PGD_6M", "CANT_SIMUL_3M", "EVOL_MTO_TAR_3M_6M_PRT", "INV_MAX_SALDO_FM_T2_6M", "RATIO_RENT_TOTAL_3M", "NUM_INT_WEB_6M", "MTO_AVG_CARGO_CCT_6M", "INT_CMP", "AVG_MTO_3M_PISTA", "din_auto_rubroPAC", "exito_camp_tar", "antiguedad_eje_gic", "MTO_MAX_COMPRAS_NAC_3M", "RATIO_num_acreed_sbif_1M_6M", "AVG_SAL_CRE_HIP_1M", "MAX_SALDO_LEM_12M", "INV_PROM_SALDO_DAP_6M", "vd_rubro21_viajes", "MAX_CARGO_CCT_1M", "INV_MAX_SALDO_FM_TNULL_12M", "NUM_AVG_AVANCES_3M", "RATIO_SAUTO_TOTAL_12M", "med3mant_cupo_nac_lc", "EVOL_num_acreed_sbif_6M_12M", "ticket_prom_moda", "fm_ggd20_rentabilidad_90d", "MTO_AVG_ABONO_INV_CCT_1M", "fm_eficiente_rentabilidad_30d", "MtoUltMes_SimCon", "recencia_cierre_lc", "porc_trx_viajes_12m", "NRO_AUTOS_USADO", "AVG_MTO_3M_EST", "din_fuga_prof", "CANT_BANCOS", "n_simulacion_acciones_6M", "MTO_AVG_ABONO_CCT_1M", "estimacion_Renta_TOT", "fm_competitivo_rentabilidad_30d", "MAX_SALDO_LC_12M", "RATIO_PISTA_TOTAL_12M", "EVOL_cupo_nac_tc_6M_12M", "porc_gasto_otros_12m", "num_Compras_rubroauto", "RATIO_MOTORA_TOTAL_12M", "MAX_NUM_AVANCES_12M", "cupolc_vs_renta", "sum6m_consumo", "din_fuera_ComPAC", "din_auto_comuna", "INV_MAX_SALDO_FM_T7_6M", "ult_SOW_cupo", "RATIO_NUM_AVANCES_1M_6M", "IND_GASTA_SDAD_12M", "recencia_cierre_hip", "INV_MAX_SALDO_ACC_RESCATE_3M", "IND_PREPAGOS_PARCIAL_6M", "max_12m_deuda_con_sbif", "INV_PROP_ACC_CARTERA", "fm_ggd_ahorro_rentabilidad_90d", "NumUlt6Mes_SimConWeb", "ult_deuda_mor_sbif", "RATIO_PAGO_SER_PRINC_1M_6M", "din_cons_Int", "est_civil", "NUM_MAX_COMPRAS_NAC_12M", "AVG_PAGO_PAC_SER_PRINC_1M", "porc_gasto_combustible_12m", "INV_PROM_SALDO_FM_T7_6M", "MAX_SALDO_INT_12M", "max_12m_deuda_hip_sbif", "INV_MAX_SALDO_FM_INVERTIDO_12M", "ind_seg_multipro", "EVOL_MTO_CARGO_VOL_CCT_6M_12M", "EVOL_AVG_SALDO_REV_6M_12M", "CANT_SIMUL_12M", "NRO_AUTOS", "n_simulacion_acciones", "RATIO_PAGO_FACT_TC_1M", "INV_MAX_SALDO_FM_T4_3M", "ES_EMPRESARIO_BCI", "AVG_PAGO_CRE_3M", "PETROLEO_VAR_PORCENTUAL", "var_tasa_media_dap_30d", "INV_MIN_SALDO_FM_TNULL_12M", "med3m_deuda_mcv_sbif", "vd_rubro21_deporte", "INV_MAX_SALDO_FM_RESCATE_3M", "ant_ultima_cct", "AVG_PAGO_CRE_3M_6M", "ult_sald_mes_previo", "ant_ultima_lem", "fm_estrategia_uf_rentabilidad_30d", "din_auto_Transf", "EVOL_MTO_TAR_3M_6M", "din_cons_niv_educ", "dias_ult_cierre_reclamo", "INV_PROM_SALDO_FM_TNULL_12M", "RATIO_MTO_CARGO_CCT_1M_6M", "ANT_AUTO_NEW", "INV_MIN_SALDO_FM_T6_12M", "INV_MAX_SALDO_ACC_12M", "AVG_SALDO_CCT_3M_6M", "IND_GASTA_SAUTO_12M", "RATIO_CUO_DEUDA_TC_1M", "cupo_nac_disponible_var_extra", "max_12m_marg_tdc_bci", "din_auto_prof", "proximo_vencimiento_cons", "EVOL_AVG_SALDO_NAC_6M_12M", "IND_GASTA_ESC_12M", "EVOL_MTO_ABONO_REM_CCT_6M_12M", "EVOL_PAGO_PEL_3M_6M", "vd_rubro11_viajes", "RATIO_OTRO_TOTAL_3M", "INV_PROM_SALDO_DAP_RESCATE_3M", "INV_PROM_SALDO_FM_INVERTIDO_6M", "MTO_AVG_CARGO_VOL_CCT_6M", "MTO_AVG_CARGO_VOL_CCT_1M", "AVG_MTO_3M_SDAD", "INV_MAX_SALDO_FM_T2_12M", "ult_deuda_mcv_sbif", "FACT_TC_REV_MAX_12M", "MONTO_TC_MES_ANT", "max_12m_marg_con_bci", "med3m_num_acreed_sbif", "EVOL_num_acreed_sbif_3M_6M", "AVG_PAGO_HIP_1M", "NumUlt6Mes_SimConErr", "max_monto_cons", "max_12m_disp_con_bci", "ult_SOW_con", "MTO_TRANSF_6M", "FACT_TC_REV_AVG_1M", "fm_express_rentabilidad_90d", "INV_MAX_SALDO_FM_T8_12M", "RENTABILIDAD_FFMM_PONDERADO_30D", "INV_MAX_SALDO_FM_TNULL_6M", "vd_codcom2_gourmet", "EVOL_AVG_SALDO_NAC_3M_6M", "IND_OTRO", "IND_GASTA_OPT_12M", "vd_codcom2_deporte", "INV_MAX_SALDO_FM_APV_6M", "vd_rubro21_gourmet", "monto_PAG_autopistas", "RATIO_COM_TOTAL_12M", "INT_PRE_APROB", "max_12m_aumento_acre_cupo", "antiguedad_ultima_tc", "INV_PROP_FM_T2T8_CARTERA", "MTO_MAX_AVANCES_CUOTAS_12M", "ind_com", "MAX_SALDO_SBGNP_3M", "med6m_SOW_hip", "sum24m_aumento_cupo1", "INV_MAX_SALDO_FM_T1_6M", "EVOL_SOW_con_6M_12M", "INV_PROM_SALDO_TOTAL_3M", "din_auto_Int", "IND_GASTA_PISTA_12M", "fm_express_rentabilidad_360d", "INV_PROM_SALDO_FM_T6_12M", "INV_MIN_SALDO_FM_T8_6M", "porc_gasto_cultura_12m", "TIENE_OFERTA_RIESGO_MEST_ANT", "Cupo_LC_SISTEMA", "RATIO_EST_TOTAL_12M", "RATIO_ESC_TOTAL_12M", "RATIO_PAGO_PAC_1M_6M", "NUM_INT_WEB_1M", "SUM_AVALUO", "INV_PROM_SALDO_DAP_INVERTIDO_3M", "MAX_SALDO_CUOTAS_1M", "porc_trx_mascotas_12m", "INV_MIN_SALDO_ACC_12M", "INV_PROM_SALDO_ACC_3M", "ant_ultima_lc", "ant_inversiones", "EVOL_deu_con_fuera_sbif_6M_12M", "INV_MIN_SALDO_TOTAL_6M", "RATIO_MAX_SALDO_REV_1M_6M", "AVG_MTO_3M_6M_SGO", "MTO_AVG_ABONO_INV_CCT_6M", "EVOL_SAL_CRE_3M_6M", "proximo_vencimiento_seg", "AVG_MTO_12M_PISTA", "MAX_MTO_PAGO_CTAS_12M", "INV_MAX_SALDO_FM_T7_3M", "recencia_cierre_seg", "INV_PROM_SALDO_FM_T4_3M", "EVOL_AVG_SALDO_REV_3M_6M", "EVOL_MTO_PAGOS_PAT_3M_6M", "INV_PROM_SALDO_FM_RESCATE_3M", "MAX_MTO_ABONO_REM_CCT_3M", "Promedio_Cred_cons_6M", "PROM_3M_MONTO_TC_MES", "ant_ultima_cpr", "din_auto_ComPAC", "porc_gasto_entretencion_12m", "ult_cupo_disp_sbif", "NUM_INT_6M", "MTO_MAX_AVANCES_EFECTIVO_3M", "N_PROP", "max_12m_cupo_nac_lc", "fm_gran_valor_rentabilidad_360d", "RECENCIA_BLOQUEO", "din_fuga_niv_educ", "ant_primera_lem", "TIENE_OFERTA_RIESGO_3M", "INV_MAX_SALDO_ACC_3M", "ult_deu_hip_fuera_sbif", "num_cuotas_contrato", "med6m_num_acreed_sbif", "din_auto_region", "ind_seg_auto", "Institutions_Registed_Debt_Nbr", "RATIO_PISTA_TOTAL_3M", "INV_PROM_SALDO_FM_T4_12M", "AVG_MTO_PAGOS_PAT_1M", "vd_rubro12_gourmet", "ANT_MaxSeg", "PROM_3M_MONTO_OFERTA_CCA_MES_ANT", "EVOL_deuda_con_sbif_3M_6M", "RATIO_SDAD_TOTAL_3M", "EVOL_SOW_hip_6M_12M", "AVG_MTO_3M_6M_SDAD", "ult_marg_con_bci", "MTO_MAX_AVANCES_EFECTIVO_12M", "INV_PROP_FM_CARTERA", "cargoCCT_sbif_vs_renta", "EVOL_NUM_INT_WEB_6M_12M", "fm_dolar_cash_rentabilidad_360d", "nivel_educ", "IND_GASTA_RENT_12M", "AVG_SALDO_REVOLVING_3M", "med3m_deuda_con_sbif", "INV_PROM_SALDO_FM_APV_6M", "recencia_pago_convenio", "AVG_SALDO_REVOLVING_6M", "AVG_MTO_3M_COM", "MAX_SALDO_LEM_6M", "trx_mdp_12m", "PROM_6M_MONTO_OFERTA_CCA_MES_ANT", "MTO_AVG_COMPRAS_6M_NBA", "fm_ggd_ahorro_rentabilidad_360d", "med3m_cupo_nac_lem", "MTO_AVG_COMPRAS_NAC_3M", "ant_ultimo_com", "ES_SOC_INV_BCI", "fm_dolar_cash_rentabilidad_90d", "fm_competitivo_rentabilidad_90d", "INV_MIN_SALDO_ACC_INVERTIDO_3M", "edad_hijo_mayor", "EVOL_deuda_hip_sbif_6M_12M", "RATIO_OPT_TOTAL_3M", "ind_seg_cesantia", "AVG_MTO_3M_6M_OTRO", "CANT_INT", "MAX_SALDO_LC_6M", "INV_MIN_SALDO_FM_T1_3M", "INV_MAX_SALDO_FM_INVERTIDO_6M", "INV_MIN_SALDO_FM_TNULL_3M", "INV_MAX_SALDO_DAP_INVERTIDO_12M", "INT_EMAIL", "porc_trx_ferreteriayconstruccion_12m", "ANT_MinSeg", "RATIO_PRT_TOTAL_3M", "ult_ENDEUD_SBIF", "INV_MIN_SALDO_ACC_RESCATE_3M", "cupo_sbif_vs_renta", "MAX_ABONO_CCT_1M", "med3m_cupo_disp_sbif", "MTO_TRANSF_A_SEG_6M", "porc_trx_farmacias_12m", "din_fuga_tdtc", "INV_PROM_SALDO_FM_12M", "NUM_AVG_ABONO_CCT_3M", "RATIO_SDAD_TOTAL_12M", "INV_PROM_SALDO_DAP_RESCATE_6M", "max_12m_disp_tdc_bci", "vd_profesion_moda", "n_reclamos_6m", "AVG_MTO_SIMUL_12M", "AVG_CAMPANIAS_TC_EJECUTIVO_1M", "MAX_SAL_CRE_HIP_12M", "INV_MIN_SALDO_FM_RESCATE_12M", "din_auto_suc", "INV_MAX_SALDO_FM_TNULL_3M", "ind_cons", "max_tasa_interes_cons", "ant_primer_hip", "INV_MIN_SALDO_FM_6M", "vd_comuna_deporte", "FACT_TC_CUO_MAX_12M", "RATIO_NUM_COMPRAS_1M_6M", "porc_gasto_mascotas_12m", "vd_profesion_viajes", "RATIO_OPT_TOTAL_12M", "EVOL_MTO_ABONO_CCT_3M_6M", "INV_MIN_SALDO_FM_T7_3M", "fm_ggd20_rentabilidad_30d", "ult_num_acreed_sbif", "EVOL_MTO_TAR_3M_6M_SAUTO", "evol_prom_TC_3M", "EVOL_NUM_INT_6M_12M", "EVOL_SAL_CRE_CON_6M_12M", "EVOL_MTO_TAR_3M_6M_OTRO", "RATIO_NUM_INT_1M_6M", "INV_PROM_SALDO_FM_RESCATE_12M", "CANT_HIP", "max24m_aumento_cupo", "EVOL_NUM_ABONO_CCT_6M_12M", "AVG_PAGO_CON_1M", "max_12m_marg_ldc_bci", "INV_PROM_SALDO_TOTAL_6M", "AVG_MTO_SIMUL_6M", "MTO_AVG_CARGO_CTAS_CCT_6M", "MAX_MTO_PAGO_PEL_12M", "INV_MAX_SALDO_FM_T5_6M", "NUM_AVG_COMPRAS_NAC_1M", "fm_deposito_efectivo_rentabilidad_360d", "porc_trx_isapre_12m", "EVOL_NUM_CARGO_CCT_3M_6M", "monto_PAG_munipalidad", "EVOL_SALDO_LC_3M_6M", "porc_gasto_servicios_12m", "TOTAL_OFERTA_RIESGO_MEST_ANT", "RATIO_PAGO_FACT_TC_6M", "porc_trx_deporte_12m", "ult_cup_lin_fuera_sbif", "INV_PROM_SALDO_ACC_INVERTIDO_3M", "ult_cupo_nac_lem", "fm_express_rentabilidad_30d", "aval_BR_MM", "INV_MIN_SALDO_FM_INVERTIDO_12M", "aum_estimada", "IND_GASTA_SLD_12M", "fm_gran_valor_rentabilidad_90d", "proximo_vencimiento_segauto", "ant_ultimo_dap", "MTO_AVG_CARGO_CCT_1M", "AVG_MTO_PAGOS_PAT_3M_6M", "din_fuga_eje", "vd_rubro11_gourmet", "Num_anticipos_6_meses", "max_12m_num_acreed_sbif", "MAX_MTO_PAGO_PAC_12M", "INV_MIN_SALDO_TOTAL_12M", "MTO_AVG_ABONO_CCT_3M", "capital_total_dap", "PROP", "INV_MAX_SALDO_TOTAL_6M", "AVG_MTO_12M", "MAX_SALDO_SBGNP_1M", "INV_PROM_SALDO_FM_3M", "vd_rubro11_salud", "din_fuera_eje", "EVOL_MTO_CARGO_VOL_CCT_3M_6M", "NUM_AVG_AVANCES_1M", "EVOL_MTO_TAR_3M_6M_COM", "EVOL_PAGO_PGD_3M_6M", "Ipsa_var_porcentual", "MAX_MTO_PAGO_PGD_12M", "renta_interna", "INV_PROM_SALDO_FM_T8_3M", "MAX_SAL_CRE_12M", "INV_PROM_SALDO_FM_APV_3M", "din_cons_rubroPAC", "INV_MIN_SALDO_TOTAL_3M", "AVG_SAL_CRE_3M", "RATIO_PAGO_CRE_HIP_1M_6M", "INV_PROM_SALDO_ACC_INVERTIDO_12M", "med6m_cup_lin_fuera_sbif", "INV_MAX_SALDO_DAP_3M", "SUM_NUM_PROTESTO_6M", "ind_cont_consumo_fuera", "maxsaldo12_renta", "fm_eficiente_rentabilidad_360d", "INV_MIN_SALDO_FM_T4_12M", "med6m_marg_glob_bci", "INT_CLICK_WEB", "INV_MIN_SALDO_ACC_INVERTIDO_6M", "TIENE_OFERTA_RIESGO_6M", "AVG_SAL_CRE_CON_1M", "RATIO_PAGO_CTAS_1M_6M", "EVOL_NUM_COMPRAS_NAC_6M_12M_NBA", "EVOL_MTO_TAR_3M_6M_RENT", "porc_gasto_moda_12m", "AVG_MTO_3M_6M_PISTA", "AVG_MTO_3M_6M_RENT", "comuna", "INV_MIN_SALDO_FM_T5_6M", "INV_PROM_SALDO_FM_TNULL_3M", "INV_PROM_SALDO_FM_APV_12M", "INV_MAX_SALDO_DAP_RESCATE_12M", "INV_MAX_SALDO_FM_RESCATE_12M", "INV_MIN_SALDO_DAP_12M", "PROM_3M_MONTO_OFERTA_LD_MES_ANT", "ind_seg_accid", "n_acepta_campana", "din_fuera_niv_educ", "EVOL_deuda_hip_sbif_3M_6M", "MtoUlt3Mes_SimConWeb", "MaxAnoFab_VM", "INV_MIN_SALDO_ACC_3M", "RATIO_PRT_TOTAL_12M", "NUM_AVG_INT_TC_PAGOS_6M", "AVG_SALDO_LC_6M", "porc_trx_moda_12m", "MTO_TRANSF_SI_MISMO_6M", "RATIO_inver_tot_1M_6M", "INV_PROM_SALDO_FM_INVERTIDO_12M", "MTO_MAX_COMPRAS_NAC_12M", "INV_PROM_SALDO_ACC_RESCATE_3M", "NUM_MAX_COMPRAS_NAC_3M", "AVG_MTO_12M_SAUTO", "RENTABILIDAD_FFMM_PONDERADO_90D", "AVG_MTO_3M_MOTORA", "max_12m_inver_tot", "EVOL_deuda_con_sbif_6M_12M", "ticket_prom_deporte", "INV_MAX_SALDO_TOTAL_3M", "ticket_prom_gourmet", "NUM_MAX_COMPRAS_12M_NBA", "FACT_TC_DEU_NAC_AVG_6M", "RATIO_SAL_CRE_CON_1M_6M", "MONTO_HIP", "med6m_cupo_nac_tc", "porc_trx_transporte_12m", "RATIO_SAL_CRE_1M_6M", "EVOL_MTO_TAR_3M_6M_PISTA", "max_12m_cupo_nac_tc", "EVOL_PAGO_PAC_3M_6M", "INV_MIN_SALDO_FM_3M", "IND_GASTA_EST_12M", "PROM_3M_TOTAL_OFERTA_RIESGO", "INV_PROM_SALDO_DAP_3M", "INV_MAX_SALDO_FM_T5_3M", "max_12m_deu_com_bci_sbif", "med6m_marg_con_bci", "sum12m_aumento_cupo", "vd_rubro22_deporte", "INV_MIN_SALDO_FM_T3_3M", "INV_MIN_SALDO_FM_T3_6M", "recencia_cierre_lem", "AVG_SALDO_CCT_1M", "ant_primer_dap", "MTO_MAX_AVANCES_EFECTIVO_1M", "fm_deposito_efectivo_rentabilidad_30d", "INV_PROM_SALDO_FM_T2_3M", "PROM_MONT_TRANSF_INV_12M", "RATIO_MTO_COMPRAS_1M_6M_NBA", "porc_gasto_salud_12m", "EVOL_NUM_COMPRAS_6M_12M", "EVOL_SAL_CRE_HIP_3M_6M", "med6m_deuda_con_sbif", "porc_trx_educacion_12m", "din_cons_suc", "INV_MAX_SALDO_FM_T6_12M", "PROM_6M_MONTO_OFERTA_LD_MES_ANT", "din_fuera_tdtc", "ind_cons_VcdCast", "OFERTACCACHIPUF", "din_fuga_comuna", "INV_MIN_SALDO_DAP_INVERTIDO_3M", "EVOL_MTO_CARGO_CCT_3M_6M", "INV_MAX_SALDO_TOTAL_12M", "ind_tc_no_bloq_mor", "porc_trx_restaurantes_12m", "RATIO_NUM_ABONO_CCT_1M_6M", "CANT_SIMUL_0M", "ant_primer_fmu", "MAX_SAL_CRE_CON_12M", "Tasa_FED_Porcentual", "ind_cpr", "MTO_AVG_COMPRAS_NAC_6M", "vd_profesion_deporte", "FACT_TC_CUO_AVG_6M", "din_fuera_region", "INV_MIN_SALDO_FM_12M", "AVG_SALDO_LEM_1M", "din_fuera_Int", "ind_seg_hogar", "vd_codcom2_viajes", "INV_MIN_SALDO_DAP_3M", "med6m_conscupo_sbif", "INV_MAX_SALDO_ACC_INVERTIDO_3M", "MTO_TRANSF_A_SEG_1M", "deuda_con_sbif_vs_renta", "Promedio_uso_TC_6M", "EVOL_NUM_INT_WEB_3M_6M", "vd_codcom1_gourmet", "ind_lc", "EVOL_MTO_TAR_3M_6M_SGO", "renta", "INV_MIN_SALDO_FM_RESCATE_3M", "ind_cred_vig", "MTO_AVG_ABONO_REM_CCT_1M", "RATIO_PAGO_PEL_1M_6M", "recencia_cierre_tc", "OFERTANUEVOCHIPUF", "vd_comuna_gourmet", "AVG_SALDO_NAC_1M", "num_prod_tot", "NUM_AVG_TX_TC_3M_NBA", "AVG_SALDO_CCT_3M", "MtoUlt6Mes_SimConWeb", "ES_EMPRESARIO_BASE_FUERA", "fm_eficiente_rentabilidad_90d", "EVOL_deu_hip_fuera_sbif_6M_12M", "INV_MAX_SALDO_DAP_12M", "INV_PROM_SALDO_FM_T5_3M", "RATIO_SAL_CRE_HIP_1M_6M", "AVG_MTO_12M_OTRO", "AVG_MTO_PAGO_PEL_1M", "EVOL_NUM_INT_3M_6M", "AVG_MTO_12M_SDAD", "vd_codcom1_deporte", "INV_MIN_SALDO_FM_T5_3M", "porc_trx_otros_12m", "INV_MAX_SALDO_FM_T7_12M", "antiguedad_global", "INV_PROM_SALDO_FM_T5_6M", "EVOL_inver_tot_3M_6M", "max_n_tc_vig_12m", "din_fuga_region", "AVG_SALDO_CCT_6M", "RATIO_EST_TOTAL_3M", "INV_MAX_SALDO_DAP_RESCATE_3M", "INV_MIN_SALDO_DAP_INVERTIDO_12M", "recencia_cierre_cons", "vd_codcom2_salud", "ind12m_aumento_acre_cupo", "din_cons_prof", "din_fuera_Transf", "AVG_SALDO_LC_1M", "MAX_NUM_CARGO_CCT_1M", "porc_trx_automotriz_12m", "med3m_cupo_nac_lc", "INV_MIN_SALDO_FM_T4_3M", "NUM_AVG_CARGO_CCT_6M", "vd_rubro22_viajes", "MIN_MTO_SIMUL_12M", "cupotc_vs_renta", "FACT_TC_AVG_6M", "INV_PROM_SALDO_FM_T3_12M", "din_auto_niv_educ", "CON_SEGURO_EN_RENOV", "MTO_AVG_AVANCES_EFECTIVO_6M", "evento_riesgo", "AVG_MTO_3M_OPT", "EVOL_MTO_CARGO_CTAS_CCT_3M_6M", "EVOL_MTO_ABONO_REM_CCT_3M_6M", "EVOL_cupo_disp_sbif_3M_6M", "INV_PROM_SALDO_ACC_RESCATE_12M", "INV_MAX_SALDO_DAP_RESCATE_6M", "INV_MIN_SALDO_FM_APV_6M", "NUM_MAX_COMPRAS_NAC_12M_NBA", "MAX_SALDO_CUOTAS_12M", "FACT_TC_DEU_NAC_AVG_3M_6M", "ant_primer_cons", "Mortgage_Debt_Amt", "AVG_MTO_PAGO_CTAS_6M", "med3mant_saldo_nac_tc_nba", "AVG_MTO_PAGOS_PAT_6M", "NRO_AUTOS_NEW", "ant_primer_com", "MTO_TRANSF_A_BCI_1M", "MAX_DIAS_TC_BLOQUEADA", "RATIO_FACT_TC_AVG_1M_6M", "MtoUltMes_SimConWeb", "recencia_cierre_com", "med6m_deu_hip_fuera_sbif", "porc_gasto_farmacias_12m", "AVG_MTO_12M_EST", "proximo_vencimiento_dapF", "med6m_deu_con_fuera_sbif", "med3mant_saldo_int_tc_nba", "INV_PROM_SALDO_ACC_RESCATE_6M", "INV_MAX_SALDO_FM_T6_3M", "F_SegOn", "NUM_AVG_CARGO_CCT_3M_6M", "INV_PROM_SALDO_FM_T2_12M", "COUNT_TC", "med6m_deuda_hip_sbif", "NUM_AVG_INT_TC_AVANCE_TOT_3M", "AVG_MTO_12M_OPT", "EVOL_SAL_CRE_HIP_6M_12M", "MAX_SALDO_LEM_1M", "MTO_AVG_ABONO_INV_CCT_3M", "AVG_MTO_3M_PRT", "NUM_AVG_CARGO_CCT_6M_12M", "sum24m_aumento_cupo", "INV_MAX_SALDO_FM_12M", "EVOL_MTO_TAR_3M_6M_SDAD", "din_cons_eje", "vd_rubro21_salud", "INV_MAX_SALDO_ACC_RESCATE_12M", "porc_gasto_restaurantes_12m", "RATIO_AUT_TOTAL_3M", "INV_MIN_SALDO_FM_INVERTIDO_3M", "AVG_MTO_SIMUL_1M", "INV_PROM_SALDO_FM_T8_6M", "Total_bienes_MM", "AVG_MTO_3M_6M_COM", "vd_rubro22_gourmet", "FACT_TC_DEU_NAC_AVG_1M", "EVOL_MTO_CARGO_CTAS_CCT_6M_12M", "ult_inver_tot", "RATIO_MTO_ABONO_CCT_1M_6M", "MAX_SALDO_INT_1M", "AVG_PAGO_SER_PRINC_6M", "med6mant_cupo_nac_lc", "TPM_VAR_PORCENTUAL", "RATIO_deuda_con_sbif_1M_6M", "dif_minmax_conscupo_sbif", "INV_MIN_SALDO_FM_T1_6M", "MAX_SALDO_CCT_12M", "AVG_MTO_3M_ESC", "EVOL_NUM_ABONO_CCT_3M_6M", "AVG_MTO_3M_6M_EST", "MTO_AVG_CARGO_CTAS_CCT_1M", "porc_gasto_casaydecoracion_12m", "INV_MIN_SALDO_ACC_RESCATE_12M", "ult_deuda_con_sbif", "EVOL_SOW_cupo_6M_12M", "SUM_PROP", "IND_TENENCIA_AUTO", "MTO_MAX_AVANCES_CUOTAS_3M", "monto_PAG_seguros", "med6m_inver_tot", "INV_PROM_SALDO_FM_T8_12M", "AVG_SAL_CRE_CON_6M", "porc_gasto_supermercado_12m", "RATIO_AUT_TOTAL_12M", "MTO_AVG_ABONO_REM_CCT_3M", "INV_PROM_SALDO_FM_T3_3M", "AVG_MTO_PAGO_CTAS_1M", "SowLinDisp", "aval_maxBR_MM", "NUM_AVG_COMPRAS_3M_NBA", "n_acepta_campana_6M", "INV_PROM_SALDO_ACC_6M", "SIMUL_WEB", "INV_MAX_SALDO_FM_INVERTIDO_3M", "porc_gasto_ferreteriayconstruccion_12m", "EVOL_MTO_COMPRAS_3M_6M_NBA", "INV_MIN_SALDO_FM_APV_12M", "IND_GASTA_PRT_12M", "INV_MIN_SALDO_FM_INVERTIDO_6M", "INV_MAX_SALDO_FM_T1_3M", "AVG_MTO_PAGO_PAC_6M", "EVOL_MTO_TAR_3M_6M_OPT", "EVOL_MTO_ABONO_CCT_6M_12M", "INV_MIN_SALDO_FM_T4_6M", "IND_GASTA_COM_12M", "MAX_SALDO_REVOLVING_1M", "RENTABILIDAD_FFMM_PONDERADO_360D", "N_TRANSF_INV_12M", "DeuTC_vs_cupo_6M", "RATIO_NUM_CARGO_CCT_1M_6M", "AVG_MTO_PAGO_PEL_6M", "AVG_PAGO_CRE_1M", "porc_gasto_cuidadopersonal_12m", "INV_MAX_SALDO_FM_T1_12M", "IND_PREPAGOS_TOTAL_6M", "AVG_MTO_3M_RENT", "EVOL_FACT_TC_AVG_6M_12M", "RATIO_MTO_COMPRAS_1M_6M", "EVOL_NUM_COMPRAS_6M_12M_NBA", "INV_MIN_SALDO_FM_T6_3M", "Ult36Mes_Leak", "med6m_SOW_cupo", "RATIO_SGO_TOTAL_12M", "IND_PREPAGOS_6M", "din_fuga_Transf", "INV_PROM_SALDO_FM_T1_6M", "edad", "SIMUL_EVE", "EVOL_NUM_COMPRAS_3M_6M_NBA", "prima_total_seg", "AVG_MTO_3M_6M_OPT", "din_auto_eje", "ind_dap", "dias_aper_ult_reclamo", "INV_MAX_SALDO_FM_T4_6M", "med3m_deuda_hip_sbif", "INV_MIN_SALDO_DAP_INVERTIDO_6M", "AVG_MTO_3M_6M_SAUTO", "RATIO_NUM_INT_WEB_1M_6M", "AVG_SALDO_NAC_6M", "RATIO_RENT_TOTAL_12M", "INV_MIN_SALDO_FM_T1_12M", "INV_MAX_SALDO_FM_3M", "ind_cct", "INV_MIN_SALDO_FM_TNULL_6M", "MTO_TRANSF_A_BCI_6M", "INV_PROM_SALDO_FM_T5_12M", "ind_fmu", "porc_gasto_educacion_12m", "INV_PROM_SALDO_FM_T1_3M", "vd_rubro12_moda", "antiguedad_primer_contrato", "vd_rubro22_moda", "FACT_TC_PAGO_AVG_6M", "AVG_MTO_3M_6M", "AVG_SAL_CRE_1M", "vd_codcom1_salud", "exito_camp_cons", "fm_estrategia_uf_rentabilidad_360d", "AVG_MTO_3M_SAUTO", "INV_PROM_SALDO_DAP_12M", "med3m_inver_tot", "MAX_SALDO_NAC_12M", "INV_MAX_SALDO_FM_T8_3M", "porc_trx_casaydecoracion_12m", "uso_cupo_nac_var_extra", "MAX_SALDO_REVOLVING_12M", "vd_rubro12_viajes", "INV_PROM_SALDO_FM_T2_6M", "CANT_D", "porc_trx_cuidadopersonal_12m", "EVOL_cup_lin_fuera_sbif_6M_12M", "INV_MAX_SALDO_FM_APV_3M", "MTO_AVG_ABONO_REM_CCT_6M", "MTO_AVG_COMPRAS_NAC_6M_NBA", "aval_maxBRhab", "INV_MAX_SALDO_ACC_RESCATE_6M", "EVOL_PAGO_SER_PRINC_3M_6M", "INV_PROM_SALDO_FM_T6_6M", "IPC_VAR_PORCENTUAL", "MTO_AVG_ABONO_CCT_6M", "EVOL_MTO_COMPRAS_3M_6M", "ant_ultima_tc", "EVOL_SALDO_LC_6M_12M", "med6m_deuda_mcv_sbif", "ult_deuda_hip_sbif", "FACT_TC_CUO_AVG_6M_12M", "MTO_TRANSF_1M", "INV_PROM_SALDO_FM_RESCATE_6M", "EVOL_ENDEUD_6M_12M", "INV_MIN_SALDO_ACC_RESCATE_6M", "EVOL_SALDO_LEM_3M_6M", "INV_MIN_SALDO_FM_T2_12M", "vd_comuna_salud", "INV_MIN_SALDO_FM_T3_12M", "FACT_TC_REV_AVG_6M", "INV_MIN_SALDO_ACC_INVERTIDO_12M", "porc_gasto_transporte_12m", "deuda_hip_sbif_vs_renta", "NUM_AVG_CARGO_CCT_3M", "fm_estrategia_uf_rentabilidad_90d", "din_fuga_Int", "MAX_MTO_PAGOS_PAT_12M", "sum24m_consumo1", "ant_primera_cpr", "NUM_INT_EJE_6M", "RATIO_MAX_SALDO_NAC_1M_6M", "vd_rubro11_deporte", "INV_MAX_SALDO_DAP_INVERTIDO_3M", "porc_trx_entretencion_12", "ant_primera_cct", "max_12m_marg_glob_bci", "ant_ultimo_fmu", "med6m_cupo_nac_lc", "NUM_AVG_ABONO_CCT_1M", "ant_primera_lc", "ult_cupo_nac_lc", "din_fuga_suc", "porc_gasto_gourmet_12m", "vd_profesion_salud", "EVOL_SALDO_LEM_6M_12M", "AVG_MTO_3M_OTRO", "INV_MIN_SALDO_FM_T7_6M", "MTO_MAX_COMPRAS_12M_NBA", "INV_MAX_SALDO_FM_T3_6M", "med6m_SOW_con", "AVG_MTO_12M_SGO", "INV_MAX_SALDO_ACC_INVERTIDO_12M", "vd_rubro12_deporte", "meses_faltantes_cred", "AVG_SALDO_LEM_6M", "INV_MAX_SALDO_FM_T6_6M", "med6m_cupo_nac_lem", "din_auto_tdtc", "linDispBCI", "sit_laboral", "vinculacion", "NUM_INT_EJE_1M", "AVG_MTO_3M_6M_PRT", "F_SegMP", "NUM_AVG_COMPRAS_NAC_3M", "ult_SOW_hip", "vd_comuna_viajes", "vd_rubro12_salud", "vd_comuna_moda", "ind_lem", "ult_cupo_nac_tc", "INV_PROM_SALDO_FM_TNULL_6M", "RATIO_COM_TOTAL_3M", "vd_rubro21_moda", "MTO_AVG_COMPRAS_3M_NBA", "vd_profesion_gourmet", "fm_de_personas_rentabilidad_90d", "INV_MAX_SALDO_FM_RESCATE_6M", "NUM_AVG_CARGO_CCT_TC_3M", "sum6m_aumento_cupo", "INV_MIN_SALDO_FM_T2_3M", "NUM_AVG_COMPRAS_NAC_6M", "RATIO_SLD_TOTAL_12M", "ult_deu_con_fuera_sbif", "din_cons_region", "MONTO_OFERTA_LD_MES_ANT", "porc_trx_salud_12m", "med6M_ENDEUD_SBIF", "INV_PROM_SALDO_FM_T1_12M", "edad_hijo_menor", "ant_primer_seg", "porc_trx_servicios_12m", "recencia_cierre_cct", "RATIO_MTO_PAGOS_PAT_1M_6M", "MAX_SALDO_CCT_1M", "vd_codcom1_viajes", "RATIO_deuda_hip_sbif_1M_6M", "EVOL_MTO_TAR_3M_6M_ESC", "NUM_AVG_CARGO_CCT_1M", "MTO_AVG_COMPRAS_NAC_1M", "fm_de_personas_rentabilidad_30d", "porc_trx_alimentacion_12m", "RATIO_MOTORA_TOTAL_3M", "EVOL_MTO_TAR_3M_6M_MOTORA", "porc_gasto_deporte_12m", "AVG_SAL_CRE_6M", "MTO_TRANSF_SI_MISMO_1M", "AVG_MTO_12M_RENT", "fm_ggd_ahorro_rentabilidad_30d", "MONTO_OFERTA_CCA_MES_ANT", "max_12m_cupo_nac_lem", "EVOL_cupo_nac_lc_6M_12M", "Avg6_MtoPat", "ind24m_prepago", "n_acepta_campana_3M", "din_fuga_rubroPAC", "INV_MAX_SALDO_DAP_INVERTIDO_6M", "max_6m_cupo_int_tc_nba", "ind_hip", "AVG_PAGO_SER_PRINC_1M", "INV_PROM_SALDO_ACC_12M", "INV_MIN_SALDO_FM_T8_3M", "din_fuera_prof", "INV_MAX_SALDO_ACC_6M", "fm_ggd20_rentabilidad_360d", "INV_MAX_SALDO_FM_T8_6M", "n_hijos", "INV_MIN_SALDO_FM_T6_6M", "F_SegAu", "EVOL_NUM_AVANCES_3M_6M", "din_cons_tdtc", "EVOL_MTO_CARGO_CCT_6M_12M", "EVOL_SAL_CRE_6M_12M", "med6m_cupo_disp_sbif", "din_fuera_suc", "INV_MIN_SALDO_ACC_6M", "FACT_TC_AVG_1M", "INV_PROM_SALDO_FM_T7_12M", "EVOL_PAGO_CTAS_3M_6M", "PROM_6M_MONTO_TC_MES_", "NUM_AVG_CARGO_CCT_TC_3M_NBA", "max_12m_deuda_mcv_sbif", "N_EMPRESAS_BCI", "var_tasa_mediana_dap_30d", "fm_de_personas_rentabilidad_360d", "vd_codcom2_moda", "ind_tc", "INV_PROM_SALDO_FM_INVERTIDO_3M", "RATIO_PAGO_PGD_1M_6M", "sum24m_dismin_cupo", "MTO_TRANSF_A_INV_1M", "INV_MIN_SALDO_DAP_6M", "ind_aum_cupo_fuera", "EVOL_MTO_COMPRAS_6M_12M", "RATIO_SAUTO_TOTAL_3M", "AVG_MTO_12M_PRT", "BCI_PRINC", "AVG_MTO_12M_COM", "vd_rubro11_moda", "EVOL_NUM_INT_EJE_3M_6M", "RATIO_SGO_TOTAL_3M", "porc_trx_combustible_12m", "sum12m_consumo", "INV_PROM_SALDO_ACC_INVERTIDO_6M", "ind_seg", "INV_MAX_SALDO_FM_T3_12M", "dias_resolucion_ult_reclamo", "porc_trx_gourmet_12m", "MAX_MTO_SIMUL_12M", "NUM_MAX_AVANCES_CUOTAS_12M", "DeuLC_vs_cupo_6M", "AVG_SALDO_REVOLVING_1M", "AVG_MTO_PAGO_PGD_1M", "AVG_MTO_3M_SGO", "MTO_MAX_AVANCES_EFECTIVO_6M", "INV_MAX_SALDO_FM_6M", "MAX_MTO_ABONO_REM_CCT_1M", "MAX_MTO_ABONO_REM_CCT_12M", "porc_gasto_compras_12m", "NUM_AVG_INT_TC_AVANCE_TOT_12M", "AVG_PAGO_PAC_SER_PRINC_6M", "sum24m_consumo", "INV_MIN_SALDO_FM_RESCATE_6M", "RATIO_ESC_TOTAL_3M", "IND_GASTA_MOTORA_12M", "conscupo_sbif_vs_renta", "AVG_PROP", "din_cons_Transf", "EVOL_SAL_CRE_CON_3M_6M", "MAX_TASACION", "MAX_SALDO_CCT_3M", "N_EMPRESAS_BASE_FUERA", "porc_trx_supermercado_12m", "SOL_SUC", "INV_MAX_SALDO_DAP_6M", "NUM_INT_1M", "INV_PROP_FM_T1_CARTERA", "INV_MAX_SALDO_FM_T2_3M", "RATIO_NUM_INT_EJE_1M_6M", "INV_MIN_SALDO_FM_APV_3M", "AVG_PAGO_HIP_6M", "INV_MAX_SALDO_FM_T5_12M", "ticket_prom_salud", "ult_marg_glob_bci", "max_12m_disp_ldc_bci", "INV_PROM_SALDO_DAP_INVERTIDO_6M", "EVOL_MTO_TAR_3M_6M_EST", "INV_PROM_SALDO_FM_T6_3M", "num_prod_dist", "din_fuera_rubroPAC", "INV_PROM_SALDO_FM_T3_6M", "num_pat_seg", "n_reclamos_12m", "avaluo_VM", "ultimo_vencimiento_dapF", "RATIO_cupo_disp_sbif_1M_6M", "AVG_MTO_3M", "ant_primera_tc", "recencia_cierre_dap", "vd_codcom1_moda", "AVG_SALDO_NAC_3M", "RATIO_HJOS_TOTAL_12M", "SUM_NUM_PROTESTO_1M", "NUM_MAX_COMPRAS_NAC_1M", "din_fuera_comuna", "sum24m_prepago", "din_cons_comuna", "ticket_prom_viajes", "RATIO_VIAJ_TOTAL_12M", "EVOL_inver_tot_6M_12M", "ANT_AUTO_OLD", "INV_MAX_SALDO_FM_T3_3M", "INV_MIN_SALDO_FM_T2_6M", "EVOL_PAGO_PAC_SER_PRINC_3M_6M", "AVG_MTO_3M_6M_ESC", "fm_deposito_efectivo_rentabilidad_90d", "AVG_MTO_SIMUL_3M", "IND_GASTA_OTRO_12M", "max_12m_cupo_disp_sbif", "NUM_MAX_COMPRAS_NAC_6M", "RATIO_SALDO_LEM_1M_6M", "INV_MAX_SALDO_FM_APV_12M", "AVG_MTO_SIMUL_0M", "MAX_ABONO_CCT_3M", "ult_DeuTC_vs_cupo", "EVOL_NUM_INT_EJE_6M_12M", "INV_PROM_SALDO_FM_T7_3M", "AVG_MTO_12M_MOTORA", "NUM_AVG_ABONO_CCT_6M", "vd_rubro22_salud", "NRO_TC_BLOQ", "fm_competitivo_rentabilidad_360d", "cobre_VAR_PORCENTUAL", "din_fuga_ComPAC", "AVG_MTO_12M_ESC", "Cuota_trimestral", "INV_PROM_SALDO_FM_T4_6M", "EVOL_cupo_disp_sbif_6M_12M", "porc_gasto_viajes_12m", "max_6m_cupo_nac_tc_nba", "ANT_SegAp", "fm_dolar_cash_rentabilidad_30d", "RATIO_OTRO_TOTAL_12M", "porc_trx_cultura_12m", "CANT_SIMUL_6M", "EVOL_NUM_AVANCES_6M_12M", "INV_PROM_SALDO_TOTAL_12M", "IND_GASTA_SGO_12M", "din_cons_ComPAC", "INV_MIN_SALDO_FM_T7_12M", "PROM_6M_TOTAL_OFERTA_RIESGO", "INV_PROP_DAP_CARTERA", "MAX_SALDO_LC_1M", "INV_MAX_SALDO_FM_T4_12M", "porc_gasto_automotriz_12m", "ant_ultimo_seg", "F_SegAP", "INV_PROM_SALDO_FM_6M", "MAX_SALDO_SBGNP_12M", "IND_FILTRO_RIESGO", "AVG_MTO_3M_6M_MOTORA", "ant_ultimo_cons", "FACT_TC_MAX_12M", "INV_MIN_SALDO_FM_T8_12M", "recencia_cierre_cpr", "RATIO_SALDO_LC_1M_6M", "AVG_MTO_PAGO_PAC_1M", "INV_PROM_SALDO_DAP_RESCATE_12M", "max24m_consumo", "IND_ViajeChip_3M", "NUM_MAX_COMPRAS_3M_NBA", "MTO_AVG_CARGO_CCT_3M", "exito_camp_seg", "porc_gasto_alimentacion_12m", "med3m_cupo_nac_tc", "INV_MAX_SALDO_ACC_INVERTIDO_6M", "CANT_SIMUL_1M", "n_simulacion_acciones_3M", "MAX_SALDO_NAC_1M", "MTO_TRANSF_A_INV_6M"])]

# COMMAND ----------

# MAGIC %md
# MAGIC ### Categorical columns

# COMMAND ----------

# MAGIC %md
# MAGIC #### Low-cardinality categoricals
# MAGIC Convert each low-cardinality categorical column into multiple binary columns through one-hot encoding.
# MAGIC For each input categorical column (string or numeric), the number of output columns is equal to the number of unique values in the input column.

# COMMAND ----------

from databricks.automl_runtime.sklearn import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

one_hot_imputers = []

one_hot_pipeline = Pipeline(steps=[
    ("imputers", ColumnTransformer(one_hot_imputers, remainder="passthrough")),
    ("one_hot_encoder", OneHotEncoder(handle_unknown="indicator")),
])

categorical_one_hot_transformers = [("onehot", one_hot_pipeline, ["AVG_CAMPANIAS_TC_EJECUTIVO_1M", "AVG_PAGO_PAC_SER_PRINC_1M", "AVG_PAGO_PAC_SER_PRINC_6M", "BANCA_AGRUP", "BCI_PRINC", "CANT_BANCOS", "CANT_HIP", "CANT_INT", "CANT_SIMUL_0M", "CANT_SIMUL_1M", "CANT_SIMUL_3M", "COUNT_TC", "EVOL_MTO_CARGO_CTAS_CCT_3M_6M", "EVOL_MTO_CARGO_CTAS_CCT_6M_12M", "EVOL_MTO_CARGO_VOL_CCT_3M_6M", "EVOL_MTO_CARGO_VOL_CCT_6M_12M", "EVOL_MTO_TAR_3M_6M_ESC", "EVOL_PAGO_PAC_SER_PRINC_3M_6M", "IND_FILTRO_RIESGO", "IND_PREPAGOS_PARCIAL_6M", "IND_ViajeChip_3M", "MONTO_TC_MES_ANT", "MTO_AVG_CARGO_CTAS_CCT_1M", "MTO_AVG_CARGO_CTAS_CCT_6M", "MTO_AVG_CARGO_VOL_CCT_1M", "MTO_AVG_CARGO_VOL_CCT_6M", "MTO_TRANSF_A_INV_1M", "MTO_TRANSF_A_INV_6M", "NRO_TC_BLOQ", "NUM_MAX_AVANCES_CUOTAS_12M", "N_EMPRESAS_BCI", "NumUlt6Mes_SimConErr", "Num_anticipos_6_meses", "Porcentaje_Financiamiento", "SUM_NUM_PROTESTO_1M", "SUM_NUM_PROTESTO_6M", "banca", "est_civil", "ind12m_aumento_acre_cupo", "ind24m_prepago", "ind_cct", "ind_com", "ind_cons_VcdCast", "ind_cpr", "ind_cred_vig", "ind_hip", "ind_lc", "ind_lem", "ind_seg_accid", "ind_seg_auto", "ind_seg_cesantia", "ind_seg_hogar", "ind_seg_multipro", "ind_tc", "max_n_tc_vig_12m", "n_acepta_campana", "n_acepta_campana_3M", "n_acepta_campana_6M", "n_hijos", "n_reclamos_12m", "n_reclamos_6m", "n_simulacion_acciones", "n_simulacion_acciones_3M", "n_simulacion_acciones_6M", "nivel_educ", "num_prod_dist", "sit_laboral"])]

# COMMAND ----------

from sklearn.compose import ColumnTransformer

transformers = bool_transformers + numerical_transformers + categorical_one_hot_transformers

preprocessor = ColumnTransformer(transformers, remainder="passthrough", sparse_threshold=1)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train - Validation - Test Split
# MAGIC The input data is split by AutoML into 3 sets:
# MAGIC - Train (60% of the dataset used to train the model)
# MAGIC - Validation (20% of the dataset used to tune the hyperparameters of the model)
# MAGIC - Test (20% of the dataset used to report the true performance of the model on an unseen dataset)
# MAGIC
# MAGIC `_automl_split_col_0000` contains the information of which set a given row belongs to.
# MAGIC We use this column to split the dataset into the above 3 sets. 
# MAGIC The column should not be used for training so it is dropped after split is done.

# COMMAND ----------

# AutoML completed train - validation - test split internally and used _automl_split_col_0000 to specify the set
split_train_df = df_loaded.loc[df_loaded._automl_split_col_0000 == "train"]
split_val_df = df_loaded.loc[df_loaded._automl_split_col_0000 == "val"]
split_test_df = df_loaded.loc[df_loaded._automl_split_col_0000 == "test"]

# Separate target column from features and drop _automl_split_col_0000
X_train = split_train_df.drop([target_col, "_automl_split_col_0000"], axis=1)
y_train = split_train_df[target_col]

X_val = split_val_df.drop([target_col, "_automl_split_col_0000"], axis=1)
y_val = split_val_df[target_col]

X_test = split_test_df.drop([target_col, "_automl_split_col_0000"], axis=1)
y_test = split_test_df[target_col]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train classification model
# MAGIC - Log relevant metrics to MLflow to track runs
# MAGIC - All the runs are logged under [this MLflow experiment](#mlflow/experiments/2050298146660809)
# MAGIC - Change the model parameters and re-run the training cell to log a different trial to the MLflow experiment
# MAGIC - To view the full list of tunable hyperparameters, check the output of the cell below

# COMMAND ----------

import lightgbm
from lightgbm import LGBMClassifier

help(LGBMClassifier)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Define the objective function
# MAGIC The objective function used to find optimal hyperparameters. By default, this notebook only runs
# MAGIC this function once (`max_evals=1` in the `hyperopt.fmin` invocation) with fixed hyperparameters, but
# MAGIC hyperparameters can be tuned by modifying `space`, defined below. `hyperopt.fmin` will then use this
# MAGIC function's return value to search the space to minimize the loss.

# COMMAND ----------

import mlflow
from mlflow.models import Model, infer_signature, ModelSignature
from mlflow.pyfunc import PyFuncModel
from mlflow import pyfunc
import sklearn
from sklearn import set_config
from sklearn.pipeline import Pipeline

from hyperopt import hp, tpe, fmin, STATUS_OK, Trials

# Create a separate pipeline to transform the validation dataset. This is used for early stopping.
mlflow.sklearn.autolog(disable=True)
pipeline_val = Pipeline([
    ("column_selector", col_selector),
    ("preprocessor", preprocessor),
])
pipeline_val.fit(X_train, y_train)
X_val_processed = pipeline_val.transform(X_val)

def objective(params):
  with mlflow.start_run(experiment_id="2050298146660809") as mlflow_run:
    lgbmc_classifier = LGBMClassifier(**params)

    model = Pipeline([
        ("column_selector", col_selector),
        ("preprocessor", preprocessor),
        ("classifier", lgbmc_classifier),
    ])

    # Enable automatic logging of input samples, metrics, parameters, and models
    mlflow.sklearn.autolog(
        log_input_examples=True,
        silent=True)

    model.fit(X_train, y_train, classifier__callbacks=[lightgbm.early_stopping(5), lightgbm.log_evaluation(0)], classifier__eval_set=[(X_val_processed,y_val)])

    
    # Log metrics for the training set
    mlflow_model = Model()
    pyfunc.add_to_model(mlflow_model, loader_module="mlflow.sklearn")
    pyfunc_model = PyFuncModel(model_meta=mlflow_model, model_impl=model)
    training_eval_result = mlflow.evaluate(
        model=pyfunc_model,
        data=X_train.assign(**{str(target_col):y_train}),
        targets=target_col,
        model_type="classifier",
        evaluator_config = {"log_model_explainability": False,
                            "metric_prefix": "training_" , "pos_label": 1 }
    )
    lgbmc_training_metrics = training_eval_result.metrics
    # Log metrics for the validation set
    val_eval_result = mlflow.evaluate(
        model=pyfunc_model,
        data=X_val.assign(**{str(target_col):y_val}),
        targets=target_col,
        model_type="classifier",
        evaluator_config = {"log_model_explainability": False,
                            "metric_prefix": "val_" , "pos_label": 1 }
    )
    lgbmc_val_metrics = val_eval_result.metrics
    # Log metrics for the test set
    test_eval_result = mlflow.evaluate(
        model=pyfunc_model,
        data=X_test.assign(**{str(target_col):y_test}),
        targets=target_col,
        model_type="classifier",
        evaluator_config = {"log_model_explainability": False,
                            "metric_prefix": "test_" , "pos_label": 1 }
    )
    lgbmc_test_metrics = test_eval_result.metrics

    loss = -lgbmc_val_metrics["val_f1_score"]

    # Truncate metric key names so they can be displayed together
    lgbmc_val_metrics = {k.replace("val_", ""): v for k, v in lgbmc_val_metrics.items()}
    lgbmc_test_metrics = {k.replace("test_", ""): v for k, v in lgbmc_test_metrics.items()}

    return {
      "loss": loss,
      "status": STATUS_OK,
      "val_metrics": lgbmc_val_metrics,
      "test_metrics": lgbmc_test_metrics,
      "model": model,
      "run": mlflow_run,
    }

# COMMAND ----------

# MAGIC %md
# MAGIC ### Configure the hyperparameter search space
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
  "colsample_bytree": 0.7787198074601263,
  "lambda_l1": 0.17877549107216587,
  "lambda_l2": 25.61540232112947,
  "learning_rate": 2.0644947674182967,
  "max_bin": 82,
  "max_depth": 12,
  "min_child_samples": 59,
  "n_estimators": 93,
  "num_leaves": 456,
  "path_smooth": 57.97368487348334,
  "subsample": 0.7494095483326045,
  "random_state": 341673251,
}

# COMMAND ----------

# MAGIC %md
# MAGIC ### Run trials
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

trials = Trials()
fmin(objective,
     space=space,
     algo=tpe.suggest,
     max_evals=1,  # Increase this when widening the hyperparameter search space.
     trials=trials)

best_result = trials.best_trial["result"]
model = best_result["model"]
mlflow_run = best_result["run"]

display(
  pd.DataFrame(
    [best_result["val_metrics"], best_result["test_metrics"]],
    index=["validation", "test"]))

set_config(display="diagram")
model

# COMMAND ----------

# MAGIC %md
# MAGIC ### Patch pandas version in logged model
# MAGIC
# MAGIC Ensures that model serving uses the same version of pandas that was used to train the model.

# COMMAND ----------

import mlflow
import os
import shutil
import tempfile
import yaml

run_id = mlflow_run.info.run_id

# Set up a local dir for downloading the artifacts.
tmp_dir = str(tempfile.TemporaryDirectory())
os.makedirs(tmp_dir)

client = mlflow.tracking.MlflowClient()

# Fix conda.yaml
conda_file_path = mlflow.artifacts.download_artifacts(artifact_uri=f"runs:/{run_id}/model/conda.yaml", dst_path=tmp_dir)
with open(conda_file_path) as f:
  conda_libs = yaml.load(f, Loader=yaml.FullLoader)
pandas_lib_exists = any([lib.startswith("pandas==") for lib in conda_libs["dependencies"][-1]["pip"]])
if not pandas_lib_exists:
  print("Adding pandas dependency to conda.yaml")
  conda_libs["dependencies"][-1]["pip"].append(f"pandas=={pd.__version__}")

  with open(f"{tmp_dir}/conda.yaml", "w") as f:
    f.write(yaml.dump(conda_libs))
  client.log_artifact(run_id=run_id, local_path=conda_file_path, artifact_path="model")

# Fix requirements.txt
venv_file_path = mlflow.artifacts.download_artifacts(artifact_uri=f"runs:/{run_id}/model/requirements.txt", dst_path=tmp_dir)
with open(venv_file_path) as f:
  venv_libs = f.readlines()
venv_libs = [lib.strip() for lib in venv_libs]
pandas_lib_exists = any([lib.startswith("pandas==") for lib in venv_libs])
if not pandas_lib_exists:
  print("Adding pandas dependency to requirements.txt")
  venv_libs.append(f"pandas=={pd.__version__}")

  with open(f"{tmp_dir}/requirements.txt", "w") as f:
    f.write("\n".join(venv_libs))
  client.log_artifact(run_id=run_id, local_path=venv_file_path, artifact_path="model")

shutil.rmtree(tmp_dir)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature importance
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

# Set this flag to True and re-run the notebook to see the SHAP plots
shap_enabled = True

# COMMAND ----------

if shap_enabled:
    mlflow.autolog(disable=True)
    mlflow.sklearn.autolog(disable=True)
    from shap import KernelExplainer, summary_plot
    # SHAP cannot explain models using data with nulls.
    # To enable SHAP to succeed, both the background data and examples to explain are imputed with the mode (most frequent values).
    mode = X_train.mode().iloc[0]

    # Sample background data for SHAP Explainer. Increase the sample size to reduce variance.
    train_sample = X_train.sample(n=min(100, X_train.shape[0]), random_state=341673251).fillna(mode)

    # Sample some rows from the validation set to explain. Increase the sample size for more thorough results.
    example = X_val.sample(n=min(100, X_val.shape[0]), random_state=341673251).fillna(mode)

    # Use Kernel SHAP to explain feature importance on the sampled rows from the validation set.
    predict = lambda x: model.predict(pd.DataFrame(x, columns=X_train.columns))
    explainer = KernelExplainer(predict, train_sample, link="identity")
    shap_values = explainer.shap_values(example, l1_reg=False, nsamples=500)
    summary_plot(shap_values, example, class_names=model.classes_)

# COMMAND ----------

df_shap_values = pd.DataFrame(shap_values, columns = X_train.columns)

# Cálculo de los valores absolutos en varianza
df_shap_values_abs = df_shap_values.abs()

# Cálculo del total de varianza
total_var = df_shap_values_abs.sum().sum()

# DataFrame final con características y valores shap
df_final = (df_shap_values_abs.sum() / total_var).reset_index() 
df_final.columns = ["Feature", "Shap_Value"]

# Filtrar por los features que contribuyen a más del 0.1% de la varianza total
df_final = df_final[df_final["Shap_Value"] > 0.001]

# Resultado
df_final.sort_values(by="Shap_Value", ascending=False)

# COMMAND ----------

# Primero, convierte tu DataFrame de Pandas a PySpark
df_spark = spark.createDataFrame(df_final)

# Ahora, guárdalo como una tabla Delta
df_spark.write.format("delta").saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_SHAP_VALUES")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_SHAP_VALUES

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   * 
# MAGIC from 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_SHAP_VALUES shap
# MAGIC where LEFT(trim(shap.Feature), 3) = 'INV'

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_AUTO_ML

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_AUTO_ML

# COMMAND ----------

# MAGIC %md
# MAGIC ##Data Profiling Columnas INV

# COMMAND ----------

# Obten un listado de las columnas que comienzan con "INV"
df = spark.sql("""SELECT * FROM dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_AUTO_ML WHERE FECHA_REF>=202001""")

# COMMAND ----------

from pyspark.sql.functions import col, sum, isnull, lit, when

inv_columns = [c for c in df.columns if c.startswith("INV")]

# Crear listas vacías para almacenar los resultados
column_list = []
distinct_values_list = []
null_values_list = []
zero_values_list = []
hundred_values_list = []

# Someter todas las columnas que comienzan con "INV" a tratamiento
for c in inv_columns:
    # Contar los valores distintos
    distinct_values = df_inv.agg({c: "count"}).collect()[0][0]
    distinct_values_list.append(distinct_values)
    
    # Contar los valores nulos
    null_values = df_inv.filter(col(c).isNull()).count()
    null_values_list.append(null_values)

    # Contar los ceros 
    zero_values = df_inv.filter(col(c) == 0).count()
    zero_values_list.append(zero_values)

    # Contar los cientos
    hundred_values = df_inv.filter(col(c) == 100).count()
    hundred_values_list.append(hundred_values)

    # Agregar el nombre de la columna a la lista
    column_list.append(c)

# Crear un DataFrame con los resultados obtenidos
results_df = spark.createDataFrame(zip(column_list, distinct_values_list, null_values_list, zero_values_list, hundred_values_list), ["Columna", "Valores_Distintos", "Nulos", "Ceros", "Cientos"])


# COMMAND ----------

from pyspark.sql import functions as F
results_df = results_df.withColumn('Prop_ceros', 
                                   F.col('Ceros') / F.col('Valores_Distintos'))
results_df.display()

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

"""
# model_uri for the generated model
print(f"runs:/{ mlflow_run.info.run_id }/model")""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Confusion matrix, ROC and Precision-Recall curves for validation data
# MAGIC
# MAGIC We show the confusion matrix, ROC and Precision-Recall curves of the model on the validation data.
# MAGIC
# MAGIC For the plots evaluated on the training and the test data, check the artifacts on the MLflow run page.

# COMMAND ----------

"""# Click the link to see the MLflow run page
displayHTML(f"<a href=#mlflow/experiments/2050298146660809/runs/{ mlflow_run.info.run_id }/artifactPath/model> Link to model run page </a>")"""

# COMMAND ----------

"""import uuid
from IPython.display import Image

# Create temp directory to download MLflow model artifact
eval_temp_dir = os.path.join(os.environ["SPARK_LOCAL_DIRS"], "tmp", str(uuid.uuid4())[:8])
os.makedirs(eval_temp_dir, exist_ok=True)

# Download the artifact
eval_path = mlflow.artifacts.download_artifacts(run_id=mlflow_run.info.run_id, dst_path=eval_temp_dir)"""

# COMMAND ----------

# MAGIC %md
# MAGIC ### Confusion matrix for validation dataset

# COMMAND ----------

"""eval_confusion_matrix_path = os.path.join(eval_path, "val_confusion_matrix.png")
display(Image(filename=eval_confusion_matrix_path))"""

# COMMAND ----------

# MAGIC %md
# MAGIC ### ROC curve for validation dataset

# COMMAND ----------

"""eval_roc_curve_path = os.path.join(eval_path, "val_roc_curve_plot.png")
display(Image(filename=eval_roc_curve_path))"""

# COMMAND ----------

# MAGIC %md
# MAGIC ### Precision-Recall curve for validation dataset

# COMMAND ----------

"""eval_pr_curve_path = os.path.join(eval_path, "val_precision_recall_curve_plot.png")
display(Image(filename=eval_pr_curve_path))"""