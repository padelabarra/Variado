# Databricks notebook source
# MAGIC %md
# MAGIC ## a. Lectura
# MAGIC **Codigo de construccion del tablon:**
# MAGIC https://bitbucket.org/bancocreditoeinversiones/analytics_inversiones/src/devel/Espacios_Personales/pdelabo/Proyectos/02_SE_BPR/07_SE_TablonVinculacion.sql

# COMMAND ----------

tablon = """
SELECT * FROM DL_BP_BPriv.T_AI_BP_SE_VINCULACION
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", tablon) \
    .option("user", 'pdelabo') \
    .option("password", 'teradata') \
    .option("numPartitions", 8) \
    .load()

df.createOrReplaceTempView("t_pdlb_bpr_vinculacion")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_se_bpr_principalidad as ( 
# MAGIC select
# MAGIC   cabecera,
# MAGIC   periodo_ref,
# MAGIC   sum(mto_trx_bci_p)  as mto_trx_p_bci_hh,
# MAGIC   sum(mto_trx_bci_r)  as mto_trx_r_bci_hh,
# MAGIC   sum(mto_trx_otro_p) as mto_trx_p_bci,
# MAGIC   sum(mto_trx_otro_r) as mto_trx_r_bci,
# MAGIC   sum(mto_trx_bci_p) /  (sum(COALESCE(mto_trx_otro_p, 0)) + sum(COALESCE(mto_trx_bci_p, 0)) + 1) as sow_hh_p,
# MAGIC   sum(mto_trx_bci_r) /  (sum(COALESCE(mto_trx_otro_r, 0)) + sum(COALESCE(mto_trx_bci_r, 0)) + 1) as sow_hh_r,
# MAGIC   SUM(COALESCE(prin.is_ppal, 0)) as n_principal
# MAGIC from analytics_inversiones.I_AI_BP_PRINCIPALIDAD_EVERYDAY_BANKING prin
# MAGIC group by 1, 2
# MAGIC );

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE analytics_inversiones.T_PDLB as (
# MAGIC SELECT
# MAGIC     -- Target
# MAGIC     Te_periodo_ref                         as Target_Periodo
# MAGIC     ,Td_cabecera                           as Target_Cabecera
# MAGIC     ,Tc_banquero                           as Target_Banquero
# MAGIC     ,CASE 
# MAGIC     WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
# MAGIC     ELSE -1 * log10(ABS(Td_INR_12m))
# MAGIC     END                   as Target_INR
# MAGIC     ,CASE 
# MAGIC       WHEN COALESCE(Td_margen_bruto_12m, 0) >= 0 THEN log10(COALESCE(Td_margen_bruto_12m, 0)+1)
# MAGIC       ELSE -1 * log10(ABS(Td_margen_bruto_12m))
# MAGIC     END                   as Target_MB
# MAGIC     ,log10(Td_aum_bci+1)                     as Target_AUM
# MAGIC     ,Tc_segmento                             as Target_Segmento
# MAGIC     ,cast(principalidad.n_principal as int)               as Principalidad
# MAGIC     --/* ***************************************************************************
# MAGIC     --**             INR			**
# MAGIC     --******************************************************************************
# MAGIC     ,CASE 
# MAGIC         WHEN COALESCE(Td_gasto_riesgo_12m, 0) >= 0 THEN log10(COALESCE(Td_gasto_riesgo_12m, 0)+1)
# MAGIC         ELSE -1 * log10(ABS(Td_gasto_riesgo_12m))
# MAGIC      END               as Td_gasto_riesgo 
# MAGIC
# MAGIC     --/* ***************************************************************************
# MAGIC     --**             Estructurales			**
# MAGIC     --******************************************************************************
# MAGIC     ,Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn
# MAGIC     ,(Te_relacionado_pn + Te_relacionado_pj) / (Td_n_pn + Td_n_pj) as Td_porc_rel
# MAGIC     ,Td_n_pj + Td_n_pn as Te_n_hh
# MAGIC     
# MAGIC     --/* ***************************************************************************
# MAGIC     --**             productos financieros			**
# MAGIC     --******************************************************************************
# MAGIC     -- Transaccionales
# MAGIC     ,CASE 
# MAGIC         WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 
# MAGIC     END  +
# MAGIC     CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END  +
# MAGIC     CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
# MAGIC     CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
# MAGIC     CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   +
# MAGIC     CASE WHEN Td_n_tef > 0 THEN 1 ELSE 0 END   +
# MAGIC     -- Inversiones
# MAGIC     CASE WHEN Td_n_dap > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Td_n_cdb > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Td_n_ffmm > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Te_inr_inv_derivados > 0 THEN 1 ELSE 0 END +
# MAGIC     -- Dueda 
# MAGIC     CASE WHEN Td_deuda_bci_cons_avg3m > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Td_deuda_bci_hip_avg3m > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Td_deuda_bci_com_avg3m > 0 THEN 1 ELSE 0 END +
# MAGIC     -- Saldos 
# MAGIC     CASE WHEN Td_n_saldo_ccx > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Td_n_saldo_vista > 0 THEN 1 ELSE 0 END +
# MAGIC     -- Tarjetas
# MAGIC     CASE WHEN Td_num_trx_td_12m > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Td_num_trx_tc_12m > 0 THEN 1 ELSE 0 END +
# MAGIC     -- Internacional
# MAGIC     CASE WHEN Td_monto_emi_inst_fin_odp > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Td_volumen_mesa_12m > 0 THEN 1 ELSE 0 END +
# MAGIC     --Otros
# MAGIC     CASE WHEN Te_inr_leas_fact > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Te_inr_seguros > 0 THEN 1 ELSE 0 END
# MAGIC     AS Td_n_prod_fin
# MAGIC     --/* ***************************************************************************
# MAGIC     --**             Deuda			**
# MAGIC     --******************************************************************************
# MAGIC     ,log10(pca.Td_deuda_sf_avg3m*1000+1)  as Td_deuda_sf_avg3m
# MAGIC     ,pca.Td_deuda_bci_avg3m / (pca.Td_deuda_sf_avg3m + 1) as Td_porc_sow
# MAGIC     --/* ***************************************************************************
# MAGIC     --**             Inversiones			**
# MAGIC     --******************************************************************************
# MAGIC     ,log10(pca.Td_aum_bci+1)    as Td_aum_bci
# MAGIC     ,CASE WHEN pca.Td_inv_dap_avg12m > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN pca.Td_inv_ffmm_avg12m > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN pca.Td_inv_cdb_avg12m > 0 THEN 1 ELSE 0 END + 
# MAGIC     case when pca.Te_inr_inv_derivados > 0 THEN 1 ELSE 0 END as Te_n_inv
# MAGIC     --/* ***************************************************************************
# MAGIC     --**             Internacional			**
# MAGIC     --******************************************************************************
# MAGIC     ,log10(pca.Td_volumen_mesa_12m+1)    as Td_volumen_mesa_12m
# MAGIC     --/* ***************************************************************************
# MAGIC     --**             Riqueza **
# MAGIC     --******************************************************************************
# MAGIC     ,log10(Td_bbrr_avg3m * 1000 + Td_veh_avg_3m * 1000 + 1) as Te_patrimonio
# MAGIC     --/* ***************************************************************************
# MAGIC     --**             Principalidad en su utilización del día-día **
# MAGIC     --******************************************************************************
# MAGIC     ,log10((Td_monto_trx_tc + Td_monto_trx_td+  pca.Td_monto_tef_12m + pca.Td_monto_lbtr_12m + pca.Te_monto_chq_cargo_12m + pca.Td_monto_odp_emi_12m + pca.Te_monto_chq_cargo_12m + pca.Td_monto_vvta_emi_12m + pca.Te_monto_trnf_div_emi_12m + pca.Te_monto_trnf_prv_emi_12m + pca.Te_monto_trnf_pen_emi_12m + pca.Te_monto_trnf_otr_emi_12m + pca.Te_monto_trnf_rem_emi_12m + 
# MAGIC     1) ) as Te_monto_prod_trx_emi_12m_avg
# MAGIC     ,CASE 
# MAGIC       WHEN COALESCE(Td_saldo_mn_avg3m, 0) + COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 
# MAGIC         THEN log10(ABS(COALESCE(Td_saldo_mn_avg3m, 0) + COALESCE(Td_saldo_mx_avg3m, 0) + 1))
# MAGIC       ELSE 
# MAGIC       log10(ABS(COALESCE(Td_saldo_mn_avg3m, 0) + COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
# MAGIC     END  as Td_saldo_vista
# MAGIC     ,log10(principalidad.mto_trx_p_bci_hh+1) as Td_mto_trx_p_bci
# MAGIC     ,log10(principalidad.mto_trx_r_bci_hh+1) as Td_mto_trx_r_bci
# MAGIC     ,principalidad.sow_hh_p
# MAGIC     ,principalidad.sow_hh_r
# MAGIC
# MAGIC     --/* ***************************************************************************
# MAGIC     --**             Interacciones con el banco **
# MAGIC     --******************************************************************************
# MAGIC     ,(pca.Td_n_inter_remotas + pca.Td_n_inter_presencial) as Td_n_inter
# MAGIC   from analytics_inversiones.t_pdlb_vinculacion_bpr pca
# MAGIC   left join analytics_inversiones.t_pdlb_se_bpr_principalidad principalidad
# MAGIC     on principalidad.cabecera = pca.Td_cabecera
# MAGIC     and principalidad.periodo_ref = pca.Te_periodo_ref 
# MAGIC );

# COMMAND ----------

# MAGIC %md
# MAGIC ###i. Creacion de la Tabla

# COMMAND ----------

# MAGIC %md
# MAGIC ###ii. Creacion datos

# COMMAND ----------

sdf = spark.sql("""select * from analytics_inversiones.t_pdlb_vinculacion_tablon_bpr""")
sdf.display()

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
    .option("password", 'Bci2024.') \
    .option("numPartitions", 8) \
    .load()

df.write\
  .format("parquet")\
  .mode("overwrite")\
  .saveAsTable("analytics_inversiones.t_pdlb_wm_cabeceras_bpr")