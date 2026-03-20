# Databricks notebook source
# MAGIC %md
# MAGIC #Segmentación Estratégica BPR
# MAGIC Activo que toma el tablon de características a nivel household y con ello crea un **INR Potencial** para cada cliente dado su segmento. <br>
# MAGIC **Consideraciones:**<br>
# MAGIC 1. Clientes sin segmento se consideran como afluentes.
# MAGIC 2. Se generan tiers para cada variable por segmento **una única vez en el año**, y con ello se generaran los potenciales por variable para cada segmento.
# MAGIC 3. El modelo se usa para predecir un único **INR Potencial** (al igual que potenciales por variable) para cada año. Es una sola vez en el año, para no variar potenciales mes-a-mes y por ende hacer que la métrica de medición se auto-ajuste.
# MAGIC 4. Se entrena el modelo con data una ventana de 6 meses.
# MAGIC
# MAGIC **Este es el proceso que corresponde a crear los datos en databricks**
# MAGIC

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC # Librerias

# COMMAND ----------

from pyspark.sql.types import DecimalType
from datetime import datetime as dt
from pyspark.sql.functions import col

# COMMAND ----------

# MAGIC %md
# MAGIC # Funciones

# COMMAND ----------

# MAGIC %run ../MLOps/Custom_functions

# COMMAND ----------

# MAGIC %md
# MAGIC # Parámetros

# COMMAND ----------

# Parametro desde el Airflow
dbutils.widgets.removeAll()
dbutils.widgets.text("BD_BP", "")
dbutils.widgets.text("BD_TEMP_BP", "")
dbutils.widgets.text("airflow_ds", "")
dbutils.widgets.text("databricks_slv_db", "")
dbutils.widgets.text("databricks_gld_db", "")

# COMMAND ----------

# Parametro desde el Airflow
bd_analytics = dbutils.widgets.get("BD_BP").upper()
bd_temp_analytics = dbutils.widgets.get("BD_TEMP_BP").upper()
airflow_ds = dbutils.widgets.get("DB_DATE").upper()
databricks_slv_db ="prd_slv_da_analytics_inversiones"
databricks_gld_db = "prd_gld_da_analytics_inversiones"

# Periodo ref
if airflow_ds != "":
    fecha = dt.strptime(airflow_ds, '%Y-%m-%d')
    periodo_ref = int(fecha.strftime('%Y%m'))

print(bd_analytics)
print(bd_temp_analytics)
print(airflow_ds)
print(periodo_ref)
print(databricks_slv_db)
print(databricks_gld_db)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Modo SQL

# COMMAND ----------

spark.conf.set('databricks.slv_db',databricks_slv_db)
spark.conf.set('databricks.gld_db',databricks_gld_db)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Validación

# COMMAND ----------

if(isEmptyParamV2(bd_analytics)) :
  raise Exception(f"Parámetro bd_analytics")
if(isEmptyParamV2(bd_temp_analytics)) :
  raise Exception(f"Parámetro bd_temp_analytics")
if(isEmptyParamV2(airflow_ds)) :
  raise Exception(f"Parámetro airflow_ds")
if(isEmptyParamV2(periodo_ref)) :
  raise Exception(f"Parámetro periodo_ref")

# COMMAND ----------

# MAGIC %md
# MAGIC # Teradata

# COMMAND ----------

# MAGIC %md
# MAGIC ### Credenciales

# COMMAND ----------

user_td = dbutils.secrets.get('teradata_pro','user') 
pass_td = dbutils.secrets.get('teradata_pro','password')

# COMMAND ----------

# MAGIC %md
# MAGIC # Proceso
# MAGIC **Codigo de construccion del tablon en DataBricks:**
# MAGIC https://bitbucket.org/bancocreditoeinversiones/analytics_inversiones/src/devel/Espacios_Personales/pdelabo/Proyectos/02_SE_BPR/07_SE_TablonVinculacion.sql

# COMMAND ----------

# MAGIC %md
# MAGIC ### Traemos los datos desde Teradata

# COMMAND ----------

tablon = f"""
            SELECT 
                * 
            FROM 
                {bd_analytics}.I_AI_BP_SE_VINCULACION_HIST
            WHERE 
                Ie_periodo_ref = {periodo_ref}
            """
tablon = f"""SELECT * FROM {bd_temp_analytics}.T_AI_BP_SE_VINCULACION"""
dataframe_teradata = getDataFromTeratada(tablon, user_td, pass_td)

# COMMAND ----------

print(dataframe_teradata.count())

# COMMAND ----------

tabla_delta_nombre = f"{databricks_slv_db}.T_AI_BP_SE_VINCULACION"
print(tabla_delta_nombre)

# COMMAND ----------

dataframe_teradata.write.mode("overwrite").option("overwriteSchema", "true").format("delta").saveAsTable(tabla_delta_nombre)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Principalidad
# MAGIC Este PaP esta pendiente por Hans, copie mientras tanto la data disponible

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace table ${databricks.slv_db}.T_AI_BP_SE_PRINCIPALIDAD as ( 
# MAGIC select
# MAGIC   ie_cabecera              as Te_cabecera
# MAGIC   ,ie_periodo_ref          as Te_periodo_ref
# MAGIC   ,sum(id_mto_trx_bci_p)   as Te_mto_trx_p_bci_hh
# MAGIC   ,sum(id_mto_trx_bci_r)   as Te_mto_trx_r_bci_hh
# MAGIC   ,sum(id_mto_trx_otro_p)  as Te_mto_trx_p_bci
# MAGIC   ,sum(id_mto_trx_otro_r)  as Te_mto_trx_r_bci
# MAGIC   ,sum(id_mto_trx_bci_p) /  (sum(COALESCE(id_mto_trx_otro_p, 0)) + sum(COALESCE(id_mto_trx_bci_p, 0)) + 1) as Td_sow_hh_p
# MAGIC   ,sum(id_mto_trx_bci_r) /  (sum(COALESCE(id_mto_trx_otro_r, 0)) + sum(COALESCE(id_mto_trx_bci_r, 0)) + 1) as Td_sow_hh_r
# MAGIC   ,SUM(COALESCE(prin.ie_is_ppal, 0)) as Te_n_principal
# MAGIC FROM ${databricks.gld_db}.I_AI_BP_PRINCIPALIDAD_EVERYDAY_BANKING_HIST prin
# MAGIC GROUP BY
# MAGIC   Te_cabecera
# MAGIC   ,Te_periodo_ref
# MAGIC );

# COMMAND ----------

# MAGIC %md
# MAGIC ###Datos que se usaran

# COMMAND ----------

# Re-proceso
query_delta = f"DELETE FROM {databricks_gld_db}.I_AI_BPR_SE_VINCULACION_FEATURES_HIST WHERE Ie_periodo_ref = {periodo_ref}"
print(query_delta)

# COMMAND ----------

spark.sql(query_delta)

# COMMAND ----------

# MAGIC %sql
# MAGIC INSERT INTO TABLE ${databricks.gld_db}.I_AI_BPR_SE_VINCULACION_FEATURES_HIST
# MAGIC SELECT
# MAGIC     -- Target
# MAGIC     Ie_periodo_ref    as Ie_periodo_ref
# MAGIC     ,Id_cabecera      as Id_cabecera
# MAGIC     ,Ic_banquero      as Ic_banquero
# MAGIC     ,Ic_segmento      as Ic_segmento
# MAGIC     , CASE 
# MAGIC         WHEN COALESCE(Id_INR_12m, 0) >= 0 
# MAGIC           THEN log10(COALESCE(Id_INR_12m, 0)+1)
# MAGIC         ELSE -1 * log10(ABS(Id_INR_12m))
# MAGIC         END                                                            as Id_inr_12m
# MAGIC     , CASE 
# MAGIC         WHEN COALESCE(Id_margen_bruto_12m, 0) >= 0 
# MAGIC           THEN log10(COALESCE(Id_margen_bruto_12m, 0)+1)
# MAGIC         ELSE -1 * log10(ABS(Id_margen_bruto_12m))
# MAGIC       END                                                               as I_mb_12m
# MAGIC     ,log10(Id_aum_bci+1)                                                as Id_aum
# MAGIC     ,cast(principalidad.Te_n_principal as int)                          as Ie_principalidad
# MAGIC     ,CASE 
# MAGIC         WHEN COALESCE(Id_gasto_riesgo_12m, 0) >= 0 THEN log10(COALESCE(Id_gasto_riesgo_12m, 0)+1)
# MAGIC         ELSE -1 * log10(ABS(Id_gasto_riesgo_12m))
# MAGIC      END                                                                  as Id_gasto_riesgo 
# MAGIC
# MAGIC     --/* ***************** Estructurales ********************************
# MAGIC     , Id_n_pn / (Id_n_pn + Id_n_pj)                                       as Id_porc_pn
# MAGIC     , (Ie_relacionado_pn + Ie_relacionado_pj) / (Id_n_pn + Id_n_pj)       as Id_porc_rel
# MAGIC     , Id_n_pj + Id_n_pn                                                   as Ie_n_hh
# MAGIC
# MAGIC     --/* ***************** Productos Financieros *************************
# MAGIC     -- Transaccionales
# MAGIC     ,
# MAGIC     CASE 
# MAGIC         WHEN Ie_num_trnf_otr_emi_12m + Ie_num_trnf_pen_emi_12m + Ie_num_trnf_prv_emi_12m + Ie_num_trnf_div_emi_12m + Ie_num_trnf_rem_emi_12m > 0 THEN 1 
# MAGIC         ELSE 0 
# MAGIC       END  +
# MAGIC     CASE WHEN Ie_num_chq_cargo_12m > 0  THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_num_lbtr_12m > 0       THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_num_odp_emi_12m > 0    THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_num_vvta_emi_12m > 0   THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_n_tef > 0              THEN 1 ELSE 0 END +
# MAGIC     -- Inversiones
# MAGIC     CASE WHEN Id_n_dap > 0              THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_n_cdb > 0              THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_n_ffmm > 0             THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Ie_inr_inv_derivados > 0  THEN 1 ELSE 0 END +
# MAGIC     -- Dueda 
# MAGIC     CASE WHEN Id_deuda_bci_cons_avg3m > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_deuda_bci_hip_avg3m > 0  THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_deuda_bci_com_avg3m > 0  THEN 1 ELSE 0 END +
# MAGIC     -- Saldos 
# MAGIC     CASE WHEN Id_n_saldo_ccx > 0          THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_n_saldo_vista > 0        THEN 1 ELSE 0 END +
# MAGIC     -- Tarjetas
# MAGIC     CASE WHEN Id_num_trx_td_12m > 0       THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_num_trx_tc_12m > 0       THEN 1 ELSE 0 END +
# MAGIC     -- Internacional
# MAGIC     CASE WHEN Id_monto_emi_inst_fin_odp > 0 THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Id_volumen_mesa_12m > 0       THEN 1 ELSE 0 END +
# MAGIC     --Otros
# MAGIC     CASE WHEN Ie_inr_leas_fact > 0          THEN 1 ELSE 0 END +
# MAGIC     CASE WHEN Ie_inr_seguros > 0            THEN 1 ELSE 0 END     AS Ie_n_prod_fin
# MAGIC     --/******************* Deuda *************************
# MAGIC     ,log10(Id_deuda_sf_avg3m*1000+1)                              AS Id_deuda_sf_avg3m
# MAGIC     ,Id_deuda_bci_avg3m / (Id_deuda_sf_avg3m + 1)                 AS Id_porc_sow
# MAGIC     --/******************* Inversiones *************************
# MAGIC     ,log10(Id_aum_bci+1)                                          AS Id_aum_bci
# MAGIC     , CASE WHEN Id_inv_dap_avg12m > 0     THEN 1 ELSE 0 END +
# MAGIC       CASE WHEN Id_inv_ffmm_avg12m > 0    THEN 1 ELSE 0 END +
# MAGIC       CASE WHEN Id_inv_cdb_avg12m > 0     THEN 1 ELSE 0 END + 
# MAGIC       CASE WHEN Ie_inr_inv_derivados > 0  THEN 1 ELSE 0 END       AS Ie_n_inv
# MAGIC     --/******************* Volumen Mesa Dinero *************************
# MAGIC     ,log10(Id_volumen_mesa_12m+1)                                 AS Id_volumen_mesa_12m
# MAGIC     --/******************* Riqueza *************************
# MAGIC     ,log10(Id_bbrr_avg3m * 1000 + Id_veh_avg_3m * 1000 + 1)       AS Id_patrimonio
# MAGIC     --/******************* Monto Transaccionado *************************
# MAGIC     ,CASE 
# MAGIC       WHEN COALESCE(Id_saldo_mn_avg3m, 0) + COALESCE(Id_saldo_mx_avg3m, 0) + 1 > 0 
# MAGIC         THEN log10(ABS(COALESCE(Id_saldo_mn_avg3m, 0) + COALESCE(Id_saldo_mx_avg3m, 0) + 1))
# MAGIC       ELSE log10(ABS(COALESCE(Id_saldo_mn_avg3m, 0) + COALESCE(Id_saldo_mx_avg3m, 0) + 1)) * -1 
# MAGIC     END                                                           AS Id_saldo_vista
# MAGIC     ,log10(principalidad.Te_mto_trx_p_bci+1)                      AS Id_mto_trx_p_bci
# MAGIC     ,log10(principalidad.Te_mto_trx_r_bci+1)                      AS Id_mto_trx_r_bci
# MAGIC     ,principalidad.Td_sow_hh_p                                    AS Id_sow_hh_p
# MAGIC     ,principalidad.Td_sow_hh_r                                    AS Id_sow_hh_r
# MAGIC     --/******************* Interacciones *************************
# MAGIC     ,(Id_n_inter_remotas + Id_n_inter_presencial)                 AS Id_n_inter
# MAGIC   FROM 
# MAGIC     ${databricks.slv_db}.T_AI_BP_SE_VINCULACION features
# MAGIC   left join ${databricks.slv_db}.T_AI_BP_SE_PRINCIPALIDAD principalidad
# MAGIC     on features.Id_cabecera = principalidad.Te_cabecera
# MAGIC     and features.Ie_periodo_ref= principalidad.Te_periodo_ref
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC # Delete SILVER

# COMMAND ----------

# MAGIC %sql
# MAGIC DROP TABLE ${databricks.slv_db}.T_AI_BP_SE_VINCULACION;

# COMMAND ----------

# MAGIC %sql
# MAGIC DROP TABLE ${databricks.slv_db}.T_AI_BP_SE_PRINCIPALIDAD;

# COMMAND ----------

# MAGIC %md
# MAGIC # Respuesta

# COMMAND ----------

dbutils.notebook.exit("{\"code\": true, \"status\":\"success\"}")