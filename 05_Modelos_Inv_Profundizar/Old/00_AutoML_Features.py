# Databricks notebook source
# MAGIC %md
# MAGIC #I) Construcción Tablon Profundizar

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   FECHA_REF
# MAGIC   , CATEGORIA_INVERSION
# MAGIC   , COUNT(*)
# MAGIC from 
# MAGIC   prd_plt_da_teradata_backup.mp_bci_tablon_analitico_hist 
# MAGIC group by 1, 2;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_AUTO_ML PARTITIONED BY (Te_periodo_ref) AS (
# MAGIC   SELECT
# MAGIC     po.Te_rut
# MAGIC     , po.Te_periodo_ref
# MAGIC     , features.*
# MAGIC     , CASE 
# MAGIC         WHEN COALESCE(tgt.Te_flag_inv, 0) + COALESCE(disp.Te_inv_fuera, 0) > 1 THEN 1 
# MAGIC         ELSE COALESCE(tgt.Te_flag_inv, 0) + COALESCE(disp.Te_inv_fuera, 0)
# MAGIC       END as Te_inv_disp
# MAGIC   FROM 
# MAGIC     ( SELECT 
# MAGIC         *
# MAGIC         , LEAD(Te_periodo_ref, 1, 0) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) as Te_periodo_ref_next
# MAGIC       FROM dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO
# MAGIC     ) po
# MAGIC   INNER JOIN prd_plt_da_teradata_backup.mp_bci_tablon_analitico_hist features
# MAGIC     on po.Te_rut = features.rut
# MAGIC     and po.Te_periodo_ref = features.fecha_ref
# MAGIC     and features.categoria_inversion = 'PROFUNDIZAR'
# MAGIC   LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_INV_BCI tgt
# MAGIC     on po.Te_rut = tgt.Te_rut
# MAGIC     and po.Te_periodo_ref_next = tgt.Te_periodo_ref
# MAGIC   LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPCOMP_NETO_ACC disp
# MAGIC     on po.Te_rut = disp.Te_rut
# MAGIC     and po.Te_periodo_ref_next = disp.Te_periodo_ref
# MAGIC   WHERE
# MAGIC     po.Te_periodo_ref >= 201901
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_AUTO_ML

# COMMAND ----------

# MAGIC %md
# MAGIC #II) Data Profiling

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   train.Te_periodo_ref
# MAGIC   , COUNT(DISTINCT train.Te_rut)
# MAGIC   , SUM(train.Te_inv_disp)
# MAGIC   , SUM(train.Te_inv_disp) / COUNT(DISTINCT train.Te_rut)
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_AUTO_ML train
# MAGIC WHERE 
# MAGIC   train.Te_periodo_ref >= 201912
# MAGIC GROUP BY 
# MAGIC   train.Te_periodo_ref 
# MAGIC ORDER BY 
# MAGIC train.Te_periodo_ref;
# MAGIC

# COMMAND ----------


from pyspark.sql.functions import col, sum, isnull, lit, when

df = spark.sql("""  SELECT 
                        * 
                    FROM 
                        dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_AUTO_ML 
                    WHERE 
                        Te_periodo_ref between 202101 AND 202312
                """)

column_list = []
distinct_values_list = []
null_values_list = []
zero_values_list = []
neg_values_list = []

# Someter todas las columnas que comienzan con "INV" a tratamiento
for c in df.columns:
    distinct_values = df.agg({c: "count"}).collect()[0][0]
    distinct_values_list.append(distinct_values)
    null_values = df.filter(col(c).isNull()).count()
    null_values_list.append(null_values)
    zero_values = df.filter(col(c) == 0).count()
    zero_values_list.append(zero_values)
    neg_values = df.filter(col(c) < 0).count()
    neg_values_list.append(neg_values)

    # Agregar el nombre de la columna a la lista
    column_list.append(c)

# Crear un DataFrame con los resultados obtenidos
results_df = spark.createDataFrame(zip(column_list, distinct_values_list, null_values_list, zero_values_list, neg_values_list), ["Columna", "Valores_Distintos", "Nulos", "Ceros", "Negativos"])

# COMMAND ----------


results_df.write.format("delta").saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_AUTO_ML_PROFILING")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_AUTO_ML_PROFILING;
# MAGIC select * from dsr_brz_da_analytics_inversiones.t_ai_pdlb_mod_inv_prof_shap_values