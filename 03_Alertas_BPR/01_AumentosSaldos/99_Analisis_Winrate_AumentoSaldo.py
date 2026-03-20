# Databricks notebook source
# MAGIC %md
# MAGIC Leyendo data desde teradata

# COMMAND ----------

tablon = """
SELECT
	If_fecha_ref,
	Ie_rut,
	UPPER(Ic_segmento) Ic_segmento,
	Ic_banquero,
	Ie_op_alerta_clp,
	Tipo_alerta,
	Ic_comentario,
	Td_resc_dap + Td_resc_rf + Td_resc_ffmm + Td_resc_rv + Td_resc_spot + Td_resc_int_fin 	as Td_resc_total,
	Td_inv_dap + Td_inv_rf + Td_inv_ffmm + Td_inv_rv + Td_inv_spot + Td_inv_int_fin 		as Td_inv_total,
	CASE WHEN Td_inv_total > Td_resc_total THEN 1 ELSE 0 END								as Te_flag_alerta_consumido,
	CASE WHEN Te_flag_alerta_consumido = 1 THEN Td_inv_total - Td_resc_total ELSE 0 END 	as Te_monto_consumido,
	CASE WHEN Te_monto_consumido > Ie_op_alerta_clp THEN Ie_op_alerta_clp ELSE Te_monto_consumido END 	as Te_monto_final,
	CASE 
		WHEN Td_inv_dap + Td_inv_ffmm - Td_resc_ffmm + Td_inv_rv - Td_resc_rv < 0 THEN 0 
		ELSE Td_inv_dap + Td_inv_ffmm - Td_resc_ffmm + Td_inv_rv - Td_resc_rv
	END as Td_monto_calc_actual,
	CASE WHEN Td_monto_calc_actual > Ie_op_alerta_clp THEN Ie_op_alerta_clp ELSE Td_monto_calc_actual END 	as Te_monto_calc_final,
	CASE WHEN Td_monto_calc_actual > 0 THEN 1 ELSE 0 END													as Te_flag_consumido_actual
FROM DL_BP_BPriv.T_AI_ALERTAS_BP_NO_CARGADAS
WHERE Ic_segmento not in ('SFO', 'MFO')

"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", tablon) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 8) \
    .load()

df.createOrReplaceTempView("t_pdlb_alertas_bpr_wr_aumento_saldo")

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   *
# MAGIC FROM t_pdlb_alertas_bpr_wr_aumento_saldo;