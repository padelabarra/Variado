# Databricks notebook source
# MAGIC %md
# MAGIC #ANALISIS:
# MAGIC Relacion entre interacciones e ingresos, pedido dado por Rafael Zañartu
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #a) Banca Privada

# COMMAND ----------

import pandas as pd

dic_inr = pd.read_csv("/Workspace/Users/pdelabo@bci.cl/SE_BancaPrivada/00_Propuesta/Diccionario_INR.csv", delimiter = ",")
s_dic_inr = spark.createDataFrame(dic_inr)
s_dic_inr.createOrReplaceTempView("t_pdlb_dic_inr")

# COMMAND ----------

inr = """
  SELECT 
    inr.*
  FROM DL_BP_BPriv.P_AI_BP_MARGENES_INR inr
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", inr) \
    .option("user", 'pdelabo') \
    .option("password", 'teradata') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_inr")

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace table analytics_inversiones.t_pdlb_inr_bpr as (
# MAGIC select
# MAGIC   inr.Pe_periodo_ref  as Te_periodo_ref, 
# MAGIC   inr.Pd_rut          as Te_rut,
# MAGIC   TRIM(inr.pc_cod_producto)   as Tc_codigo,
# MAGIC   UPPER(dic.lin_ges_des)      as Tc_desc_partida,
# MAGIC   CASE 
# MAGIC     WHEN 'FIL15' = LEFT(TRIM(inr.pc_cod_producto), 5) THEN 'CORREDORA'
# MAGIC     ELSE  CASE 
# MAGIC             WHEN 'FIL' = LEFT(TRIM(inr.pc_cod_producto), 3)
# MAGIC             THEN 'FILIALES'
# MAGIC             ELSE COALESCE(TRIM(UPPER(dic.tipo)), inr.pc_cod_producto)
# MAGIC           END
# MAGIC   END as Tc_tipo_grafico,                  
# MAGIC   COALESCE(TRIM(UPPER(dic.tipo)), inr.pc_cod_producto)          as Tc_tipo,
# MAGIC   SUM(inr.Pd_margen_bruto)  as MB_CLP,
# MAGIC   SUM(inr.Pd_INR)           as MM_INR
# MAGIC from t_pdlb_inr inr
# MAGIC left join t_pdlb_dic_inr dic 
# MAGIC   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC group by 1,2,3,4,5,6);

# COMMAND ----------

# MAGIC %md
# MAGIC #b) Interacciones

# COMMAND ----------

inr = """
  SELECT 
    inr.*
  FROM DL_BP_BPriv.T_AI_Interaccion_BPR inr
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", inr) \
    .option("user", 'pdelabo') \
    .option("password", 'teradata') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_interacciones")

# COMMAND ----------

inr = """
  SELECT 
    inr.*
  FROM DL_BP_BPriv.WM_CABECERAS_BPR_TEST inr
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", inr) \
    .option("user", 'pdelabo') \
    .option("password", 'teradata') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_cabeceras")

# COMMAND ----------

# MAGIC %md
# MAGIC # c) Preguntas

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE analytics_inversiones.t_pdlb_inr_interacciones AS (
# MAGIC SELECT 
# MAGIC     cab.rut,
# MAGIC     cab.rut_cabecera,
# MAGIC     cab.banquero as Banquero,
# MAGIC     cab.consejero as Consejero,
# MAGIC     cab.segmento,
# MAGIC     cab.caracter,
# MAGIC     cab.quien,
# MAGIC     inter.banquero    as n_inter_banquero,
# MAGIC     inter.presencial  as n_inter_presencial,
# MAGIC     inter.cabecera    as n_inter_cabecera,
# MAGIC     COALESCE(inter.cabecera / (inter.banquero + inter.consejero), 0)   as Porc_Cabecera,
# MAGIC     COALESCE(inter.consejero / (inter.banquero + inter.consejero), 0)   as Porc_Consejero,
# MAGIC     COALESCE(inter.banquero / (inter.banquero + inter.consejero), 0)  as Porc_Banquero,
# MAGIC     COALESCE(inter.presencial / (inter.banquero + inter.consejero), 0) as Porc_Presencial,
# MAGIC     COALESCE(inter.presencial + inter.remota, 0) as Inter_total,
# MAGIC     SUM(CASE 
# MAGIC               WHEN inr.Tc_tipo_grafico NOT IN ('470_FIL', 'FILIALES', 'CORREDORA', 'YUAN', 'FFMM', 'SALDOS VISTA', 'CREDITO COMERCIAL', 'CONSUMO',  'HIPOTECARIO', 'CASTIGOS/PROVISIONES') THEN inr.MM_INR
# MAGIC               ELSE 0 
# MAGIC             END) AS inr_otros,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('470_FIL', 'FILIALES') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_filiales,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('CORREDORA', 'YUAN') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_corredora,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('FFMM') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_ffmm,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('SALDOS VISTA') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_saldos_vista,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('CREDITO COMERCIAL') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_cred_com,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('CONSUMO',  'HIPOTECARIO') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_cred_hip_mas_cons,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('CASTIGOS/PROVISIONES') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_castigos_prov,
# MAGIC     SUM(inr.MM_INR) as inr_total
# MAGIC FROM t_pdlb_cabeceras cab
# MAGIC LEFT JOIN analytics_inversiones.t_pdlb_inr_bpr inr
# MAGIC   ON inr.Te_rut = cab.rut
# MAGIC   AND inr.Te_periodo_ref between 202301 and 202312
# MAGIC LEFT JOIN t_pdlb_interacciones inter
# MAGIC   ON inter.Rut_Cliente = cab.rut
# MAGIC   AND inter.Fecha_interracion > cast('2024')
# MAGIC GROUP BY   
# MAGIC     cab.rut,
# MAGIC     cab.rut_cabecera,
# MAGIC     cab.banquero,
# MAGIC     cab.consejero,
# MAGIC     cab.segmento,
# MAGIC     cab.caracter,
# MAGIC     cab.quien,
# MAGIC     inter.presencial,
# MAGIC     inter.remota,
# MAGIC     inter.cabecera,
# MAGIC     inter.relacionado,
# MAGIC     inter.banquero,
# MAGIC     inter.consejero
# MAGIC )
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE analytics_inversiones.t_pdlb_inr_interacciones_hh AS (
# MAGIC SELECT 
# MAGIC     inter.rut_cabecera,
# MAGIC     cab.segmento,
# MAGIC     cab.banquero, 
# MAGIC     cab.consejero,
# MAGIC     COALESCE(SUM(n_inter_cabecera) /  SUM(Inter_total), 0)   as Porc_Cabecera,
# MAGIC     COALESCE(SUM(Inter_total - n_inter_banquero) /  SUM(Inter_total), 0)   as Porc_Consejero,
# MAGIC     COALESCE(SUM(n_inter_banquero) /  SUM(Inter_total), 0)   as Porc_Banquero,
# MAGIC     COALESCE(SUM(n_inter_presencial) /  SUM(Inter_total), 0) as Porc_Presencial,
# MAGIC     SUM(Inter_total)          as Inter_total,
# MAGIC     SUM(inr_otros)            as inr_otros ,
# MAGIC     SUM(inr_filiales)         as inr_filiales,
# MAGIC     SUM(inr_corredora)        as inr_corredora,
# MAGIC     SUM(inr_ffmm)             as inr_ffmm,
# MAGIC     SUM(inr_saldos_vista)     as inr_saldos_vista,
# MAGIC     SUM(inr_cred_com)         as inr_cred_com,
# MAGIC     SUM(inr_cred_hip_mas_cons)    as inr_cred_hip_mas_cons,
# MAGIC     SUM(inr_castigos_prov)        as inr_castigos_prov,
# MAGIC     SUM(inr_total)        as inr_total
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones inter
# MAGIC LEFT JOIN t_pdlb_cabeceras cab
# MAGIC   ON cab.rut = cab.rut_cabecera
# MAGIC   AND inter.rut_cabecera = cab.rut_cabecera
# MAGIC GROUP BY     inter.rut_cabecera,
# MAGIC     cab.segmento,
# MAGIC     cab.banquero, 
# MAGIC     cab.consejero)
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_inr_interacciones_hh;

# COMMAND ----------

# MAGIC %md
# MAGIC ######1. A mayor interacciones con el cabecera mayor INR?

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   inr_inter.rut_cabecera,
# MAGIC   inr_inter.Porc_Cabecera * inr_inter.Inter_total as N_cabecera,
# MAGIC   inr_inter.Inter_total,
# MAGIC   inr_inter.inr_total,
# MAGIC   inr_inter.inr_ffmm + inr_inter.inr_corredora  as Ing_inv,
# MAGIC   inr_inter.inr_total / CASE WHEN inr_inter.Inter_total = 0 THEN 1 ELSE inr_inter.Inter_total END as Ing_por_inter_cabecera
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones_hh inr_inter
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ######2. A mayor interacciones con consejero mayor INR? Mayor INR en inversiones? En creditos?

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   inr_inter.Porc_Consejero * inr_inter.Inter_total as N_cabecera,
# MAGIC   inr_inter.inr_total,
# MAGIC   inr_inter.inr_ffmm + inr_inter.inr_corredora                            as Ing_inv,
# MAGIC   inr_inter.inr_cred_com + inr_inter.inr_cred_hip_mas_cons                as Ing_cred,
# MAGIC   inr_inter.inr_total / (inr_inter.Porc_Consejero * inr_inter.Inter_total) as Ing_por_inter_consejero
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones_hh inr_inter
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ######3. A mayor interacciones con banquero mayor INR? Mayor INR en inversiones? En creditos?

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   inr_inter.Porc_Banquero * inr_inter.Inter_total as N_cabecera,
# MAGIC   inr_inter.inr_total,
# MAGIC   inr_inter.inr_ffmm + inr_inter.inr_corredora                            as Ing_inv,
# MAGIC   inr_inter.inr_cred_com + inr_inter.inr_cred_hip_mas_cons                as Ing_cred,
# MAGIC   inr_inter.inr_total / (inr_inter.Porc_Banquero * inr_inter.Inter_total) as Ing_por_inter_banquero
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones_hh inr_inter
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ######4. A mayor interacciones presenciales mayor INR?

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   inr_inter.Porc_Presencial * inr_inter.Inter_total as N_cabecera,
# MAGIC   inr_inter.inr_total,
# MAGIC   inr_inter.inr_ffmm + inr_inter.inr_corredora                            as Ing_inv,
# MAGIC   inr_inter.inr_cred_com + inr_inter.inr_cred_hip_mas_cons                as Ing_cred,
# MAGIC   inr_inter.inr_total / (inr_inter.Porc_Presencial * inr_inter.Inter_total) as Ing_por_inter_presencial
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones_hh inr_inter
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ######5. Banqueros con mas interacciones y ingresos

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC     inr_inter.Banquero,
# MAGIC     A.N_HH_visitados,
# MAGIC     SUM(CASE WHEN inr_inter.Inter_total > 0 THEN 1 ELSE 0 END) as N_clientes_visitados,
# MAGIC     SUM(inr_inter.Inter_total) as Inter_total,
# MAGIC     SUM(inr_inter.inr_total) as inr_total,
# MAGIC     SUM(inr_inter.inr_total) / SUM(inr_inter.Inter_total) as ratio
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones inr_inter
# MAGIC LEFT JOIN
# MAGIC     (SELECT 
# MAGIC       inter.Banquero,
# MAGIC       COUNT(DISTINCT inter.rut_cabecera) as N_HH_visitados
# MAGIC     FROM analytics_inversiones.t_pdlb_inr_interacciones inter
# MAGIC     WHERE inter.inter_total > 0
# MAGIC     GROUP BY 1)A
# MAGIC     ON A.Banquero = inr_inter.Banquero
# MAGIC GROUP BY 1,2
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC     inr_inter.Consejero,
# MAGIC     A.N_HH_visitados,
# MAGIC     SUM(CASE WHEN inr_inter.Inter_total > 0 THEN 1 ELSE 0 END) as N_clientes_visitados,
# MAGIC     SUM(inr_inter.Inter_total)  as Inter_total,
# MAGIC     SUM(inr_inter.inr_total)    as inr_total,
# MAGIC     SUM(inr_inter.inr_total) / SUM(inr_inter.Inter_total) as ratio
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones inr_inter
# MAGIC LEFT JOIN
# MAGIC     (SELECT 
# MAGIC       inter.Consejero,
# MAGIC       COUNT(DISTINCT inter.rut_cabecera) as N_HH_visitados
# MAGIC     FROM analytics_inversiones.t_pdlb_inr_interacciones inter
# MAGIC     WHERE inter.inter_total > 0
# MAGIC     GROUP BY 1)A
# MAGIC     ON A.Consejero = inr_inter.Consejero
# MAGIC GROUP BY 1,2
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ######6. Un cliente que se le define una atencion con consejero, efectivamente es atendido por consejero?

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC     COALESCE(inr_inter.quien, 'B'),
# MAGIC     COUNT(DISTINCT inr_inter.rut_cabecera)  as N_HH,
# MAGIC     COUNT(DISTINCT inr_inter.rut)           as N_clientes,
# MAGIC     MEDIAN(inr_inter.Inter_total * inr_inter.Porc_Banquero) Median_Banquero,
# MAGIC     MEDIAN(inr_inter.Inter_total * inr_inter.Porc_Consejero) Median_Consejero,
# MAGIC     AVG(inr_inter.Inter_total * inr_inter.Porc_Banquero) Avg_Banquero,
# MAGIC     AVG(inr_inter.Inter_total * inr_inter.Porc_Consejero) Avg_Consejero,
# MAGIC     SUM(inr_inter.Inter_total * inr_inter.Porc_Banquero) SUM_Porc_Banquero,
# MAGIC     SUM(inr_inter.Inter_total * inr_inter.Porc_Consejero) SUM_Porc_Consejero
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones inr_inter
# MAGIC WHERE inr_inter.Inter_total > 0
# MAGIC GROUP BY 1
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ######7. Existe alguna diferencia en la atención a nivel de segmento? Los segmentos + sofisticados tienen más atención?
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC    inr_inter.segmento,
# MAGIC     COUNT(DISTINCT inr_inter.rut_cabecera)  as N_HH,
# MAGIC     COUNT(DISTINCT inr_inter.rut)           as N_clientes,
# MAGIC     MEDIAN(inr_inter.Inter_total * inr_inter.Porc_Banquero) Median_Banquero,
# MAGIC     MEDIAN(inr_inter.Inter_total * inr_inter.Porc_Consejero) Median_Consejero,
# MAGIC     AVG(inr_inter.Inter_total * inr_inter.Porc_Banquero) Avg_Banquero,
# MAGIC     AVG(inr_inter.Inter_total * inr_inter.Porc_Consejero) Avg_Consejero,
# MAGIC     SUM(inr_inter.Inter_total * inr_inter.Porc_Banquero) SUM_Porc_Banquero,
# MAGIC     SUM(inr_inter.Inter_total * inr_inter.Porc_Consejero) SUM_Porc_Consejero,
# MAGIC     MEDIAN(inr_inter.Inter_total) as Median_int,
# MAGIC     AVG(inr_inter.Inter_total)    as Avg_int
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones inr_inter
# MAGIC WHERE inr_inter.Inter_total > 0
# MAGIC GROUP BY 1
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ######8. % de la cartera con interacciones?

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   COALESCE(inr_inter.segmento, 'SIN SEGMENTO') segmento,
# MAGIC    A.N_HH_visitados,
# MAGIC    SUM(CASE WHEN inr_inter.Inter_total > 0 THEN 1 ELSE 0 END) as N_Clientes_int,
# MAGIC    COUNT(DISTINCT inr_inter.rut)          as N_clientes,
# MAGIC    COUNT(DISTINCT inr_inter.rut_cabecera) as N_HH
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones inr_inter
# MAGIC LEFT JOIN
# MAGIC     (SELECT 
# MAGIC       COALESCE(inter.segmento, 'SIN SEGMENTO') as segmento,
# MAGIC       COUNT(DISTINCT inter.rut_cabecera) as N_HH_visitados
# MAGIC     FROM analytics_inversiones.t_pdlb_inr_interacciones inter
# MAGIC     WHERE inter.inter_total > 0
# MAGIC     GROUP BY 1)A
# MAGIC     ON A.segmento = COALESCE(inr_inter.segmento, 'SIN SEGMENTO')
# MAGIC GROUP BY 1,2
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ######9. Dispersion en cuanto a interacciones a nivel banquero y a nivel consejero

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   inr_inter.Banquero,
# MAGIC   inr_inter.rut_cabecera,
# MAGIC   SUM(inr_inter.inr_total)   as inr, 
# MAGIC   SUM(inr_inter.Inter_total) as N_interacciones
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones_hh inr_inter
# MAGIC group by 1,2
# MAGIC ;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   inr_inter.Consejero,
# MAGIC   inr_inter.rut_cabecera,
# MAGIC   SUM(inr_inter.inr_total)   as inr, 
# MAGIC   SUM(inr_inter.Inter_total) as N_interacciones
# MAGIC FROM analytics_inversiones.t_pdlb_inr_interacciones_hh inr_inter
# MAGIC group by 1,2
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC #d) Modelo OLS

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Data

# COMMAND ----------

inr = """
  SELECT 
    inr.*
  FROM DL_BP_BPriv.T_AI_Interaccion_BPR_octubre inr
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", inr) \
    .option("user", 'pdelabo') \
    .option("password", 'teradata') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_inr_octubre")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE analytics_inversiones.t_pdlb_inr_interacciones_octubre AS (
# MAGIC SELECT 
# MAGIC     cab.rut,
# MAGIC     cab.rut_cabecera,
# MAGIC     cab.banquero as Banquero,
# MAGIC     cab.consejero as Consejero,
# MAGIC     cab.segmento,
# MAGIC     cab.caracter,
# MAGIC     COALESCE(cab.quien, 'B')       as quien,
# MAGIC     COALESCE(inter.banquero, 0)    as n_inter_banquero,
# MAGIC     COALESCE(inter.consejero, 0)   as n_inter_consejero,
# MAGIC     COALESCE(inter.presencial, 0)  as n_inter_presencial,
# MAGIC     COALESCE(inter.cabecera, 0)    as n_inter_cabecera,
# MAGIC     COALESCE(inter.banquero + inter.consejero, 0) as Inter_total,
# MAGIC     COALESCE(COALESCE(inter.presencial, 0) / COALESCE(CASE WHEN inter.banquero + inter.consejero = 0 THEN 1 ELSE inter.banquero + inter.consejero END, 0), 0) as porc_presencial,
# MAGIC     COALESCE(COALESCE(inter.cabecera, 0) / COALESCE(CASE WHEN inter.banquero + inter.consejero = 0 THEN 1 ELSE inter.banquero + inter.consejero END, 0), 0) as porc_cabecera,
# MAGIC     SUM(CASE 
# MAGIC               WHEN inr.Tc_tipo_grafico NOT IN ('470_FIL', 'FILIALES', 'CORREDORA', 'YUAN', 'FFMM', 'SALDOS VISTA', 'CREDITO COMERCIAL', 'CONSUMO',  'HIPOTECARIO', 'CASTIGOS/PROVISIONES') THEN inr.MM_INR
# MAGIC               ELSE 0 
# MAGIC             END) AS inr_otros,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('470_FIL', 'FILIALES') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_filiales,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('CORREDORA', 'YUAN') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_corredora,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('FFMM') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_ffmm,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('SALDOS VISTA') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_saldos_vista,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('CREDITO COMERCIAL') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_cred_com,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('CONSUMO',  'HIPOTECARIO') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_cred_hip_mas_cons,
# MAGIC     SUM(CASE  
# MAGIC           WHEN inr.Tc_tipo_grafico in ('CASTIGOS/PROVISIONES') THEN inr.MM_INR
# MAGIC           ELSE 0 
# MAGIC         END) AS inr_castigos_prov,
# MAGIC     COALESCE(CASE 
# MAGIC       WHEN COALESCE(SUM(inr.MM_INR), 0) < 0 
# MAGIC         THEN log10(COALESCE(SUM(inr.MM_INR), 0) * -1) * -1 
# MAGIC       ELSE log10(COALESCE(SUM(inr.MM_INR), 0)) 
# MAGIC     END,0)  as inr_total
# MAGIC FROM t_pdlb_cabeceras cab
# MAGIC LEFT JOIN analytics_inversiones.t_pdlb_inr_bpr inr
# MAGIC   ON inr.Te_rut = cab.rut
# MAGIC   AND inr.Te_periodo_ref > 202309
# MAGIC LEFT JOIN t_pdlb_inr_octubre inter
# MAGIC   ON inter.Rut_Cliente = cab.rut
# MAGIC GROUP BY   
# MAGIC     cab.rut,
# MAGIC     cab.rut_cabecera,
# MAGIC     cab.banquero,
# MAGIC     cab.consejero,
# MAGIC     cab.segmento,
# MAGIC     cab.caracter,
# MAGIC     cab.quien,
# MAGIC     inter.presencial,
# MAGIC     inter.remota,
# MAGIC     inter.cabecera,
# MAGIC     inter.relacionado,
# MAGIC     inter.banquero,
# MAGIC     inter.consejero
# MAGIC )
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Regresion

# COMMAND ----------

import statsmodels.api as sm
import numpy as np

df = spark.sql("""
               SELECT * from analytics_inversiones.t_pdlb_inr_interacciones_octubre;
               """).toPandas()

df['n_inter_consejero'] = pd.to_numeric(df['n_inter_consejero'], errors='coerce')
df['n_inter_banquero'] = pd.to_numeric(df['n_inter_banquero'], errors='coerce')
df['n_inter_consejero_cuadrado'] = df['n_inter_consejero'] ** 2
df['n_inter_banquero_cuadrado'] = df['n_inter_banquero'] ** 2
df['porc_presencial'] = pd.to_numeric(df['porc_presencial'], errors='coerce')
df['porc_cabecera'] = pd.to_numeric(df['porc_cabecera'], errors='coerce')
df['inr_total'] = pd.to_numeric(df['inr_total'], errors='coerce')
df.display()

# COMMAND ----------

# Resumen del modelo a corroborar
y = df['inr_total']
x = df[['n_inter_consejero', 'n_inter_banquero', 'porc_presencial', 'n_inter_banquero_cuadrado']]
x = sm.add_constant(x)
model = sm.OLS(y, x).fit()
print(model.summary())

# COMMAND ----------

# Resumen del modelo a corroborar
y = df['inr_total']
x = df[['n_inter_consejero', 'n_inter_banquero', 'porc_presencial']]
x = sm.add_constant(x)
model = sm.OLS(y, x).fit()
print(model.summary())