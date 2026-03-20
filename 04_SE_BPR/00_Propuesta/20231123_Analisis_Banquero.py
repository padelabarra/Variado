# Databricks notebook source
# MAGIC %md
# MAGIC #Analisis: Banquero que Migra
# MAGIC Se busca entender el fenomeno de retención dado por los banqueros que han emigrado, que porcentaje se logran llevar de su cartera y que porcentaje logra el banco retener de la misma.
# MAGIC
# MAGIC 1. Caso *Felipe Vergara Moll*, cuya salida ocurrió durante Octubre (correo de notificación el 19/10)
# MAGIC 2. Casos futuros correspondientes a:
# MAGIC   - _Mariela Astargo deja de ser banquero de Francis Morrison_
# MAGIC   - _Francis Deves se va del banco en Marzo aprox_
# MAGIC   - _Renunció David Sánchez_ 

# COMMAND ----------

# MAGIC %md 
# MAGIC ###1. Lectura: AUM + Relaciones Cabeceras

# COMMAND ----------

aum = """
    SELECT
        aum.*,
        YEAR(If_fecha)*100+MONTH(If_fecha) as Ie_periodo_ref
    FROM DL_BP_BPriv.I_AI_AUM_CLIENTE aum
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", aum) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_aum_bpr")

# COMMAND ----------

cab = """
        select 
            * 
        from DL_BP_BPriv.T_AI_CABECERAS_BP_HIST
"""

df2 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cab) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos100.') \
    .option("numPartitions", 4) \
    .load()

df2.createOrReplaceTempView("t_pdlb_rel_cab")

# COMMAND ----------

# MAGIC %md 
# MAGIC ###2. Analisis:

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_aum as (select * from t_pdlb_aum_bpr);
# MAGIC create or replace table t_pdlb_rel_cab as (select * from t_pdlb_rel_cab);

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT DISTINCT
# MAGIC   Tc_banquero
# MAGIC FROM analytics_inversiones.t_pdlb_rel_cab

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Creación de la tabla intermedia
# MAGIC DROP VIEW rel_filled;
# MAGIC CREATE TEMPORARY VIEW rel_filled AS (
# MAGIC   SELECT 
# MAGIC     Te_rut_cliente,
# MAGIC     Te_periodo_ref,
# MAGIC     Tc_banquero,
# MAGIC     MIN(Te_periodo_ref) OVER (PARTITION BY Te_rut_cliente) as first_non_null_refer
# MAGIC   FROM analytics_inversiones.t_pdlb_rel_cab
# MAGIC );
# MAGIC
# MAGIC SELECT 
# MAGIC   A.
# MAGIC FROM (
# MAGIC       SELECT 
# MAGIC         aum.Ie_rut,
# MAGIC         aum.If_fecha,
# MAGIC         aum.
# MAGIC         rel.Tc_banquero,
# MAGIC         ROW_NUMBER() OVER (PARTITION BY Ie_rut,  ORDER BY Ie_periodo_ref DESC) as row_num
# MAGIC       FROM analytics_inversiones.t_pdlb_aum aum
# MAGIC       LEFT JOIN rel_filled rel
# MAGIC         ON rel.Te_rut_cliente = aum.Ie_rut
# MAGIC       )A
# MAGIC WHERE A.row_num = 1

# COMMAND ----------

