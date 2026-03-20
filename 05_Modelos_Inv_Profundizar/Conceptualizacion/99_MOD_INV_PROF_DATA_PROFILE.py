# Databricks notebook source
# MAGIC %md
# MAGIC # Parametros

# COMMAND ----------

# Periodos que entran
data_table = dbutils.widgets.get("data_table")
train_start = int(dbutils.widgets.get("train_start"))
train_end = int(dbutils.widgets.get("train_end"))

# COMMAND ----------

# MAGIC %md #Codigo

# COMMAND ----------

# MAGIC %md
# MAGIC ### i. Tablon Actual

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

df = spark.sql(f"""  SELECT 
                        * 
                    FROM 
                        {data_table} 
                    WHERE 
                        FECHA_REF between {train_start} AND {train_end}
                """)

numeric_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, NumericType)]

# Calcula todas las métricas para todas las columnas numéricas en un solo paso
exprs = []
for c in numeric_cols:
    metrics = {
        "count": F.count(F.col(c)),
        "nulls": F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)),
        "zeros": F.sum(F.when(F.col(c) == 0, 1).otherwise(0)),
        "negatives": F.sum(F.when(F.col(c) < 0, 1).otherwise(0)),
        "min": F.min(F.col(c)),
        "max": F.max(F.col(c)),
        "mean": F.avg(F.col(c)),
        "median": F.expr(f'percentile_approx({c}, 0.5)'),
        "Q1": F.expr(f'percentile_approx({c}, 0.25)'),
        "Q3": F.expr(f'percentile_approx({c}, 0.75)'),
        "stddev": F.stddev(F.col(c)),
        "skewness": F.skewness(F.col(c)),
        "kurtosis": F.kurtosis(F.col(c)),
        "nunique": F.approx_count_distinct(F.col(c))
    }
    for metric_name, metric_func in metrics.items():
        exprs.append(metric_func.cast('double').alias(f"{c}__{metric_name}"))

result = df.agg(*exprs)

# Prepara la informacion para pivotar
data = []
for c, row in zip(result.columns, result.collect()[0]):
    column, metric = c.split('__', 1)
    data.append((column, metric, float(row)))

# Convierte los datos pivote en un DataFrame
df_result = spark.createDataFrame(data, ['Columna', 'Metrica', 'Valor'])

# Pivotar la columna "Metrica" para tener cada métrica como una columna
pivot_df = df_result.groupby('Columna').pivot('Metrica').max('Valor')
pivot_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ### ii. Tablon Feature Store

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   fs.IE_PERIODO_REF
# MAGIC   , COUNT(DISTINCT fs.IE_RUT)
# MAGIC   , SUM(CASE WHEN fs.ID_RENTA IS NOT NULL THEN 1 ELSE 0 END)
# MAGIC   , SUM(CASE WHEN fs.ID_MAX_SALDO_CCT_12M IS NULL THEN 1 ELSE 0 END)
# MAGIC FROM 
# MAGIC     prd_gld_da_feature_store.i_ai_fs_aum_409 fs
# MAGIC WHERE 
# MAGIC     IE_PERIODO_REF between 202101 AND 202202
# MAGIC     AND IC_CATEGORIA_INVERSION = 'PROFUNDIZAR'
# MAGIC GROUP BY 1

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

df = spark.sql("""  SELECT 
                        * 
                    FROM 
                        prd_gld_da_feature_store.i_ai_fs_aum_409 fs
                    WHERE
                        1=1 
                        AND fs.IE_PERIODO_REF between 202101 AND 202202
                        AND fs.IC_CATEGORIA_INVERSION = 'PROFUNDIZAR'
                """)


numeric_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, NumericType)]

# Calcula todas las métricas para todas las columnas numéricas en un solo paso
exprs = []
for c in numeric_cols:
    metrics = {
        "count": F.count(F.col(c)),
        "nulls": F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)),
        "zeros": F.sum(F.when(F.col(c) == 0, 1).otherwise(0)),
        "negatives": F.sum(F.when(F.col(c) < 0, 1).otherwise(0)),
        "min": F.min(F.col(c)),
        "max": F.max(F.col(c)),
        "mean": F.avg(F.col(c)),
        "median": F.expr(f'percentile_approx({c}, 0.5)'),
        "Q1": F.expr(f'percentile_approx({c}, 0.25)'),
        "Q3": F.expr(f'percentile_approx({c}, 0.75)'),
        "stddev": F.stddev(F.col(c)),
        "skewness": F.skewness(F.col(c)),
        "kurtosis": F.kurtosis(F.col(c)),
        "nunique": F.approx_count_distinct(F.col(c))
    }
    for metric_name, metric_func in metrics.items():
        exprs.append(metric_func.cast('double').alias(f"{c}__{metric_name}"))

result = df.agg(*exprs)

# Prepara la informacion para pivotar
data = []
for c, row in zip(result.columns, result.collect()[0]):
    column, metric = c.split('__', 1)
    data.append((column, metric, float(row)))

# Convierte los datos pivote en un DataFrame
df_result = spark.createDataFrame(data, ['Columna', 'Metrica', 'Valor'])

# Pivotar la columna "Metrica" para tener cada métrica como una columna
pivot_df = df_result.groupby('Columna').pivot('Metrica').max('Valor')
pivot_df.write.format("delta").mode('overwrite').saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_i_ai_fs_aum_409_DP")

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

df = spark.sql("""  
                SELECT 
                    * 
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
                LEFT JOIN prd_gld_da_feature_store.i_ai_fs_aum_409 fs
                    ON po.Te_rut = fs.IE_RUT
                    AND po.Te_periodo_ref_next = fs.IE_PERIODO_REF
                WHERE 
                    po.Te_periodo_ref BETWEEN 202201 AND 202312
                """)

numeric_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, NumericType)]

# Calcula todas las métricas para todas las columnas numéricas en un solo paso
exprs = []
for c in numeric_cols:
    metrics = {
        "count": F.count(F.col(c)),
        "nulls": F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)),
        "zeros": F.sum(F.when(F.col(c) == 0, 1).otherwise(0)),
        "negatives": F.sum(F.when(F.col(c) < 0, 1).otherwise(0)),
        "min": F.min(F.col(c)),
        "max": F.max(F.col(c)),
        "mean": F.avg(F.col(c)),
        "median": F.expr(f'percentile_approx({c}, 0.5)'),
        "Q1": F.expr(f'percentile_approx({c}, 0.25)'),
        "Q3": F.expr(f'percentile_approx({c}, 0.75)'),
        "stddev": F.stddev(F.col(c)),
        "skewness": F.skewness(F.col(c)),
        "kurtosis": F.kurtosis(F.col(c)),
        "nunique": F.approx_count_distinct(F.col(c))
    }
    for metric_name, metric_func in metrics.items():
        exprs.append(metric_func.cast('double').alias(f"{c}__{metric_name}"))

result = df.agg(*exprs)

# Prepara la informacion para pivotar
data = []
for c, row in zip(result.columns, result.collect()[0]):
    column, metric = c.split('__', 1)
    data.append((column, metric, float(row)))

# Convierte los datos pivote en un DataFrame
df_result = spark.createDataFrame(data, ['Columna', 'Metrica', 'Valor'])

# Pivotar la columna "Metrica" para tener cada métrica como una columna
pivot_df = df_result.groupby('Columna').pivot('Metrica').max('Valor')
pivot_df.display()

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

df = spark.sql("""  
                SELECT 
                    * 
                FROM 
                    prd_plt_da_teradata_backup.mp_bci_tablon_analitico_hist po
                WHERE 
                    po.FECHA_REF BETWEEN 202201 AND 202203
                """)

numeric_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, NumericType)]

# Calcula todas las métricas para todas las columnas numéricas en un solo paso
exprs = []
for c in numeric_cols:
    metrics = {
        "count": F.count(F.col(c)),
        "nulls": F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)),
        "zeros": F.sum(F.when(F.col(c) == 0, 1).otherwise(0)),
        "negatives": F.sum(F.when(F.col(c) < 0, 1).otherwise(0)),
        "min": F.min(F.col(c)),
        "max": F.max(F.col(c)),
        "mean": F.avg(F.col(c)),
        "median": F.expr(f'percentile_approx({c}, 0.5)'),
        "Q1": F.expr(f'percentile_approx({c}, 0.25)'),
        "Q3": F.expr(f'percentile_approx({c}, 0.75)'),
        "stddev": F.stddev(F.col(c)),
        "skewness": F.skewness(F.col(c)),
        "kurtosis": F.kurtosis(F.col(c)),
        "nunique": F.approx_count_distinct(F.col(c))
    }
    for metric_name, metric_func in metrics.items():
        exprs.append(metric_func.cast('double').alias(f"{c}__{metric_name}"))

result = df.agg(*exprs)

# Prepara la informacion para pivotar
data = []
for c, row in zip(result.columns, result.collect()[0]):
    column, metric = c.split('__', 1)
    data.append((column, metric, float(row)))

# Convierte los datos pivote en un DataFrame
df_result = spark.createDataFrame(data, ['Columna', 'Metrica', 'Valor'])

# Pivotar la columna "Metrica" para tener cada métrica como una columna
pivot_df = df_result.groupby('Columna').pivot('Metrica').max('Valor')
pivot_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ###iii. Features Actuales

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

df = spark.sql(f"""  SELECT 
                        * 
                    FROM 
                        dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_CASTED 
                """)

numeric_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, NumericType)]

# Calcula todas las métricas para todas las columnas numéricas en un solo paso
exprs = []
for c in numeric_cols:
    metrics = {
        "count": F.count(F.col(c)),
        "nulls": F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)),
        "zeros": F.sum(F.when(F.col(c) == 0, 1).otherwise(0)),
        "negatives": F.sum(F.when(F.col(c) < 0, 1).otherwise(0)),
        "min": F.min(F.col(c)),
        "max": F.max(F.col(c)),
        "mean": F.avg(F.col(c)),
        "median": F.expr(f'percentile_approx({c}, 0.5)'),
        "Q1": F.expr(f'percentile_approx({c}, 0.25)'),
        "Q3": F.expr(f'percentile_approx({c}, 0.75)'),
        "stddev": F.stddev(F.col(c)),
        "skewness": F.skewness(F.col(c)),
        "kurtosis": F.kurtosis(F.col(c)),
        "nunique": F.approx_count_distinct(F.col(c))
    }
    for metric_name, metric_func in metrics.items():
        exprs.append(metric_func.cast('double').alias(f"{c}__{metric_name}"))

result = df.agg(*exprs)

# Prepara la informacion para pivotar
data = []
for c, row in zip(result.columns, result.collect()[0]):
    column, metric = c.split('__', 1)
    value = float(row) if row is not None else 0.0
    data.append((column, metric, value))

# Convierte los datos pivote en un DataFrame
df_result = spark.createDataFrame(data, ['Columna', 'Metrica', 'Valor'])

# Pivotar la columna "Metrica" para tener cada métrica como una columna
pivot_df = df_result.groupby('Columna').pivot('Metrica').max('Valor')
pivot_df.write.format("delta").mode('overwrite').saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_CASTED_DP")

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   * 
# MAGIC from 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_CASTED_DP dp
# MAGIC WHERE 
# MAGIC   dp.nulls > dp.count;

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   datos.Te_periodo_ref
# MAGIC   , COUNT(datos.Te_rut)
# MAGIC   , SUM(CASE WHEN datos.ID_MAX_SALDO_CCT_12M IS NULL THEN 1 ELSE 0 END)  as Te_sin_cta_corr
# MAGIC   , COUNT(DISTINCT datos.Te_rut)                                        as Te_rut
# MAGIC   , COUNT(datos.Te_rut) - COUNT(DISTINCT datos.Te_rut)                  as Te_delta
# MAGIC from 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_CASTED datos
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1 DESC
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   fs.IE_PERIODO_REF
# MAGIC   , COUNT(DISTINCT fs.IE_RUT)
# MAGIC   , COUNT(fs.IE_RUT)
# MAGIC   , SUM(CASE WHEN fs.ID_RENTA IS NOT NULL THEN 1 ELSE 0 END)
# MAGIC   , SUM(CASE WHEN fs.ID_MAX_SALDO_CCT_12M IS NULL THEN 1 ELSE 0 END)
# MAGIC   , SUM(CASE WHEN fs.ID_AVG_SALDO_CCT_1M IS NULL THEN 1 ELSE 0 END)
# MAGIC FROM 
# MAGIC     prd_gld_da_feature_store.i_ai_fs_aum_409 fs
# MAGIC WHERE 
# MAGIC     IC_CATEGORIA_INVERSION = 'CAPTURA'
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1 DESC