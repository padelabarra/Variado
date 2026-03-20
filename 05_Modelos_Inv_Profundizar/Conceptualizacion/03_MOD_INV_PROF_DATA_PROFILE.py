# Databricks notebook source
import seaborn as sns
import matplotlib.pyplot as plt

# COMMAND ----------

# MAGIC %md
# MAGIC # Parametros

# COMMAND ----------

# Periodos que entran
data_table = dbutils.widgets.get("data_table")
period_column = dbutils.widgets.get("period_column")
client_column = dbutils.widgets.get("period_column")
train_start = int(dbutils.widgets.get("train_start"))
train_end = int(dbutils.widgets.get("train_end"))

# COMMAND ----------

# MAGIC %sql
# MAGIC OPTIMIZE prd_plt_da_teradata_backup.mp_bci_tablon_analitico_hist

# COMMAND ----------

# MAGIC %md #Codigo

# COMMAND ----------

# MAGIC %md
# MAGIC ### i. Tablon persona MP

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, row_number
from pyspark.sql.window import Window

df = spark.table("prd_plt_da_teradata_backup.mp_bci_tablon_analitico_hist")
df = spark.filter("prd_plt_da_teradata_backup.mp_bci_tablon_analitico_hist")
df_filtered = df.filter((col("fecha_ref") <= 202312)&(col("fecha_ref") > 202112))
windowSpec = Window.partitionBy("fecha_ref").orderBy("rut")
df2 = df_filtered.withColumn("row", row_number().over(windowSpec))
df_filtered2 = df2.filter(col("row") <= 5000)

# COMMAND ----------


numeric_cols = [f.name for f in df_filtered2.schema.fields if isinstance(f.dataType, NumericType)]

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

result = df_filtered2.agg(*exprs)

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
pivot_df.write.format("delta").mode('overwrite').saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ii. Tablon Original 409 y con PO

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   fs.IE_PERIODO_REF
# MAGIC   , COUNT(DISTINCT fs.IE_RUT)
# MAGIC   , COUNT(fs.IE_RUT)
# MAGIC   , SUM(CASE WHEN fs.ID_MAX_SALDO_CCT_12M IS NULL THEN 1 ELSE 0 END)
# MAGIC   , SUM(CASE WHEN fs.ID_AVG_SALDO_CCT_1M IS NULL THEN 1 ELSE 0 END)
# MAGIC FROM 
# MAGIC     prd_gld_da_feature_store.i_ai_fs_aum_409 fs
# MAGIC WHERE 
# MAGIC     IC_CATEGORIA_INVERSION = 'PROFUNDIZAR'
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1 DESC

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

df = spark.sql(f"""  SELECT 
                        features.*
                    FROM 
                        prd_gld_da_feature_store.i_ai_fs_aum_409 features
                    WHERE 
                        features.IE_PERIODO_REF between 202101 AND 202312
                        AND features.IC_CATEGORIA_INVERSION = 'PROFUNDIZAR'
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
pivot_df.write.format("delta").mode('overwrite').saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_409")

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

df = spark.sql(f"""  SELECT 
                        features.*
                    FROM 
                        dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
                    LEFT JOIN prd_gld_da_feature_store.i_ai_fs_aum_409 features
                        ON features.ie_rut = po.Te_rut
                        AND features.IE_PERIODO_REF = po.Te_periodo_ref
                        AND features.IC_CATEGORIA_INVERSION = 'PROFUNDIZAR'
                    WHERE 
                        po.Te_periodo_ref between 202101 AND 202312
                        AND po.Te_rut < 50e6    -- no empresa
                        AND po.Te_rut > 9e5     -- no muerto?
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
pivot_df.write.format("delta").mode('overwrite').saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_PO_EN_409")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED;

# COMMAND ----------

df = spark.sql("""
               SELECT * FROM (
                SELECT 
                    mp.Columna                           as Tc_columna
                    ,'Nulos'                             as Tc_nombre
                    ,mp.nulls / (mp.nulls + mp.count)    as Td_valores
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_409_PO mp
                UNION ALL
                SELECT 
                    mp.Columna                           as Tc_columna
                    ,'Zeros'                             as Tc_nombre
                    ,mp.zeros / (mp.nulls + mp.count)    as Td_valores
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_409_PO mp
                UNION ALL
                SELECT 
                    mp.Columna                           as Tc_columna
                    ,'Negativos'                         as Tc_nombre
                    ,mp.zeros / (mp.nulls + mp.count)    as Td_valores
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_409_PO mp
                    )A
                ORDER BY A.Tc_columna DESC
               """).toPandas()

palette = {'Nulos': "#c9101c", 'Zeros': "#0360a0", 'Negativos':'#009530'}

font_size = 35
plt.figure(figsize=(40,25))
barplot = sns.barplot(data=df, x='Td_valores', y='Tc_columna', hue='Tc_nombre', palette=palette)

for p in barplot.patches:
    if p.get_width() > 0: # Esto evita los problemas con barras sin valor
        barplot.annotate(
            format(p.get_width(), '.0%'), 
            (p.get_width(), p.get_y() + p.get_height() / 2.), 
            ha = 'center', 
            va = 'center', 
            xytext = (10, 0), 
            textcoords = 'offset points', 
            fontsize = font_size
        )

# Cambiamos el tamaño de la letra de los ejes
plt.xticks(fontsize=font_size, rotation=90)
plt.yticks(fontsize=font_size)
plt.xlabel("")
plt.ylabel("")
plt.legend(fontsize=font_size)
plt.show()

# COMMAND ----------

df = spark.sql("""
               SELECT * FROM (
                SELECT 
                    mp.Columna                           as Tc_columna
                    ,'Nulos'                             as Tc_nombre
                    ,mp.nulls / (mp.nulls + mp.count)    as Td_valores
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_PO_EN_409 mp
                UNION ALL
                SELECT 
                    mp.Columna                           as Tc_columna
                    ,'Zeros'                             as Tc_nombre
                    ,mp.zeros / (mp.nulls + mp.count)    as Td_valores
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_PO_EN_409 mp
                UNION ALL
                SELECT 
                    mp.Columna                           as Tc_columna
                    ,'Negativos'                         as Tc_nombre
                    ,mp.zeros / (mp.nulls + mp.count)    as Td_valores
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_PO_EN_409 mp
               )A
               ORDER BY A.Tc_columna DESC
               """).toPandas()

palette = {'Nulos': "#c9101c", 'Zeros': "#0360a0", 'Negativos':'#009530'}

font_size = 35
plt.figure(figsize=(40,25))
barplot = sns.barplot(data=df, x='Td_valores', y='Tc_columna', hue='Tc_nombre', palette=palette)

for p in barplot.patches:
    if p.get_width() > 0: # Esto evita los problemas con barras sin valor
        barplot.annotate(
            format(p.get_width(), '.0%'), 
            (p.get_width(), p.get_y() + p.get_height() / 2.), 
            ha = 'center', 
            va = 'center', 
            xytext = (10, 0), 
            textcoords = 'offset points', 
            fontsize = font_size
        )

# Cambiamos el tamaño de la letra de los ejes
plt.xticks(fontsize=font_size, rotation=90)
plt.yticks(fontsize=font_size)
plt.xlabel("")
plt.ylabel("")
plt.legend(fontsize=font_size)
plt.show()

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

# MAGIC %md
# MAGIC ####a. Cuantos son no cuenta-correntistas?

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   *
# MAGIC from 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
# MAGIC limit 10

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
                    WHERE te_periodo_ref_po > 202112 AND te_periodo_ref_po <=202312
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
# MAGIC SELECT 
# MAGIC   datos.columna,
# MAGIC   datos.nulls/(datos.count+datos.nulls)
# MAGIC FROM 
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_CASTED_DP datos
# MAGIC ORDER BY 2 DESC

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

df = spark.sql(f"""  SELECT 
                        * 
                    FROM 
                        dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS
                    WHERE te_periodo_ref_po > 202112 AND te_periodo_ref_po <=202312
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
pivot_df.write.format("delta").mode('overwrite').saveAsTable("dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS_DP")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   datos.columna,
# MAGIC   datos.nulls/(datos.count+datos.nulls)
# MAGIC FROM 
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLB_MOD_INV_PROF_MODEL_INV_DISP_ALL_DIMENSIONS datos
# MAGIC ORDER BY 2 DESC