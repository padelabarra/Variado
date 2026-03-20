# Databricks notebook source
# MAGIC %md
# MAGIC #Conceptualización Profundizar
# MAGIC Del proyecto de modelos de inversión, del modelo de **Profundizar** se tiene la necesidad de conceptualizar el problema para poder entender que buscamos.

# COMMAND ----------

# MAGIC %md
# MAGIC ##A. Inicializacion

# COMMAND ----------

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager as fm

# COMMAND ----------

def upDataFromDatabricksv2(dataframe, table, user, password):
  """
  Data desde Databricks a teradata
  """
  try :
      dataframe.write.format("jdbc")\
      .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,COLUMN_NAME=ON")\
      .option("driver", "com.teradata.jdbc.TeraDriver") \
      .option("dbtable", table) \
      .option("user", user) \
      .option("password", password) \
      .option("numPartitions", 5) \
      .option("truncate", True) \
      .mode('overwrite')\
      .save()
      responseDatabricks = "Datos Cargados en Teradata, tabla : {}".format(table)
      return responseDatabricks
  except Exception as e:
      raise Exception(str(e))

def readDataFromTeradata(query, table, user, password):
  """
  Leer datos desde teradata a Databricks para su uso
  """
  spark.sql("DROP TABLE IF EXISTS {0}".format(table))
  sdf = spark.read \
      .format("jdbc") \
      .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON")\
      .option("driver", "com.teradata.jdbc.TeraDriver") \
      .option("query", query) \
      .option("user", user) \
      .option("password", password) \
      .option("numPartitions", 8) \
      .load()
  sdf.write.format("delta").mode('overwrite').saveAsTable(table)
  return "Tabla creada"

def createHistplot(df, var, font_size=25, percentil=[20, 40, 60, 80, 100], my_palette = ['#007ed2', '#009539', '#0360a0'], figsize=(20,15), titulo = ""):
  """
  Crear histograma con percentiles en la grafica marcados y los valores representativos de dichos valores
  """
  df[var] = df[var].astype(float)
  fig, axs = plt.subplots(1,1, figsize=figsize)

  axs = sns.histplot(data=df, x=var, kde=True, alpha=0.5, color = my_palette[0])
  percentiles = np.percentile(df[var], percentil)

  # Get y limit to place percentile values nicely
  y_max = axs.get_ylim()[1]

  for idx, p in enumerate(percentiles):
    axs.axvline(p, c = my_palette[2], linewidth = 2, linestyle = 'dashed')
    axs.text(p, y_max * 0.95, str(round(p, 2)), horizontalalignment='left',color='black', size = font_size)

  axs.set_ylabel("", fontsize = font_size)
  axs.set_xlabel("", fontsize = font_size)  
  axs.set_title(var, fontsize=font_size) 
  axs.tick_params(axis='y', labelsize=font_size)
  axs.tick_params(axis='x', labelsize=font_size)
  axs.set_title(f'Distribución de {var} - {titulo}', fontsize=font_size)
  plt.legend(loc='upper right', fontsize=font_size - 5)
  plt.show()

def createHistplotbyVar(df, var, var_sep, font_size=25, figsize=(20,15)):
  """
  Crear histograma con percentiles en la grafica marcados y los valores representativos de dichos valores
  """
  df[var] = df[var].astype(float)
  var_sep_col = df[var_sep].unique()

  plt.figure(figsize=figsize)
  for idx, te_periodo in enumerate(var_sep_col):
    temp_df = df[df[var_sep] == te_periodo]
    ax = sns.kdeplot(data=temp_df, x=var, fill=True, alpha=0.5, label=f'{var_sep} = {te_periodo}')

  ax.set_ylabel("", fontsize = font_size)
  ax.set_xlabel(var, fontsize=font_size)
  ax.set_title(f'Distribución de {var} por {var_sep}', fontsize=font_size)
  ax.tick_params(axis='y', labelsize=font_size)
  ax.tick_params(axis='x', labelsize=font_size)
  plt.legend(loc='upper right', fontsize=font_size - 5)
  plt.show()

def fontForPlot():
  """
  Setear fuente de los graficos
  """
  path = "/Workspace/Repos/pdelabo@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
  prop = fm.FontProperties(fname=path)
  new_font = fm.FontEntry(fname=path, name=prop.get_name())
  sns.set(font=prop.get_name(), style = 'white')
  fm.fontManager.ttflist.append(new_font)
  return "Fuente seteada"

# COMMAND ----------

# MAGIC %md
# MAGIC ##B. Codigo

# COMMAND ----------

# MAGIC %md
# MAGIC ###1. PO
# MAGIC **Preguntas:**
# MAGIC 1. Inversión Mínima considerada como que cliente tiene o no inversion con BCI
# MAGIC > Usar filtro de al menos 100K, percentil 20 correspondiente a 80K
# MAGIC 2. Tiempo de inversión mínima
# MAGIC > Usar al menos **3 meses**, entre percentil 10 y 20 de tiempo proomedio que los clientes tienen saldo sobre 100K (como opción pueden ser 4 meses)
# MAGIC 3. Productos que entran en consideración para alguien que invierte?
# MAGIC > FFMM, DAP y productos de la corredora de bolsa
# MAGIC 4. Que periodos debiesemos considerar?
# MAGIC > 2021 a 2023 para entrenar (quizas 2024), limpiamos la efectos pandemia, estallido social y es un comportamiento creciente estable de inversiones.
# MAGIC 5. ¿Debiese entrar gente con AuM afuera?
# MAGIC > No, lo que queremos es incentivar la venta, y por definición del PO se tiene que son aquellos que **ya invierten**, luego queremos hacer _up-sellig_ o _cross - selling_

# COMMAND ----------

po = """SELECT 
                TRIM(Te_periodo_ref)    as Te_periodo_ref
                , Te_rut
                , Te_saldo_ini
                , ROUND(Td_porc_dap)    as Td_porc_dap
                , ROUND(Td_porc_ffmm)   as Td_porc_ffmm
                , ROUND(Td_porc_cbd)    as Td_porc_cdb
            FROM 
                DL_BP_BPriv.T_AI_AUM_MES
            """
readDataFromTeradata(po, "dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST", "pdelabo", "MACH3094")

# COMMAND ----------

# MAGIC %sql OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST

# COMMAND ----------

# MAGIC %md ####i. Inversion Minima a considerar
# MAGIC **Propuesta:** Usar filtro de al menos 100K, percentil 25 correspondiente a 80K

# COMMAND ----------

df = spark.sql("""
               SELECT 
                    po.Te_periodo_ref
                    , ROUND(po.Te_periodo_ref/100)  AS Te_periodo_year
                    , log10(po.Te_saldo_ini+1) AS Te_aum_log 
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST po
                WHERE 
                    po.Te_rut < 50e6
               """).toPandas()

createHistplot(df, "Te_aum_log")
createHistplotbyVar(df, "Te_aum_log", "Te_periodo_year")

# COMMAND ----------

createHistplot(df, "Te_aum_log", percentil=[10,20,25,50,75,80,90,100])

# COMMAND ----------

# MAGIC %md ####ii. Tiempo Minimo a Considerar
# MAGIC **Propuesta:** Usar al menos **3 meses**, entre percentil 10 y 20 de tiempo proomedio que los clientes tienen saldo sobre 100K (como opción pueden ser 4 meses)

# COMMAND ----------

df = spark.sql("""
               SELECT 
                    po.Te_rut
                    , MIN(Te_periodo_ref)   AS Tf_min_periodo
                    , MAX(Te_periodo_ref)   AS Tf_max_periodo
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST po
                WHERE 
                    po.Te_saldo_ini >= 100e3
                    and po.Te_rut < 50e6
                GROUP BY 1
               """).toPandas()

df['Fecha_Min'] = pd.to_datetime(df['Tf_min_periodo'].astype(str), format='%Y%m')
df['Fecha_Max'] = pd.to_datetime(df['Tf_max_periodo'].astype(str), format='%Y%m')
df['Months_Diff'] = (df['Fecha_Max'].dt.year - df['Fecha_Min'].dt.year) * 12 + df['Fecha_Max'].dt.month - df['Fecha_Min'].dt.month

createHistplot(df, "Months_Diff", percentil=[10,20,30,40,50,60,70,80,90,100])

# COMMAND ----------

# MAGIC %md
# MAGIC ####iii. Que periodos debiesemos considerar?
# MAGIC **Propuesta:** 2021 a 2023 para entrenar (quizas 2024), limpiamos la efectos pandemia, estallido social y es un comportamiento creciente estable de inversiones.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   hist.Te_periodo_ref
# MAGIC   , COUNT(DISTINCT hist.Te_rut)   AS Te_rut
# MAGIC   , SUM(hist.Te_saldo_ini)        AS Te_aum
# MAGIC   , SUM(hist.Te_saldo_ini * hist.Td_porc_cdb)        AS Te_cdb
# MAGIC   , SUM(hist.Te_saldo_ini * hist.Td_porc_ffmm)       AS Te_agf
# MAGIC   , SUM(hist.Te_saldo_ini * hist.Td_porc_dap)        AS Te_dap
# MAGIC   , SUM(CASE WHEN hist.Td_porc_dap > 0 THEN 1 ELSE 0 END)  AS Te_n_dap
# MAGIC   , SUM(CASE WHEN hist.Td_porc_ffmm > 0 THEN 1 ELSE 0 END) AS Te_n_fm
# MAGIC   , SUM(CASE WHEN hist.Td_porc_cdb > 0 THEN 1 ELSE 0 END)  AS Te_n_cdb
# MAGIC FROM
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST hist
# MAGIC GROUP BY 1
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ####iv. N de clientes actuales
# MAGIC Cuantos clientes existen dada las definiciones actuales

# COMMAND ----------

po = """SELECT 
            * 
        FROM 
            DL_BP_BPriv.T_AI_INV_ULTIMOS_3M
        """
readDataFromTeradata(po, "dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_CONCEPT", "pdelabo", "MACH3094")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   Te_periodo_ref
# MAGIC   , SUM(po.Te_flag_1m)
# MAGIC   , SUM(po.Te_flag_3m)
# MAGIC   , SUM(po.Te_flag_6m)
# MAGIC   , SUM(po.Te_flag_12m)
# MAGIC FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_CONCEPT po
# MAGIC GROUP BY Te_periodo_ref
# MAGIC ORDER BY Te_periodo_ref
# MAGIC ;

# COMMAND ----------

# MAGIC %md
# MAGIC ####v. N de clientes propuesto
# MAGIC **Propuesta**: Clientes con al menos 100K invertidos, por al menos 3 Meses

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH base_table AS (
# MAGIC   SELECT 
# MAGIC       Te_rut
# MAGIC     , Te_periodo_ref
# MAGIC     , Te_saldo_ini
# MAGIC     , LAG(te_saldo_ini, 1) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) AS prev1_te_saldo_ini
# MAGIC     , LAG(te_saldo_ini, 2) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) AS prev2_te_saldo_ini
# MAGIC     , LAG(te_saldo_ini, 3) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) AS prev3_te_saldo_ini
# MAGIC   FROM
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST
# MAGIC ),
# MAGIC
# MAGIC flag_base AS (
# MAGIC   SELECT 
# MAGIC       Te_rut
# MAGIC     , Te_periodo_ref
# MAGIC     , CASE WHEN Te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_current
# MAGIC     , CASE WHEN prev1_te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_prev1
# MAGIC     , CASE WHEN prev2_te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_prev2
# MAGIC     , CASE WHEN prev3_te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_prev3
# MAGIC   FROM 
# MAGIC     base_table
# MAGIC )
# MAGIC
# MAGIC SELECT 
# MAGIC   base.Te_periodo_ref
# MAGIC   , SUM(case when base.te_rut < 50e6 then 1 else 0 end) as Te_pn
# MAGIC   , COUNT(DISTINCT base.Te_rut) Te_rut
# MAGIC FROM
# MAGIC   flag_base base
# MAGIC WHERE 
# MAGIC   flag_current + flag_prev1 + flag_prev2 + flag_prev3 = 4 -- se cumplen ambas condiciones
# MAGIC GROUP BY 1
# MAGIC ORDER BY 1 DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH base_table AS (
# MAGIC   SELECT 
# MAGIC       Te_rut
# MAGIC     , Te_periodo_ref
# MAGIC     , Te_saldo_ini
# MAGIC     , LAG(te_saldo_ini, 1) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) AS prev1_te_saldo_ini
# MAGIC     , LAG(te_saldo_ini, 2) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) AS prev2_te_saldo_ini
# MAGIC     , LAG(te_saldo_ini, 3) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) AS prev3_te_saldo_ini
# MAGIC   FROM
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST
# MAGIC ),
# MAGIC
# MAGIC flag_base AS (
# MAGIC   SELECT 
# MAGIC       Te_rut
# MAGIC     , Te_periodo_ref
# MAGIC     , CASE WHEN Te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_current
# MAGIC     , CASE WHEN prev1_te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_prev1
# MAGIC     , CASE WHEN prev2_te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_prev2
# MAGIC     , CASE WHEN prev3_te_saldo_ini >= 100e3 THEN 1 ELSE 0 END as flag_prev3
# MAGIC   FROM 
# MAGIC     base_table
# MAGIC )
# MAGIC
# MAGIC SELECT 
# MAGIC   base.Te_periodo_ref
# MAGIC   , base.Te_rut
# MAGIC FROM
# MAGIC   flag_base base
# MAGIC WHERE 
# MAGIC   flag_current + flag_prev1 + flag_prev2 + flag_prev3 = 4 -- se cumplen ambas condiciones
# MAGIC   AND base.Te_rut>10e3

# COMMAND ----------

_sqldf.createOrReplaceTempView("temp_po_prof")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO (
# MAGIC   SELECT 
# MAGIC     Te_periodo_ref
# MAGIC     , Te_rut
# MAGIC     , LEAD(Te_periodo_ref, 1, 0) OVER (PARTITION BY Te_rut ORDER BY Te_periodo_ref) as Te_periodo_ref_next
# MAGIC   FROM temp_po_prof base
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO

# COMMAND ----------

# MAGIC %md
# MAGIC ###2. Target
# MAGIC **Preguntas:**
# MAGIC 1. Inversión mínima considerada como éxito
# MAGIC > Exito la inversión debiese ser mayor a 40k (percentil 10 en inversion), versus 10K -percentil 10- en envio a la competencia.
# MAGIC 2. Plazo para realizar la inversión: 
# MAGIC > Mes siguiente?
# MAGIC 3. Debiese ser por producto?
# MAGIC > Es propensión a invertir, independiente de lo que toma

# COMMAND ----------

# MAGIC %md
# MAGIC ####i. Inversión mínima considerada como éxito - BCI

# COMMAND ----------

target = """SELECT * FROM DL_BP_BPriv.T_AI_MAESTRO_EVENTOS_CONS"""
readDataFromTeradata(target, "dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS", "pdelabo", "MACH3094")

# COMMAND ----------

# MAGIC %sql OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS

# COMMAND ----------

# MAGIC %sql
# MAGIC select min(tf_fecha), max(tf_fecha) from dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS;

# COMMAND ----------

df = spark.sql("""
               SELECT 
                    maestro.Tf_fecha
                    , maestro.Tc_origen
                    , log10(ABS(maestro.Te_monto)+1) AS Te_monto_log 
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS maestro
                WHERE
                    TRIM(maestro.Tc_tipo_evento) = 'Inversion'
                    AND maestro.Te_rut < 50e6
               """).toPandas()

createHistplot(df, "Te_monto_log",percentil=[10,20,30,40,50,60,70,80,90,100])
createHistplotbyVar(df, "Te_monto_log", "Tc_origen")

# COMMAND ----------

spark.sql("""
          CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO AS (
            SELECT 
                YEAR(maestro.Tf_fecha) * 100 + MONTH(maestro.Tf_fecha)  as Te_periodo
                , maestro.Te_rut
                , SUM(maestro.Te_monto) AS Te_monto 
            FROM 
                dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS maestro
            WHERE
                TRIM(maestro.Tc_tipo_evento) IN ('Inversion', 'Rescate')
                AND maestro.Te_rut < 50e6 
            GROUP BY
                Te_periodo
                , maestro.Te_rut
          )""")

df = spark.sql("""
               SELECT 
                    maestro.Te_periodo
                    , CASE WHEN maestro.Te_monto < 0 THEN -1 ELSE 1 END *log10(ABS(maestro.Te_monto)+1) AS Te_monto_log 
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
               """).toPandas()

createHistplot(df, "Te_monto_log",percentil=[10,20,30,40,50,60,70,80,90,100])

# COMMAND ----------

df = spark.sql("""
               SELECT 
                    maestro.Te_periodo
                    , log10(ABS(-1*maestro.Te_monto)+1) AS Te_monto_log 
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
                WHERE
                    maestro.Te_monto < 0 
               """).toPandas()

createHistplot(df, "Te_monto_log",percentil=[10,20,30,40,50,60,70,80,90,100])

# COMMAND ----------

# MAGIC %md
# MAGIC ####ii. Inversión mínima considerada como éxito - Competencia

# COMMAND ----------

target = """SELECT * FROM DL_BP_BPriv.T_AI_MOD_INV_PROF_DISPCOMP"""
readDataFromTeradata(target, "dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP", "pdelabo", "MACH3094")

# COMMAND ----------

# MAGIC %sql OPTIMIZE dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP

# COMMAND ----------

df = spark.sql("""
                SELECT
                    disp.Tc_nombre_categoria                    Tc_origen
                    , log10(ABS(disp.Te_monto_neto_disp) + 1)   Te_monto_log
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP disp
                WHERE 
                    disp.Te_monto_neto_disp < 0
                    AND disp.Td_rut_cliente < 50e6
               """).toPandas()

createHistplot(df, "Te_monto_log", percentil=[10,20,30,40,50,60,70,80,90,100])
createHistplotbyVar(df, "Te_monto_log", "Tc_origen")

# COMMAND ----------

# MAGIC %md
# MAGIC ####iii. N eventos actuales
# MAGIC **Problema:** Sucio principalmente por el tema de que hay mas DAP

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   Te_periodo_ref
# MAGIC   , SUM(Te_flag_inv)
# MAGIC   , SUM(Te_flag_dap)
# MAGIC   , SUM(Te_flag_rv)
# MAGIC   , SUM(Te_flag_fm)
# MAGIC FROM(
# MAGIC     SELECT 
# MAGIC       Te_rut
# MAGIC       , YEAR(Tf_fecha)*100 + MONTH(Tf_fecha) 	as Te_periodo_ref
# MAGIC       , SUM(Te_monto)                      	as Te_monto_inv
# MAGIC       , CASE WHEN Te_monto_inv > 0 THEN 1 ELSE 0 END 					as Te_flag_inv
# MAGIC       , SUM(CASE WHEN Tc_origen = 'DAP' 	THEN Te_monto ELSE 0 END) 	as Te_monto_dap
# MAGIC       , CASE WHEN Te_monto_dap > 0 THEN 1 ELSE 0 END 					as Te_flag_dap
# MAGIC       , SUM(CASE WHEN Tc_origen = 'RV' 	THEN Te_monto ELSE 0 END) 	as Te_monto_rv
# MAGIC       , CASE WHEN Te_monto_rv > 0 THEN 1 ELSE 0 END 					as Te_flag_rv
# MAGIC       , SUM(CASE WHEN Tc_origen = 'FM' 	THEN Te_monto ELSE 0 END) 	as Te_monto_fm
# MAGIC       , CASE WHEN Te_monto_fm > 0 THEN 1 ELSE 0 END 					as Te_flag_fm
# MAGIC     FROM 
# MAGIC       dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS
# MAGIC     GROUP BY 
# MAGIC       Te_rut
# MAGIC       ,	Te_periodo_ref)A
# MAGIC GROUP BY 1

# COMMAND ----------

# MAGIC %md
# MAGIC ####iv. N eventos nuevos
# MAGIC **Problema:** Sucio principalmente por el tema de que hay mas DAP en los eventos

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   Te_periodo_ref
# MAGIC   , COUNT(DISTINCT Te_rut)
# MAGIC FROM (
# MAGIC       SELECT
# MAGIC         Te_periodo_ref
# MAGIC         , Te_rut
# MAGIC         , SUM(Te_monto_inv)   Te_inv
# MAGIC       FROM(
# MAGIC           SELECT 
# MAGIC             Te_rut
# MAGIC             , YEAR(Tf_fecha)*100 + MONTH(Tf_fecha) 	as Te_periodo_ref
# MAGIC             , SUM(Te_monto)                      	  as Te_monto_inv
# MAGIC           FROM 
# MAGIC             dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS
# MAGIC           GROUP BY Te_rut,	Te_periodo_ref
# MAGIC           UNION ALL 
# MAGIC           SELECT 
# MAGIC             Td_rut_cliente                              as Te_rut
# MAGIC             , YEAR(Tf_dia_ref)*100 + MONTH(Tf_dia_ref) 	as Te_periodo_ref
# MAGIC             , SUM(-1*Te_monto_neto_disp)                as Te_monto_inv
# MAGIC           FROM 
# MAGIC             dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP
# MAGIC           GROUP BY Te_rut,	Te_periodo_ref
# MAGIC           )A
# MAGIC       GROUP BY 1,2 
# MAGIC       HAVING Te_inv > 30e3
# MAGIC       )A
# MAGIC WHERE 
# MAGIC   Te_periodo_ref < 202401
# MAGIC GROUP BY 1

# COMMAND ----------

# MAGIC %md
# MAGIC ###3. Analisis por Segmento

# COMMAND ----------

seg = """
SELECT
	cli.CLI_RUT	AS Td_rut
    , CASE
        WHEN TRIM(seg.atb_bnc) = 'PR' THEN 'Banca Privada' 
        WHEN TRIM(seg.atb_bnc) = 'PBP' AND CAST(seg.CNL_COD AS INT) IN (470, 476, 477, 478, 746) THEN 'Preferencial Mas'
        WHEN TRIM(seg.atb_bnc) = 'PBP' AND CAST(seg.CNL_COD AS INT) NOT IN (470, 476, 477, 478, 746) THEN 'Preferencial'
        WHEN TRIM(seg.atb_bnc) = 'PRE' THEN 'Premier'
        WHEN TRIM(seg.atb_bnc) IN ('PP', 'PBU', 'PBM') THEN 'Persona'
        WHEN TRIM(seg.atb_bnc) IN ('PMN', 'PME' , 'EPM' , 'PM' , 'PMR' , 'ME') THEN 'PYME'
        ELSE CASE   WHEN cli.CLI_RUT > 50e6 THEN 'EMPRESA' 
                    ELSE 'Sin Segmento'
             END
    END AS Tc_nuevo_segmento
FROM 
	EDW_SEMLAY_VW.CLI cli
LEFT JOIN EDW_SEMLAY_VW.CLI_ATB seg
	ON TRIM(cli.cli_cic) = TRIM(seg.cli_cic)
"""
readDataFromTeradata(seg, "dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS", "pdelabo", "MACH3094")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC     po.Te_periodo_ref
# MAGIC     , COALESCE(seg.Tc_nuevo_segmento, "Sin cruce") Tc_nuevo_segmento
# MAGIC     , COUNT(po.Te_rut)
# MAGIC     , SUM(po.Te_saldo_ini) 
# MAGIC FROM 
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST po
# MAGIC LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
# MAGIC     ON po.Te_rut = seg.Td_rut
# MAGIC WHERE 
# MAGIC     po.Te_rut < 50e6
# MAGIC GROUP BY
# MAGIC     po.Te_periodo_ref
# MAGIC     , seg.Tc_nuevo_segmento
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #####i. Inversion Minima

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   *
# MAGIC FROM 
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST po
# MAGIC LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
# MAGIC     ON po.Te_rut = seg.Td_rut
# MAGIC WHERE 
# MAGIC     po.Te_rut = 18928800

# COMMAND ----------

df = spark.sql("""
               SELECT 
                    po.Te_periodo_ref
                    , seg.Tc_nuevo_segmento
                    , ROUND(po.Te_periodo_ref/100)  AS Te_periodo_year
                    , log10(po.Te_saldo_ini+1) AS Te_aum_log 
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST po
                INNER JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
                    ON po.Te_rut = seg.Td_rut
                    AND seg.Tc_nuevo_segmento NOT IN ('PYME, EMPRESA')
               """).toPandas()

createHistplot(df[df["Tc_nuevo_segmento"] == "Preferencial Mas"], "Te_aum_log", percentil = [10,30,50,70,90], titulo="Preferencial Mas")
createHistplot(df[df["Tc_nuevo_segmento"] == "Preferencial"], "Te_aum_log", percentil = [10,30,50,70,90],titulo="Preferencial")
createHistplot(df[df["Tc_nuevo_segmento"] == "Premier"], "Te_aum_log", percentil = [10,30,50,70,90], titulo="Premier")
createHistplot(df[df["Tc_nuevo_segmento"] == "Persona"], "Te_aum_log", percentil = [10,30,50,70,90], titulo="Persona")
createHistplotbyVar(df, "Te_aum_log", "Tc_nuevo_segmento")
#createHistplot(df[df["Tc_nuevo_segmento"] == "Sin Segmento"], "Te_aum_log")
#createHistplot(df[df["Tc_nuevo_segmento"] == None], "Te_aum_log")

# COMMAND ----------

# MAGIC %md
# MAGIC #####ii. Exito minimo o disparo

# COMMAND ----------

df = spark.sql("""
               SELECT 
                    maestro.Tf_fecha
                    , COALESCE(seg.Tc_nuevo_segmento, "Sin Segmento")   AS Tc_nuevo_segmento
                    , log10(ABS(maestro.Te_monto)+1)                    AS Te_monto_log 
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS maestro
                INNER JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
                    ON maestro.Te_rut = seg.Td_rut
                    AND seg.Tc_nuevo_segmento NOT IN ('PYME, EMPRESA')
                WHERE
                    TRIM(maestro.Tc_tipo_evento) = 'Inversion'
               """).toPandas()

createHistplot(df, "Te_monto_log",percentil=[10,20,30,40,50,60,70,80,90,100])
createHistplotbyVar(df, "Te_monto_log", "Tc_nuevo_segmento")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC     YEAR(maestro.Tf_fecha)*100 + MONTH(maestro.Tf_fecha)  AS Te_periodo_ref
# MAGIC     , COALESCE(seg.Tc_nuevo_segmento, "Sin cruce")        AS Tc_nuevo_segmento
# MAGIC     , COUNT(maestro.Te_rut)                               AS Te_rut
# MAGIC     , SUM(maestro.Te_monto)                               AS Te_monto
# MAGIC FROM 
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS maestro
# MAGIC LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
# MAGIC     ON maestro.Te_rut = seg.Td_rut
# MAGIC WHERE 
# MAGIC   maestro.Tc_tipo_evento = 'Inversion'
# MAGIC   AND maestro.Te_monto > 0
# MAGIC GROUP BY
# MAGIC     Te_periodo_ref
# MAGIC     ,Tc_nuevo_segmento
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ####iii. Neto por segmento

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO limit 10;

# COMMAND ----------

df = spark.sql("""
               SELECT 
                    maestro.Te_periodo
                    , maestro.Tc_origen
                    , seg.Tc_nuevo_segmento
                    , CASE WHEN maestro.Te_monto < 0 THEN -1 ELSE 1 END * log10(ABS(maestro.Te_monto)+1) AS Te_monto_log 
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
                LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
                    ON maestro.Te_rut = seg.Td_rut
                WHERE 
                    maestro.Te_monto > 0
               """).toPandas()

createHistplot(df, "Te_monto_log",percentil=[10,20,30,40,50,60,70,80,90,100])
createHistplotbyVar(df, "Te_monto_log", "Tc_nuevo_segmento")

# COMMAND ----------

createHistplot(df[df["Tc_nuevo_segmento"] == "Preferencial Mas"], "Te_monto_log", percentil = [10,30,50,70,90], titulo="Preferencial Mas")
createHistplot(df[df["Tc_nuevo_segmento"] == "Preferencial"], "Te_monto_log", percentil = [10,30,50,70,90],titulo="Preferencial")
createHistplot(df[df["Tc_nuevo_segmento"] == "Premier"], "Te_monto_log", percentil = [10,30,50,70,90], titulo="Premier")
createHistplot(df[df["Tc_nuevo_segmento"] == "Persona"], "Te_monto_log", percentil = [10,30,50,70,90], titulo="Persona")
#createHistplot(df[df["Tc_nuevo_segmento"] == "Sin Segmento"], "Te_aum_log")
#createHistplot(df[df["Tc_nuevo_segmento"] == None], "Te_aum_log")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO
# MAGIC (
# MAGIC   SELECT
# MAGIC     disp.Te_anomes_ref        as Te_periodo_ref
# MAGIC     , disp.Td_rut_cliente     as Te_rut
# MAGIC     , SUM(disp.Te_monto_neto_disp) as Te_monto
# MAGIC   FROM 
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP disp
# MAGIC   GROUP BY 1,2
# MAGIC )

# COMMAND ----------

# MAGIC %md
# MAGIC ####iv. N de clientes por segmento

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC     po.Te_periodo_ref
# MAGIC     , seg.Tc_nuevo_segmento
# MAGIC     , COUNT(*)
# MAGIC FROM 
# MAGIC     dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_DIST po
# MAGIC INNER JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
# MAGIC     ON po.Te_rut = seg.Td_rut
# MAGIC     AND seg.Tc_nuevo_segmento NOT IN ('PYME, EMPRESA')
# MAGIC GROUP BY 1,2

# COMMAND ----------

# MAGIC %md
# MAGIC ###4. Modelamiento
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ####i. Probando tramos

# COMMAND ----------

# MAGIC %md
# MAGIC De la distribución anterior, cortes tentativos serían:
# MAGIC 1. 10K - 100K: 10º a 20º
# MAGIC 2. 100K - 1M: 10º a 40º
# MAGIC 3. 1M - 5M: 40º a 60º
# MAGIC 4. 5M - 20M: 60º a 80º
# MAGIC 5. 20M - 100M: 80º a 100º
# MAGIC 6. +100M: 
# MAGIC
# MAGIC > Interesante notar que hay pocas operaciones del tramo 1, y que es constante la proporcion de clientes que invierten segun tramo (suma de DISP + INV BCI)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT  
# MAGIC   A.Te_periodo_ref
# MAGIC   , A.Tc_nuevo_segmento
# MAGIC   , A.Te_tramo
# MAGIC   , COUNT(DISTINCT A.Te_rut)  as N_cli
# MAGIC FROM (
# MAGIC     SELECT 
# MAGIC           po.Te_periodo_ref
# MAGIC           , po.Te_rut
# MAGIC           , COALESCE(seg.Tc_nuevo_segmento, "Sin Segmento") AS Tc_nuevo_segmento
# MAGIC           , COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0)      AS Te_monto_log 
# MAGIC           ,
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e6  THEN 6 ELSE
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 20e6   THEN 5 ELSE 
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 5e6    THEN 4 ELSE
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 1e6    THEN 3 ELSE
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e3  THEN 2 ELSE
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 10e3   THEN 1 ELSE 0 END
# MAGIC             END END END END END                  
# MAGIC           AS Te_tramo
# MAGIC       FROM 
# MAGIC         dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
# MAGIC       LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO disp
# MAGIC         ON po.Te_rut = disp.Te_rut
# MAGIC         AND po.Te_periodo_ref_next = disp.Te_periodo_ref
# MAGIC       LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
# MAGIC         ON po.Te_rut = maestro.Te_rut
# MAGIC         AND po.Te_periodo_ref_next = maestro.Te_periodo
# MAGIC       LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
# MAGIC           ON po.Te_rut = seg.Td_rut
# MAGIC       WHERE
# MAGIC         seg.Tc_nuevo_segmento NOT IN ('PYME', 'EMPRESA')
# MAGIC       )A
# MAGIC GROUP BY 1,2,3

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

df = spark.sql("""
               SELECT  
                A.Te_periodo_ref
                , A.Te_tramo
                , COUNT(*)  as N_eventos
              FROM (
                  SELECT 
                        po.Te_periodo_ref
                        , po.Te_rut
                        , COALESCE(seg.Tc_nuevo_segmento, "Sin Segmento") AS Tc_nuevo_segmento
                        , COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0)      AS Te_monto_log 
                        ,
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e6  THEN 6 ELSE
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 20e6   THEN 5 ELSE 
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 5e6    THEN 4 ELSE
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 1e6    THEN 3 ELSE
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e3  THEN 2 ELSE
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 10e3   THEN 1 ELSE 0 END
                          END END END END END                  
                        AS Te_tramo
                    FROM 
                      dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
                    LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO disp
                      ON po.Te_rut = disp.Te_rut
                      AND po.Te_periodo_ref_next = disp.Te_periodo_ref
                    LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
                      ON po.Te_rut = maestro.Te_rut
                      AND po.Te_periodo_ref_next = maestro.Te_periodo
                    LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
                        ON po.Te_rut = seg.Td_rut
                    WHERE
                      seg.Tc_nuevo_segmento NOT IN ('PYME', 'EMPRESA')
                    )A
              WHERE 
                A.Te_tramo <>0
              GROUP BY 1,2
               """).toPandas()
df['Te_periodo_ref'] = pd.to_datetime(df['Te_periodo_ref'], format='%Y%m')
periodo_totals = df.groupby('Te_periodo_ref')['N_eventos'].sum()
df['total'] = df['Te_periodo_ref'].map(periodo_totals)
df['porcentaje'] = (df['N_eventos'] / df['total']) * 100
print(df[(df.Te_tramo == 0)&(df.Te_periodo_ref == '2020-07-01')].head(10))

# Creando el gráfico de líneas
plt.figure(figsize=(1,10))
font_size = 14
plot = sns.lineplot(data=df, x='Te_periodo_ref', y='porcentaje', hue='Te_tramo')
plot.set_ylabel("", fontsize = font_size)
plot.set_xlabel('Periodo', fontsize = font_size)  
plot.set_title('Porcentaje de eventos por Tramo', fontsize=font_size) 
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC ####ii. Dos modelos: Afluente y digital

# COMMAND ----------

# MAGIC %md
# MAGIC Dada las diferencias entre los segmentos, conviene probar más de un modelo?
# MAGIC Patricio Aguila sugiere:
# MAGIC
# MAGIC 1. **Modelo para segmentos retail:** apoyando estrategia de crecimiento de los segmentos pequeños
# MAGIC 2. **Modelo para segmentos afluentes:** crecimiento de la mano de clientes de mayor valor, Preferencial Más y Preferencial (_High Net Worth_).

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT  
# MAGIC   A.Te_periodo_ref
# MAGIC   , A.Tc_nuevo_segmento
# MAGIC   , A.Te_tramo
# MAGIC   , COUNT(*)                  AS Te_n_eventos
# MAGIC   , COUNT(DISTINCT A.Te_rut)  AS Te_n_cli
# MAGIC   , AVG(A.Te_monto_total)     AS Td_avg_total
# MAGIC   , AVG(A.Te_monto_disp)      AS Td_avg_disp
# MAGIC   , AVG(A.Te_monto_inv)       AS Td_avg_inv 
# MAGIC   , MEDIAN(A.Te_monto_total)  AS Td_median_total
# MAGIC   , MEDIAN(A.Te_monto_disp)   AS Td_median_disp
# MAGIC   , MEDIAN(A.Te_monto_inv)    AS Td_median_inv
# MAGIC FROM (
# MAGIC     SELECT 
# MAGIC           po.Te_periodo_ref
# MAGIC           , po.Te_rut
# MAGIC           , seg.Tc_nuevo_segmento                           AS Tc_nuevo_segmento
# MAGIC           , COALESCE(maestro.Te_monto, 0)                   AS Te_monto_inv
# MAGIC           , -1*COALESCE(disp.Te_monto, 0)                                   AS Te_monto_disp 
# MAGIC           , COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0)      AS Te_monto_total 
# MAGIC           , 
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e6  THEN 6 ELSE
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 20e6   THEN 5 ELSE 
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 5e6    THEN 4 ELSE
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 1e6    THEN 3 ELSE
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e3  THEN 2 ELSE
# MAGIC             CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 10e3   THEN 1 ELSE 0 END
# MAGIC             END END END END END                  
# MAGIC           AS Te_tramo
# MAGIC       FROM 
# MAGIC         dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
# MAGIC       LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO disp
# MAGIC         ON po.Te_rut = disp.Te_rut
# MAGIC         AND po.Te_periodo_ref_next = disp.Te_periodo_ref
# MAGIC       LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
# MAGIC         ON po.Te_rut = maestro.Te_rut
# MAGIC         AND po.Te_periodo_ref_next = maestro.Te_periodo
# MAGIC       LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
# MAGIC           ON po.Te_rut = seg.Td_rut
# MAGIC       WHERE
# MAGIC         seg.Tc_nuevo_segmento NOT IN ('PYME', 'EMPRESA', 'Sin Segmento')
# MAGIC         AND po.Te_rut < 50e6
# MAGIC         AND seg.Tc_nuevo_segmento IS NOT NULL
# MAGIC       )A
# MAGIC GROUP BY 1,2,3

# COMMAND ----------

# MAGIC %md
# MAGIC #####A. Heatmap

# COMMAND ----------

df_heatmap = spark.sql("""
                        SELECT  
                        A.Tc_nuevo_segmento       as Tc_segmento
                        , A.Te_tramo
                        , COUNT(*)                  AS Te_n_eventos
                        , COUNT(DISTINCT A.Te_rut)  AS Te_n_cli
                        , AVG(A.Te_monto_total)/1e6     AS Td_avg_total
                        , AVG(A.Te_monto_disp)      AS Td_avg_disp
                        , AVG(A.Te_monto_inv)       AS Td_avg_inv 
                        , MEDIAN(A.Te_monto_total)  AS Td_median_total
                        , MEDIAN(A.Te_monto_disp)   AS Td_median_disp
                        , MEDIAN(A.Te_monto_inv)    AS Td_median_inv
                        FROM (
                            SELECT 
                                po.Te_periodo_ref
                                , po.Te_rut
                                , seg.Tc_nuevo_segmento                           AS Tc_nuevo_segmento
                                , COALESCE(maestro.Te_monto, 0)                   AS Te_monto_inv
                                , -1*COALESCE(disp.Te_monto, 0)                                   AS Te_monto_disp 
                                , COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0)      AS Te_monto_total 
                                , 
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e6  THEN 6 ELSE
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 20e6   THEN 5 ELSE 
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 5e6    THEN 4 ELSE
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 1e6    THEN 3 ELSE
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e3  THEN 2 ELSE
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 10e3   THEN 1 ELSE 0 END
                                    END END END END END                  
                                AS Te_tramo
                            FROM 
                                dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
                            LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO disp
                                ON po.Te_rut = disp.Te_rut
                                AND po.Te_periodo_ref_next = disp.Te_periodo_ref
                            LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
                                ON po.Te_rut = maestro.Te_rut
                                AND po.Te_periodo_ref_next = maestro.Te_periodo
                            LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
                                ON po.Te_rut = seg.Td_rut
                            WHERE
                                seg.Tc_nuevo_segmento NOT IN ('PYME', 'EMPRESA', 'Sin Segmento')
                                AND po.Te_rut < 50e6
                                AND seg.Tc_nuevo_segmento IS NOT NULL
                            )A
                        WHERE
                            A.Te_periodo_ref BETWEEN 202101 AND 202312
                        GROUP BY 1,2
                       """).toPandas()

print(df_heatmap.columns)
font_size = 40
variables = ['Te_n_cli', 'Te_n_eventos']

fontForPlot()

for var in variables:
    df_heatmap[var] = pd.to_numeric(df_heatmap[var], errors='coerce')

# Crea una nueva figura
plt.figure(figsize=(60, 20))

# Para cada variable, crea un subplot y realiza el heatmap
for i, var in enumerate(variables, 1):
    df_filtered = df_heatmap[df_heatmap[var].notna()]
    df_bars_temp = df_filtered.pivot(index='Tc_segmento', columns='Te_tramo', values=var)
    
    plt.subplot(1, 3, i)

    if var == "Ratio Clientes" or var == "Ratio Monto":
        heatmap = sns.heatmap(df_bars_temp, cmap="YlGnBu", annot=True, linewidths=.5, 
                        annot_kws={"size": font_size}, fmt= ".2f", cbar=False)
    else:
        heatmap = sns.heatmap(df_bars_temp, cmap="YlGnBu", annot=True, linewidths=.5, 
                        annot_kws={"size": font_size}, fmt= ".0f", cbar=False)
    plt.title(var, size=font_size)
    heatmap.set_xlabel('')
    heatmap.set_ylabel('')
    heatmap.tick_params(axis='x', labelsize=font_size)
    heatmap.tick_params(axis='y', labelsize=font_size)
    heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=font_size, rotation=0)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####B. Heatmap ratios

# COMMAND ----------

df_heatmap = spark.sql("""
                        SELECT  
                        A.Tc_nuevo_segmento       as Tc_segmento
                        , A.Te_tramo
                        , COUNT(*)                  AS Te_n_eventos
                        , COUNT(DISTINCT A.Te_rut)  AS Te_n_cli
                        , AVG(A.Te_monto_total)/1e6     AS Td_avg_total
                        , AVG(A.Te_monto_disp)      AS Td_avg_disp
                        , AVG(A.Te_monto_inv)       AS Td_avg_inv 
                        , MEDIAN(A.Te_monto_total)  AS Td_median_total
                        , MEDIAN(A.Te_monto_disp)   AS Td_median_disp
                        , MEDIAN(A.Te_monto_inv)    AS Td_median_inv
                        FROM (
                            SELECT 
                                po.Te_periodo_ref
                                , po.Te_rut
                                , seg.Tc_nuevo_segmento                           AS Tc_nuevo_segmento
                                , COALESCE(maestro.Te_monto, 0)                   AS Te_monto_inv
                                , -1*COALESCE(disp.Te_monto, 0)                                   AS Te_monto_disp 
                                , COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0)      AS Te_monto_total 
                                , 
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e6  THEN 6 ELSE
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 20e6   THEN 5 ELSE 
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 5e6    THEN 4 ELSE
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 1e6    THEN 3 ELSE
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e3  THEN 2 ELSE
                                    CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 10e3   THEN 1 ELSE 0 END
                                    END END END END END                  
                                AS Te_tramo
                            FROM 
                                dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
                            LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO disp
                                ON po.Te_rut = disp.Te_rut
                                AND po.Te_periodo_ref_next = disp.Te_periodo_ref
                            LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
                                ON po.Te_rut = maestro.Te_rut
                                AND po.Te_periodo_ref_next = maestro.Te_periodo
                            LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
                                ON po.Te_rut = seg.Td_rut
                            WHERE
                                seg.Tc_nuevo_segmento NOT IN ('PYME', 'EMPRESA', 'Sin Segmento')
                                AND po.Te_rut < 50e6
                                AND seg.Tc_nuevo_segmento IS NOT NULL
                            )A
                        WHERE
                            A.Te_periodo_ref BETWEEN 202101 AND 202312
                        GROUP BY 1,2
                       """).toPandas()

print(df_heatmap.columns)
font_size = 40
variables = ['Te_n_cli', 'Te_n_eventos']

fontForPlot()

for var in variables:
    df_heatmap[var] = pd.to_numeric(df_heatmap[var], errors='coerce')

# Crea una nueva figura
plt.figure(figsize=(60, 15))

# Para cada variable, crea un subplot y realiza el heatmap
for i, var in enumerate(variables, 1):
    df_filtered = df_heatmap[df_heatmap[var].notna()]
    df_bars_temp = df_filtered.pivot(index='Tc_segmento', columns='Te_tramo', values=var)
    
    # Sumamos las filas
    row_sums = df_bars_temp.sum(axis=1)
    
    # Calculamos el ratio para cada celda con la suma de su fila
    df_ratio = df_bars_temp.div(row_sums, axis=0)

    plt.subplot(1, 3, i)

    # Utilizamos df_ratio en lugar de df_bars_temp para el heatmap
    heatmap = sns.heatmap(df_ratio, cmap="YlGnBu", annot=True, linewidths=.5, 
                    annot_kws={"size": font_size}, fmt= ".2%", cbar=False)
    
    heatmap.set_xlabel('')
    heatmap.set_ylabel('')
    heatmap.tick_params(axis='x', labelsize=font_size)
    heatmap.tick_params(axis='y', labelsize=font_size)
    heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=font_size, rotation=0)

plt.tight_layout()
plt.show()

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

df = spark.sql("""
               SELECT  
                A.Te_periodo_ref
                , A.Tc_nuevo_segmento
                , COUNT(*)  as N_eventos
              FROM (
                  SELECT 
                        po.Te_periodo_ref
                        , po.Te_rut
                        , COALESCE(seg.Tc_nuevo_segmento, "Sin Segmento") AS Tc_nuevo_segmento
                        , COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0)      AS Te_monto_log 
                        ,
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e6  THEN 6 ELSE
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 20e6   THEN 5 ELSE 
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 5e6    THEN 4 ELSE
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 1e6    THEN 3 ELSE
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 100e3  THEN 2 ELSE
                          CASE WHEN COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0) > 10e3   THEN 1 ELSE 0 END
                          END END END END END                  
                        AS Te_tramo
                    FROM 
                      dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
                    LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO disp
                      ON po.Te_rut = disp.Te_rut
                      AND po.Te_periodo_ref_next = disp.Te_periodo_ref
                    LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
                      ON po.Te_rut = maestro.Te_rut
                      AND po.Te_periodo_ref_next = maestro.Te_periodo
                    LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
                        ON po.Te_rut = seg.Td_rut
                    WHERE
                      seg.Tc_nuevo_segmento NOT IN ('PYME', 'EMPRESA')
                    )A
              GROUP BY 1,2
               """).toPandas()

df['Te_periodo_ref'] = pd.to_datetime(df['Te_periodo_ref'], format='%Y%m')
periodo_totals = df.groupby('Te_periodo_ref')['N_eventos'].sum()
df['total'] = df['Te_periodo_ref'].map(periodo_totals)
df['porcentaje'] = (df['N_eventos'] / df['total']) * 100

# Creando el gráfico de líneas
plt.figure(figsize=(12,10))
font_size = 14
plot = sns.lineplot(data=df, x='Te_periodo_ref', y='porcentaje', hue='Tc_nuevo_segmento')
plot.set_ylabel("", fontsize = font_size)
plot.set_xlabel('Periodo', fontsize = font_size)  
plot.set_title('Porcentaje de eventos por Tramo', fontsize=font_size) 
plt.show()


# COMMAND ----------

df_kdeplot = spark.sql("""SELECT 
                                po.Te_periodo_ref
                                , po.Te_rut
                                , seg.Tc_nuevo_segmento                           AS Tc_nuevo_segmento
                                , COALESCE(maestro.Te_monto, 0)                   AS Te_monto_inv
                                , -1*COALESCE(disp.Te_monto, 0)                                   AS Te_monto_disp 
                                , log10(COALESCE(maestro.Te_monto, 0) - COALESCE(disp.Te_monto, 0))      AS Te_monto_total
                            FROM 
                                dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PROFUNDIZAR_PO po
                            LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_DISPAROS_COMP_NETO disp
                                ON po.Te_rut = disp.Te_rut
                                AND po.Te_periodo_ref_next = disp.Te_periodo_ref
                            LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_MAESTRO_EVENTOS_NETO maestro
                                ON po.Te_rut = maestro.Te_rut
                                AND po.Te_periodo_ref_next = maestro.Te_periodo
                            LEFT JOIN dsr_brz_da_analytics_inversiones.T_AI_PDLBO_MOD_INV_PO_SEGMENTOS seg
                                ON po.Te_rut = seg.Td_rut
                            WHERE
                                seg.Tc_nuevo_segmento NOT IN ('PYME', 'EMPRESA', 'Sin Segmento')
                                AND po.Te_rut < 50e6
                                AND seg.Tc_nuevo_segmento IS NOT NULL
                                AND po.Te_periodo_ref BETWEEN 202101 AND 202312
                       """).toPandas()

createHistplotbyVar(df_kdeplot, "Te_monto_total", "Tc_nuevo_segmento")

# COMMAND ----------

# MAGIC %md
# MAGIC ###5. Features
# MAGIC [Features](https://docs.google.com/spreadsheets/d/1rVdKBnl9GQJ6aG5oEe0M6KnR5gpZyjudJsWmcfU0AqY/edit?gid=0#gid=0)

# COMMAND ----------

df = spark.sql("""
                SELECT
                    mp.Columna                            as Tc_variable
                    , "Nulos"                             as Tc_nombre  
                    , mp.nulls / (mp.nulls + mp.count)    as Td_porc
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED mp
                ORDER BY  Td_porc DESC
                LIMIT 20
               """).toPandas()

palette = {"Nulos": "#c9101c", "Zeros": "#0360a0", "Negativos": "#009539"}

font_size = 35
plt.figure(figsize=(20,25))
barplot = sns.barplot(data=df, x='Td_porc', y='Tc_variable', hue='Tc_nombre', palette=palette)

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

df = spark.sql("""
                SELECT
                    mp.Columna                            as Tc_variable
                    , "Zeros"                             as Tc_nombre  
                    , mp.zeros / (mp.nulls + mp.count)    as Td_porc
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED mp
                ORDER BY  Td_porc DESC
                LIMIT 20
               """).toPandas()

font_size = 35
plt.figure(figsize=(20,25))
barplot = sns.barplot(data=df, x='Td_porc', y='Tc_variable', hue='Tc_nombre', palette=palette)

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
               SELECT 
                    *
                FROM (

                SELECT 
                    mp.Columna                            as Tc_variable
                    , "Nulos"                             as Tc_nombre  
                    , mp.nulls / (mp.nulls + mp.count)    as Td_porc
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_409 mp
                UNION ALL
                SELECT 
                    mp.Columna                            as Tc_variable
                    , "Zeros"                             as Tc_nombre  
                    , mp.zeros / (mp.nulls + mp.count)    as Td_porc
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_409 mp
                UNION ALL
                SELECT 
                    mp.Columna                            as Tc_variable
                    , "Negativos"                         as Tc_nombre  
                    , mp.negatives / (mp.nulls + mp.count)    as Td_porc
                FROM 
                    dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED_409 mp)
                order by tc_variable
               """).toPandas()

palette = {"Nulos": "#c9101c", "Zeros": "#0360a0", "Negativos": "#009539"}

font_size = 35
plt.figure(figsize=(20,25))
barplot = sns.barplot(data=df, x='Td_porc', y='Tc_variable', hue='Tc_nombre', palette=palette)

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
# MAGIC  *
# MAGIC  FROM 
# MAGIC   dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED mp
# MAGIC WHERE 
# MAGIC   mp.stddev / (mp.nulls + mp.count) <> 0
# MAGIC   AND mp.nulls / (mp.nulls + mp.count) < 0.75
# MAGIC   AND mp.zeros / (mp.nulls + mp.count) < 0.95
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC Columna
# MAGIC , count
# MAGIC , Q1
# MAGIC ,	Q3
# MAGIC ,	kurtosis
# MAGIC ,	max
# MAGIC ,	mean
# MAGIC ,	median
# MAGIC ,	min
# MAGIC ,	negatives
# MAGIC ,	nulls
# MAGIC ,	nunique
# MAGIC ,	skewness
# MAGIC ,	stddev
# MAGIC ,	zeros 
# MAGIC FROM dsr_brz_da_analytics_inversiones.T_AI_MOD_INV_PROF_TABLON_PROFILED
# MAGIC