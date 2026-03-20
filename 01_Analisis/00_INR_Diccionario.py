# Databricks notebook source
# MAGIC %md
# MAGIC Notebook para insertar los datos del diccionario de rentabilidades desde Excel a Teradata, para luego hacer análisis sobre como se comportan los INR a nivel de producto para cada **HouseHold**. <br><br>
# MAGIC El marco del proyecto corresponde a la **Segmentación Estrátegica de la BPR**.
# MAGIC Este notebook hace el ETL de la tabla de productos a nivel de INR.

# COMMAND ----------

# MAGIC %md
# MAGIC ###1. Leer Datos

# COMMAND ----------

import pandas as pd

def upDataFromDatabricksv2(dataframe, table, user, password) :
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

dic_inr = pd.read_csv("/Workspace/Users/pdelabo@bci.cl/SE_BancaPrivada/00_Propuesta/Diccionario_INR.csv", delimiter = ",")
s_dic_inr = spark.createDataFrame(dic_inr)
s_dic_inr.createOrReplaceTempView("t_pdlb_dic_inr")
upDataFromDatabricksv2(s_dic_inr, 'DL_BP_BPriv.I_AI_INR_DICCIONARIO', "pdelabo", "teradata")

# COMMAND ----------

inr = """
  SELECT 
    inr.*
  FROM DL_BP_BPriv.P_AI_BP_MARGENES_INR inr
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", inr) \
    .option("user", 'pdelabo') \
    .option("password", 'Bancobci..') \
    .option("numPartitions", 4) \
    .load()

df.createOrReplaceTempView("t_pdlb_inr")

# COMMAND ----------

# MAGIC %md
# MAGIC ###2. Transformar los datos

# COMMAND ----------

sdf = spark.sql("""
                select
                  inr.Pe_periodo_ref  as Te_periodo_ref, 
                  inr.Pd_rut          as Te_rut,
                  inr.pc_cod_producto as Tc_codigo,
                  UPPER(dic.lin_ges_des)     as Tc_desc_partida,
                  TRIM(UPPER(dic.tipo))            as Tc_tipo,
                  SUM(inr.Pd_margen_bruto)  as MB_CLP,
                  SUM(inr.Pd_INR)           as MM_INR
                from t_pdlb_inr inr
                left join t_pdlb_dic_inr dic 
                  on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
                group by 1,2,3,4,5
                """)

# COMMAND ----------

# MAGIC %sql
# MAGIC create or replace table analytics_inversiones.t_pdlb_inr as (
# MAGIC                   select
# MAGIC                   inr.Pe_periodo_ref  as Te_periodo_ref, 
# MAGIC                   inr.Pd_rut          as Te_rut,
# MAGIC                   TRIM(inr.pc_cod_producto) as Tc_codigo,
# MAGIC                   UPPER(dic.lin_ges_des)     as Tc_desc_partida,
# MAGIC                   COALESCE(TRIM(UPPER(dic.tipo)), 'Sin Informacion')          as Tc_tipo_grafico,                  
# MAGIC                   COALESCE(TRIM(UPPER(dic.tipo)), inr.pc_cod_producto)          as Tc_tipo,
# MAGIC                   SUM(inr.Pd_margen_bruto)  as MB_CLP,
# MAGIC                   SUM(inr.Pd_INR)           as MM_INR
# MAGIC                 from t_pdlb_inr inr
# MAGIC                 left join t_pdlb_dic_inr dic 
# MAGIC                   on trim(inr.pc_cod_producto) = trim(dic.lin_ges_cod)
# MAGIC                 group by 1,2,3,4,5,6
# MAGIC )

# COMMAND ----------

def upDataFromDatabricksv2(dataframe, table, user, password) :
    try :
        dataframe.write.format("jdbc")\
        .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,COLUMN_NAME=ON, LOGMECH=LDAP")\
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

# COMMAND ----------

sdf = spark.sql("""SELECT * FROM analytics_inversiones.t_pdlb_inr""")
upDataFromDatabricksv2(sdf, 'DL_BP_BPriv.T_AI_INR_DB', 'pdelabo', 'Bancobci..')

# COMMAND ----------

# MAGIC %md
# MAGIC ###3. Insertar a teradata

# COMMAND ----------

# MAGIC %md
# MAGIC ##4. Drivers INR

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   Tc_tipo,
# MAGIC   Tc_desc_partida,
# MAGIC   Tc_codigo,
# MAGIC   COUNT(DISTINCT Te_rut) as N_clientes,
# MAGIC   COUNT(DISTINCT cab.rut_cabecera) as N_HH,
# MAGIC   SUM(MM_INR)            as MM_INR 
# MAGIC from analytics_inversiones.t_pdlb_inr inr
# MAGIC left join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC   on cab.RUT = inr.Te_rut
# MAGIC where Te_periodo_ref between 202301 and 202312
# MAGIC group by 1,2,3

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC *
# MAGIC from analytics_inversiones.t_pdlb_inr inr
# MAGIC left join analytics_inversiones.t_pdlb_cabeceras cab
# MAGIC   on cab.RUT = inr.Te_rut
# MAGIC where Te_periodo_ref between 202201 and 202312
# MAGIC       and inr.Tc_tipo = 'SALDOS VISTA'

# COMMAND ----------

!pip install squarify

# COMMAND ----------

from matplotlib import font_manager as fm
import seaborn as sns

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

# COMMAND ----------

import pandas as pd
import matplotlib.pyplot as plt
import squarify

# Asumiendo que 'df' es tu DataFrame, y 'MM_INR' y 'Tc_tipo' son columnas en 'df'
plt.figure(figsize=(20,10))
df = spark.sql("""
                select 
                CASE WHEN Tc_tipo_grafico LIKE '%FIL%' THEN 'FILIAL' ELSE Tc_tipo_grafico END as Tc_tipo,
                SUM(MM_INR)            as MM_INR 
                from analytics_inversiones.t_pdlb_inr inr
                where Te_periodo_ref between 202301 and 202312
                group by 1
               """
               ).toPandas()

df['MM_INR'] = df['MM_INR'].astype(float)
df['norm_MM_INR'] = df['MM_INR'] / df['MM_INR'].sum()

# Ajusta las etiquetas para solo mostrar aquellas donde el tamaño es lo suficientemente grande
threshold = 0.02  # puedes ajustar este valor para adecuarse a tus necesidades
labels = [label if size > threshold else '' for label, size in zip(df['Tc_tipo'], df['norm_MM_INR'])]

# Crear un mapa de árbol
color_palette = sns.cubehelix_palette(len(df['MM_INR']), start=.5, rot=-.75)
squarify.plot(sizes=df['norm_MM_INR'], label=labels, alpha=0.6, color=color_palette)

# Remover los ejes y mostrar el gráfico
plt.axis('off')
plt.show()


# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC select 
# MAGIC   CASE WHEN Tc_tipo_grafico LIKE '%FIL%' THEN 'FILIAL' ELSE Tc_tipo_grafico END as Tc_tipo,
# MAGIC   SUM(MM_INR)            as MM_INR 
# MAGIC from analytics_inversiones.t_pdlb_inr inr
# MAGIC where Te_periodo_ref between 202301 and 202312
# MAGIC group by 1