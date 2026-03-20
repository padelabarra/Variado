# Databricks notebook source
# MAGIC %md
# MAGIC #Grafico: 80/20 BPR
# MAGIC Grafico del 80/20 de los ejecutivos tanto en AUM como en Ingresos

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Lectura

# COMMAND ----------

from matplotlib import font_manager as fm
import seaborn as sns

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

# COMMAND ----------

plot = """
SELECT
	wcbt.banquero,
	wcbt.gerente,
	wcbt.segmento,
	wcbt.rut_cabecera,
	COALESCE(SUM(COALESCE(iabia.id_inr_12m, 0)),0)	as INR_12m,
	COALESCE(SUM(COALESCE(paac.Ie_AUM, 0)), 0)		as AUM
FROM WM_CABECERAS_BPR_TEST wcbt 
LEFT JOIN DL_BP_BPriv.I_AI_BP_INR_ANUALIZADO iabia 
	on iabia.Id_rut = wcbt.rut
	and iabia.ie_periodo_ref = 202312
  and iabia.Ie_is_rutero_wm  = 1
LEFT JOIN DL_BP_BPriv.I_AI_AUM_CLIENTE paac 
	on paac.Ie_rut =  wcbt.rut
	and paac.If_fecha = cast('2023-12-31' as date)
GROUP BY 1,2,3,4
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", plot) \
    .option("user", 'pdelabo') \
    .option("password", 'Bci2024.') \
    .option("numPartitions", 8) \
    .load()

df.createOrReplaceTempView("t_pdlb_plot_8020")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_plot_8020 as (select * from t_pdlb_plot_8020);

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from t_pdlb_plot_8020

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Banquero

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.window import Window
from pyspark.sql.functions import sum as _sum
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pyspark.sql.functions import lag

rcParams['axes.labelsize'] = 20    # Tamaño de letra de los nombres de los ejes x e y.
rcParams['xtick.labelsize'] = 18  # Tamaño de letra de los valores del eje x.
rcParams['ytick.labelsize'] = 18  # Tamaño de letra de los valores del eje y.
rcParams['legend.fontsize'] = 16  # Tamaño de letra de la leyenda.

df = spark.sql("""SELECT * FROM analytics_inversiones.t_pdlb_plot_8020""")

# Sumar AUM e INR_12m a nivel de banquero.
windowSpec = Window.partitionBy('banquero')
df = df.withColumn('Total_AUM', F.sum('AUM').over(windowSpec))
df = df.withColumn('Total_INR', F.sum('INR_12m').over(windowSpec))

# Ordenar los datos de mayor a menor por 'AUM' y 'INR_12m' para cada 'banquero'.
windowSpec_AUM = Window.partitionBy('banquero').orderBy(F.desc('AUM'))
windowSpec_INR = Window.partitionBy('banquero').orderBy(F.desc('INR_12m'))

# Calcular el AUM e INR_12m acumulativo para cada banquero.
df = df.withColumn('Cumulative_AUM', F.sum('AUM').over(windowSpec_AUM))
df = df.withColumn('Cumulative_INR', F.sum('INR_12m').over(windowSpec_INR))

# Identificar los clientes que conforman el 80% de los ingresos de cada 'banquero'
df_AUM_80 = df.withColumn('Is_80_AUM', F.when(df.AUM >= df.Total_AUM*0.8, 1).otherwise(F.when(df.Cumulative_AUM <= df.Total_AUM*0.8, 1).otherwise(0)))
df_INR_80 = df.withColumn('Is_80_INR', F.when(df.Total_INR < 0, 0).otherwise(F.when(df.INR_12m >= df.Total_INR*0.8, 1).otherwise(F.when(df.Cumulative_INR <= df.Total_INR*0.8, 1).otherwise(0))))

# Calcular el porcentaje de estos clientes
df_AUM_80 = df_AUM_80.groupBy("banquero").agg((F.sum('Is_80_AUM') / F.countDistinct('rut_cabecera')).alias('Pct_Clients_AUM_80'))
df_INR_80 = df_INR_80.groupBy("banquero").agg((F.sum('Is_80_INR') / F.countDistinct('rut_cabecera')).alias('Pct_Clients_INR_80'))


# Unimos los dos dataframes
df_joined = df_AUM_80.join(df_INR_80, 'banquero')
df_joined = df_joined.join(df.groupBy("banquero").agg(F.sum('AUM').alias('Total_AUM')), 'banquero')
df_pandas = df_joined.orderBy(F.desc('Total_AUM')).toPandas()
df_pandas.display()
df.display()

# COMMAND ----------

import numpy as np
import matplotlib as plt
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import statsmodels.api as sm
import xgboost as xgb
import seaborn as sns
from matplotlib import font_manager as fm
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR
path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

# COMMAND ----------



# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.window import Window
from pyspark.sql.functions import sum as _sum
from pyspark.sql import functions as F

df = spark.sql("""SELECT * FROM analytics_inversiones.t_pdlb_plot_8020""")

# Sumar AUM e INR_12m a nivel total.
df = df.withColumn('Total_AUM', F.sum('AUM').over(Window.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)))
df = df.withColumn('Total_INR', F.sum('INR_12m').over(Window.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)))

# Ordenar los datos de mayor a menor por 'AUM' y 'INR_12m'.
windowSpec_AUM = Window.orderBy(F.desc('AUM'))
windowSpec_INR = Window.orderBy(F.desc('INR_12m'))

# Calcular el AUM e INR_12m acumulativo.
df = df.withColumn('Cumulative_AUM', F.sum('AUM').over(windowSpec_AUM))
df = df.withColumn('Cumulative_INR', F.sum('INR_12m').over(windowSpec_INR))

# Identificar los clientes que conforman el 80% del total
df = df.withColumn('Is_80_AUM', F.when(df.Cumulative_AUM <= df.Total_AUM*0.8, 1).otherwise(0))
df = df.withColumn('Is_80_INR', F.when(df.Cumulative_INR <= df.Total_INR*0.8, 1).otherwise(0))

# Mostrar el DataFrame con datos detallados
df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ##c. Agrupado

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.window import Window
from pyspark.sql.functions import sum as _sum
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['axes.labelsize'] = 20    # Tamaño de letra de los nombres de los ejes x e y.
rcParams['xtick.labelsize'] = 18  # Tamaño de letra de los valores del eje x.
rcParams['ytick.labelsize'] = 18  # Tamaño de letra de los valores del eje y.
rcParams['legend.fontsize'] = 16  # Tamaño de letra de la leyenda.

df = spark.sql("""SELECT * FROM analytics_inversiones.t_pdlb_plot_8020""")

# Calcular el AUM e INR_12m acumulativo global.
df = df.withColumn('Cumulative_AUM', F.sum('AUM').over(Window.orderBy(F.desc('AUM'))))
df = df.withColumn('Cumulative_INR', F.sum('INR_12m').over(Window.orderBy(F.desc('INR_12m'))))

# Total AUM e INR.
total_AUM = float(df.agg(F.sum('AUM')).first()[0])
total_INR = float(df.agg(F.sum('INR_12m')).first()[0])

# Identificar los clientes que conforman el 80% de los ingresos.
df = df.withColumn('Is_80_AUM', F.when(df.Cumulative_AUM <= total_AUM*0.8, 1).otherwise(0))
df = df.withColumn('Is_80_INR', F.when(df.Cumulative_INR <= total_INR*0.8, 1).otherwise(0))

# Calcular el porcentaje de estos clientes
pct_clients_AUM_80 = df.agg((F.sum('Is_80_AUM') / F.countDistinct('rut_cabecera'))).first()[0]
pct_clients_INR_80 = df.agg((F.sum('Is_80_INR') / F.countDistinct('rut_cabecera'))).first()[0]

# Mostrar resultados
print('Total AUM:', total_AUM/1000000)
print('Total INR:', total_INR/1000000)
print('Percent of Clients in AUM 80%:', pct_clients_AUM_80)
print('Percent of Clients in INR 80%:', pct_clients_INR_80)