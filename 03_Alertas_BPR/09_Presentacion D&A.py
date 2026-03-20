# Databricks notebook source
# MAGIC %md
# MAGIC ##1. Edad y distribucion etaria

# COMMAND ----------

cabeceras = """
    select 
        * 
    from DL_BP_BPriv.WM_CABECERAS_BPR_TEST
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos211') \
    .option("numPartitions", 4) \
    .load()

df_1.createOrReplaceTempView("t_pdlb_cabeceras")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from t_pdlb_cabeceras

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   SUM(CASE WHEN edad <= 35 then 1 else 0 end),
# MAGIC   SUM(CASE WHEN 35<edad AND edad<= 55 then 1 else 0 end),
# MAGIC   SUM(CASE WHEN 55<edad AND edad<= 65 then 1 else 0 end),
# MAGIC   SUM(CASE WHEN 65<edad AND edad<= 75 then 1 else 0 end),
# MAGIC   SUM(CASE WHEN 75<edad then 1 else 0 end)
# MAGIC from t_pdlb_cabeceras
# MAGIC where rut = rut_cabecera

# COMMAND ----------

# MAGIC %md
# MAGIC ##2. Disparo a la competencia
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ###A. Carlos Olmedo

# COMMAND ----------

carlos_olmedo = """
SELECT 
	aum.Tf_fecha as Fecha,
	aum.Td_rut_cabecera,
	aum.Te_aum
FROM DL_BP_BPriv.T_AI_AUM_CABECERA_EJERCICIO aum
where aum.Td_rut_cabecera =  7512869
"""

df1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", carlos_olmedo) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos211') \
    .option("numPartitions", 4) \
    .load().toPandas()

# COMMAND ----------

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm
import seaborn as sns

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())

fm.fontManager.ttflist.append(new_font)
sns.set(font=prop.get_name())

df = df1.copy()
df['AuM'] = df['AuM'] / 1000000000
df = df.sort_values('Fecha', ascending=True)

# Diccionario de fechas para anotar, cambiar por tus fechas y anotaciones
anotaciones = {
    "2023-05-17": "Envío de 407MM a BTG",
    "2023-05-31": "LBTR por 2.6MMM a BTG Corredores de Bolsa",
    "2023-08-25": "Envío por 700MM",
    "2023-09-06": "LBTR por 4.7MMM a corredora de BTG",
}

# Convertir la columna de fecha a datetime si no lo es ya
df['fecha'] = pd.to_datetime(df['Fecha'])
df.set_index('fecha', inplace=True)
# Suavizando los datos con el promedio móvil 
df_suave = df.rolling(window=10).mean()

fig, ax = plt.subplots(figsize=(20, 12))
ax.plot(df_suave.index, df_suave['AuM'], 'r')

bbox_props = dict(boxstyle="round,pad=0.3", edgecolor='black', facecolor='white', linewidth=2)
pos = itertools.cycle([(-20, -30), (-20, 30)])  # esto alternará la posición de las anotaciones

for fecha, evento in anotaciones.items():
    fecha = pd.to_datetime(fecha)
    if fecha in df_suave.index:
        valor = df_suave.loc[fecha, 'AuM']
        # La posición de la anotación alternará con cada iteración
        offset = next(pos)
        ax.annotate(evento,
                    (fecha, valor),
                    textcoords="offset points", 
                    xytext=offset,
                    ha='center', 
                    arrowprops=dict(color='black', arrowstyle='->', linewidth=2), 
                    bbox=bbox_props)

ax.set_title("Evolución de AUM Household", fontsize = 25)
ax.set_xlabel("Fecha", fontsize=23)
ax.set_ylabel("AuM en millones de Pesos (MMM)", fontsize=23)
# Cambiando el tamaño de los ticks de los ejes X e Y
ax.tick_params(axis='x', labelsize=20)
ax.tick_params(axis='y', labelsize=20)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### B. Consolidado de Alertas

# COMMAND ----------

consolidado_alertas = """
SELECT 
	aum.Tf_fecha,
	aum.Td_rut_cabecera,
	aum.Te_aum,
	SUM(CASE WHEN Oportunidad = 'OP01' THEN Ie_op_alerta_clp ELSE 0 END) AS Ie_op01,
	SUM(CASE WHEN Oportunidad = 'OP02' THEN Ie_op_alerta_clp ELSE 0 END) AS Ie_op02,
	SUM(CASE WHEN Oportunidad = 'OP03' THEN Ie_op_alerta_clp ELSE 0 END) AS Ie_op03,
	SUM(CASE WHEN Oportunidad = 'OP04' THEN Ie_op_alerta_clp ELSE 0 END) AS Ie_op04,
	Ie_op01+Ie_op02+Ie_op03+Ie_op04 as Oportunidad_total
FROM DL_BP_BPriv.T_AI_AUM_CABECERA_EJERCICIO aum
LEFT JOIN DL_BP_BPriv.T_AI_ALERTAS_BP_ANALISISMULTIPLE alertas
	ON aum.Td_rut_cabecera = Ie_rut_cabecera
	AND aum.Tf_fecha = If_fecha_ref
 AND alertas.If_fecha_ref > cast('2023-01-01' as date)
WHERE Td_rut_cabecera in (15364459,7512869)	
GROUP BY 1,2,3
"""

df1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", consolidado_alertas) \
    .option("user", 'pdelabo') \
    .option("password", 'Losbarbechos211') \
    .option("numPartitions", 4) \
    .load().toPandas()

# COMMAND ----------

!pip install adjusttext

# COMMAND ----------

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm
import seaborn as sns
from adjustText import adjust_text

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())

fm.fontManager.ttflist.append(new_font)
sns.set(font=prop.get_name())

df_aux = df1.copy()
df_aux['Te_aum'] = df_aux['Te_aum'] / 1000000000
df_aux['Tf_fecha'] = pd.to_datetime(df_aux['Tf_fecha'])

# Ordenamiento requerido
df = df_aux.sort_values(["Tf_fecha", "Td_rut_cabecera"]) 
df.set_index('Tf_fecha', inplace=True)

unique_ruts = df['Td_rut_cabecera'].unique()

# Columnas a anotar y mapeo de correspondencia
columns_to_annotate = ['Ie_op01', 'Ie_op02', 'Ie_op03', 'Ie_op04']
columns_map = {
    'Ie_op01': 'Aum. Saldo', 
    'Ie_op02': 'Fuga AUM', 
    'Ie_op03': 'Disparo Comp.', 
    'Ie_op04': 'Rentabilidad'
}

bbox_props = dict(boxstyle="round,pad=0.3", edgecolor='black', facecolor='white', linewidth=2)
idx = 0
#pos = itertools.cycle([(-20, -30), (-20, 30)]) 
texts = []  # almacena las anotaciones
idx = 0

sns.set_style("white")

for rut in unique_ruts:
    fig, ax = plt.subplots(figsize=(20,12))
    df_rut = df[df['Td_rut_cabecera'] == rut]
    df_rut['AUM'] = df_rut['Te_aum'].rolling(window=10).mean()
    ax.plot(df_rut.index, df_rut['AUM'], 'r')
    
    # Anotaciones para las columnas especificadas en 'columns_to_annotate' en sus respectivas fechas

    ax.set_title(f"Evolución de AUM Household", fontsize=25)
    ax.set_ylabel("AuM en millones de Pesos (MMM)", fontsize=23)
    ax.tick_params(axis='x', labelsize=20)
    ax.tick_params(axis='y', labelsize=20)
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##3. Nuevos Banqueros y que se puede hacer

# COMMAND ----------

cabeceras = """
    SELECT
        Ie_rut_cabecera as Te_rut,
        If_fecha    as Tf_fecha,
        SUM(Ie_AUM) as Te_aum,
        cab.Nombre_cabecera as Nombre
      from DL_BP_BPriv.I_AI_AUM_CABECERA aum
      left join DL_BP_BPriv.WM_CABECERAS_BPR_TEST cab 
        on cab.rut = cab.rut_cabecera
        and cab.rut = aum.ie_rut_cabecera
--      where if_fecha > cast('2022-12-31' as date) and if_Fecha < cast('2023-12-31' as date)
      GROUP BY 1, 2,4
"""

df_1 = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", cabeceras) \
    .option("user", 'pdelabo') \
    .option("password", "Epr3a%dl") \
    .option("numPartitions", 4) \
    .load().toPandas()

# COMMAND ----------

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm
import seaborn as sns

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())

fm.fontManager.ttflist.append(new_font)
sns.set(font=prop.get_name())

df_aux = df_1.copy()
df_aux['Te_aum'] = df_aux['Te_aum'] / 1000000
df_aux['Tf_fecha'] = pd.to_datetime(df_aux['Tf_fecha'])

# Ordenamiento requerido
df = df_aux.sort_values(["Tf_fecha", "Te_rut"]) 
df.set_index('Tf_fecha', inplace=True)

for rut in [5605880, 6102230]:
    print(rut)
    fig, ax = plt.subplots(figsize=(20,12))
    df_rut = df[df['Te_rut'] == rut]
    df_rut['AUM'] = df_rut['Te_aum'].rolling(window=15).mean()
    nombre = df_rut['Nombre'].unique()
    ax.plot(df_rut.index, df_rut['AUM'], 'r')
    
    # Anotaciones para las columnas especificadas en 'columns_to_annotate' en sus respectivas fechas

    ax.set_title(f"Evolución de AUM Household {nombre[0]}", fontsize=25)
    ax.set_ylabel("AuM en millones de Pesos (MM)", fontsize=23)
    ax.tick_params(axis='x', labelsize=20)
    ax.tick_params(axis='y', labelsize=20)
    plt.show()