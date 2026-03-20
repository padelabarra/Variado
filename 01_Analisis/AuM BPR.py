# Databricks notebook source
!pip install pyxlsb

# COMMAND ----------

# MAGIC %md
# MAGIC ##1. Leer Tipo de Cambio

# COMMAND ----------

query = """
SELECT 	
		Currency_Trans_Start_Dt       	 				AS Tf_fecha
		, CASE 
			WHEN Tc_codigo_moneda='103601' THEN 'AUD'
			WHEN Tc_codigo_moneda='100601' THEN 'CAD' 
			WHEN Tc_codigo_moneda='108201' THEN 'CHF' 
			WHEN Tc_codigo_moneda='105101' THEN 'DKK' 
			WHEN Tc_codigo_moneda='114201' THEN 'EURO' 
			WHEN Tc_codigo_moneda='110201' THEN 'GBP' 
			WHEN Tc_codigo_moneda='107201' THEN 'JPY' 
			WHEN Tc_codigo_moneda='104801' THEN 'CNY' 
			WHEN Tc_codigo_moneda='113201' THEN 'MXN' 
			WHEN Tc_codigo_moneda='109601' THEN 'NOK' 
			WHEN Tc_codigo_moneda='109701' THEN 'NZD' 
			WHEN Tc_codigo_moneda='111301' THEN 'SEK' 
			WHEN Tc_codigo_moneda='101301' THEN 'USD' 
			WHEN Tc_codigo_moneda='0998  ' THEN 'UF' 
			WHEN Tc_codigo_moneda='102401' THEN 'SOL PERUANO' 
		END 											AS Tc_moneda
		,Global_Currency_Cd             				AS Tc_codigo_moneda
		,Global_to_Source_Currency_Rate 				AS Td_tipo_cambio
		, TMON.BCI_Host_Cd								AS Tc_moneda_full
FROM 	EDW_VW.Currency_Translation_Rate_Hist trat
LEFT JOIN EDW_VW.BCI_TIPO_MONEDA_TRANSACCION tmon
	ON Tc_moneda = TMON.Moneda_Transaccion_cod
WHERE  Currency_Trans_Start_Dt = CURRENT_DATE()
	AND (SUBSTR(Global_Currency_Cd,1,3) = '099' OR (SUBSTR(Global_Currency_Cd,1,1) = '1' 
	AND SUBSTR(Global_Currency_Cd,2,1) BETWEEN '0' AND '9'))
	AND Tc_moneda IS NOT NULL
"""

tipo_cambio = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", query) \
    .option("user", 'pdelabo') \
    .option("password", 'Bci2024.') \
    .option("numPartitions", 8) \
    .load()

tipo_cambio.createOrReplaceTempView("t_aum_bpr_tc")

# COMMAND ----------

aum = """
SELECT 
	BANQUERO,
	iaac.Ic_origen,
  iaac.Ie_rut,
	iaac.Ie_AUM as AUM
FROM DL_BP_Bpriv.I_AI_AUM_CLIENTE iaac 
INNER JOIN DL_BP_Bpriv.WM_CABECERAS_BPR_TEST wcbt 
	on wcbt.RUT = iaac.Ie_rut
WHERE 
  iaac.If_fecha = cast('2024-04-30' as date)
"""

def readDataFromTeradata(query, table, user, password):
  """
  Leer datos desde teradata a Databricks para su uso
  """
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

readDataFromTeradata(aum, "analytics_inversiones.T_AI_PDLB_AUM_BPR", "pdelabo", "teradata")

# COMMAND ----------

# MAGIC %md
# MAGIC ##2. Leer archivo de BPR

# COMMAND ----------

import pandas as pd
from pyxlsb import open_workbook as open_xlsb

df_original = []
with open_xlsb('/Workspace/Users/pdelabo@bci.cl/Apuntes/Cartera Repositorio 20240430.xlsb') as wb:
    with wb.get_sheet(1) as sheet:   # 1 is the index of the sheet
        for row in sheet.rows():
            df_original.append([item.v for item in row])  # v is the value of a cell

# COMMAND ----------

df = pd.DataFrame(df_original[1:], columns=df_original[0])
df['Fecha Vencimiento/Fecha Expiracion Credito'] = pd.to_datetime(df['Fecha Vencimiento/Fecha Expiracion Credito'], errors='coerce')
df['Fecha Operacion'] = pd.to_datetime(df['Fecha Operacion'], errors='coerce')
df['Nemotecnico/Cta Cte/Codigo Credito'] = df['Nemotecnico/Cta Cte/Codigo Credito'].astype(str)
df['PPC'] = pd.to_numeric(df['PPC'], errors='coerce')
df['RUT'] = df['RUT'].str.split('-').str[0].astype(int)

# Buscamos y convertimos las columnas que contienen 'Monto' o 'Precio' en sus nombres
for col in df.columns:
    if 'Monto' in col or 'Precio' in col or 'Cantidad' in col or 'Tasa' in col:
        df[col] = pd.to_numeric(df[col], errors='coerce')

mapping_dict = {'UF':'UF', 'PESOS':'PESO', 'EURO':'EURO', 'USD':'USD', 'DOLAR':'USD', 'SOL PERUANO':'SOL PERUANO'}  
df["Moneda Instrumento"] = df["Moneda Instrumento"].fillna("PESO") # en caso que no venga la moneda es CLP
df['Moneda Instrumento'] = df['Moneda Instrumento'].replace(mapping_dict)

df = df.drop_duplicates()
print(df.dtypes)
print(df.shape)
print(df.isna().sum())

# COMMAND ----------

sdf = spark.createDataFrame(df)
sdf.createOrReplaceTempView("T_AI_PDLB_AUM_BPR_OPE")
sdf.display()

# COMMAND ----------

# MAGIC %md
# MAGIC Conclusiones
# MAGIC 1. Saldos vienen en la moneda del instrumento
# MAGIC 2. RV viene en CLP
# MAGIC 3. FFMM viene en CLP
# MAGIC 4. Colocaciones en moneda del credito
# MAGIC 5. Renta fija en CLP
# MAGIC 6. Activos en CLP
# MAGIC 7. Pasivos en CLP, y solo simultanea de financiamiento
# MAGIC 8. Swaps vienen en CLP
# MAGIC 9. Derivados?

# COMMAND ----------

# MAGIC %md
# MAGIC #3. Analisis

# COMMAND ----------

# MAGIC %md
# MAGIC ###a. Diferencia en Banquero

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   padre,
# MAGIC   banquero,
# MAGIC   arbol,
# MAGIC   SUM(aum_bpr.`Monto Mercado Moneda Cta./Capital Insoluto`) / 1000000 as AuM
# MAGIC FROM t_aum_ope_bpr aum_bpr
# MAGIC where banquero = 'Lorena Klocker'
# MAGIC GROUP BY 1,2,3

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   banquero,
# MAGIC   Ic_origen,
# MAGIC   SUM(AUM) / 1000000 as AUM
# MAGIC FROM t_aum_teradata aum_bpr
# MAGIC where banquero = 'lklocke'
# MAGIC group by 1,2 

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   padre,
# MAGIC   banquero,
# MAGIC   arbol,
# MAGIC   SUM(CASE WHEN padre in ('Saldos Vista', 'Colocaciones') THEN tc.Td_tipo_cambio ELSE 1 END * aum_bpr.`Monto Mercado Moneda Cta./Capital Insoluto`) / 1000000 as AuM
# MAGIC FROM t_aum_ope_bpr aum_bpr
# MAGIC LEFT JOIN t_aum_bpr_tc tc
# MAGIC   ON aum_bpr.`Moneda Instrumento` = tc.Tc_moneda
# MAGIC where banquero = 'Lorena Klocker'
# MAGIC GROUP BY 1,2,3

# COMMAND ----------

# MAGIC %md
# MAGIC ###b. Diferencia en Cliente

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   *
# MAGIC FROM t_aum_ope_bpr aum_bpr
# MAGIC WHERE arbol = 'FIP Inmobiliarios'
# MAGIC ORDER BY aum_bpr.`Monto Mercado Moneda Cta./Capital Insoluto` desc

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM t_aum_ope_bpr where rut in (79934710, 77340090, 76052365)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM t_aum_teradata where ie_rut in (79934710, 77340090, 76052365)

# COMMAND ----------

# MAGIC %md
# MAGIC ###c. Diferencia Agregada

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   padre,
# MAGIC   arbol,
# MAGIC   SUM(CASE WHEN padre in ('Saldos Vista', 'Colocaciones') THEN tc.Td_tipo_cambio ELSE 1 END * aum_bpr.`Monto Mercado Moneda Cta./Capital Insoluto`) / 1000000 as AuM
# MAGIC FROM t_aum_ope_bpr aum_bpr
# MAGIC LEFT JOIN t_aum_bpr_tc tc
# MAGIC   ON aum_bpr.`Moneda Instrumento` = tc.Tc_moneda
# MAGIC GROUP BY 1,2

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct 
# MAGIC   Padre,
# MAGIC   Arbol
# MAGIC from t_aum_ope_bpr 
# MAGIC where padre = 'DERIVADOS'

# COMMAND ----------

# MAGIC %md
# MAGIC ###d. Ejemplo cliente tipo

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   Rut, 
# MAGIC   Nombre,
# MAGIC   Padre,
# MAGIC   Arbol,
# MAGIC   `Nemotecnico/Cta Cte/Codigo Credito`,
# MAGIC   `Monto Mercado Moneda Cta./Capital Insoluto`,
# MAGIC   `Cantidad/Capital Inicial`
# MAGIC from t_aum_ope_bpr where rut = 96880200

# COMMAND ----------

# MAGIC %md
# MAGIC ####e. Administracion de Cartera

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   Rut, 
# MAGIC   Nombre,
# MAGIC   Padre,
# MAGIC   Arbol,
# MAGIC   `Nemotecnico/Cta Cte/Codigo Credito`,
# MAGIC   `Monto Mercado Moneda Cta./Capital Insoluto`,
# MAGIC   `Cantidad/Capital Inicial`
# MAGIC from t_aum_ope_bpr 
# MAGIC where arbol = 'Administración de Cartera'
# MAGIC       --and rut = 4131981

# COMMAND ----------

# MAGIC %md
# MAGIC ####f. APV

# COMMAND ----------

# MAGIC %sql
# MAGIC select
# MAGIC   Rut, 
# MAGIC   Nombre,
# MAGIC   Padre,
# MAGIC   Arbol,
# MAGIC   `Nemotecnico/Cta Cte/Codigo Credito`,
# MAGIC   `Monto Mercado Moneda Cta./Capital Insoluto`,
# MAGIC   `Cantidad/Capital Inicial`
# MAGIC from t_aum_ope_bpr 
# MAGIC where arbol = 'APV'
# MAGIC --      and rut = 10361393

# COMMAND ----------

# MAGIC %md
# MAGIC ####c. FIP

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct 
# MAGIC   Rut, 
# MAGIC   Nombre,
# MAGIC   Padre,
# MAGIC   Arbol,
# MAGIC   `Nemotecnico/Cta Cte/Codigo Credito`,
# MAGIC   `Monto Mercado Moneda Cta./Capital Insoluto`,
# MAGIC   `Cantidad/Capital Inicial`
# MAGIC from t_aum_ope_bpr 
# MAGIC where padre = 'Fondos de Inversión'
# MAGIC --      and rut = 10361393

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from t_aum_ope_bpr where rut = 79934710 and arbol <> 'Créditos Comerciales'

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct 
# MAGIC   Rut, 
# MAGIC   Nombre,
# MAGIC   Padre,
# MAGIC   Arbol,
# MAGIC   `Nemotecnico/Cta Cte/Codigo Credito`,
# MAGIC   `Monto Mercado Moneda Cta./Capital Insoluto`,
# MAGIC   `Cantidad/Capital Inicial`
# MAGIC from t_aum_ope_bpr 
# MAGIC where rut = 10361393

# COMMAND ----------

# MAGIC %md
# MAGIC #4. Crear tabla de Clientes CFI / FIP / AC

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_clientes_cfi_y_ac as (
# MAGIC select 
# MAGIC   Rut, 
# MAGIC   Nombre,
# MAGIC   Padre,
# MAGIC   Arbol,
# MAGIC   `Nemotecnico/Cta Cte/Codigo Credito`          as Nemotecnico,
# MAGIC   `Monto Mercado Moneda Cta./Capital Insoluto`  as Monto,
# MAGIC   `Cantidad/Capital Inicial`                    as Cantidad
# MAGIC from t_aum_ope_bpr 
# MAGIC where 1=1
# MAGIC       and padre = 'Fondos de Inversión'
# MAGIC       or arbol = 'Administración de Cartera'
# MAGIC );
# MAGIC
# MAGIC select * from analytics_inversiones.t_pdlb_clientes_cfi_y_ac limit 10;

# COMMAND ----------

# MAGIC %md
# MAGIC Clientes solo con CFI o AC

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH clientes_ffmm AS (
# MAGIC     SELECT Rut 
# MAGIC     FROM t_aum_ope_bpr 
# MAGIC     WHERE padre = 'Fondos Mutuos'
# MAGIC ),
# MAGIC clientes_cfi_ac AS (
# MAGIC     SELECT Rut 
# MAGIC     FROM t_aum_ope_bpr 
# MAGIC     WHERE padre = 'Fondos de Inversión' AND `Monto Mercado Moneda Cta./Capital Insoluto` > 0
# MAGIC )
# MAGIC
# MAGIC -- Solo con CFI que partidas de INR tienen?
# MAGIC SELECT DISTINCT
# MAGIC   cfi.*,
# MAGIC   inr.*
# MAGIC FROM clientes_cfi_ac cfi
# MAGIC LEFT JOIN clientes_ffmm ffmm
# MAGIC   ON cfi.rut = ffmm.rut
# MAGIC LEFT JOIN analytics_inversiones.t_pdlb_inr inr
# MAGIC   ON cfi.rut = inr.Te_rut
# MAGIC   and inr.Te_periodo_ref between 202211 and 202310
# MAGIC   and trim(inr.Tc_codigo) = '20_FIL'
# MAGIC WHERE ffmm.rut IS NULL and cfi.Rut = 79934710

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH clientes_ffmm AS (
# MAGIC     SELECT Rut 
# MAGIC     FROM t_aum_ope_bpr 
# MAGIC     WHERE padre = 'Fondos Mutuos'
# MAGIC ),
# MAGIC clientes_cfi_ac AS (
# MAGIC     SELECT Rut 
# MAGIC     FROM t_aum_ope_bpr 
# MAGIC     WHERE padre = 'Fondos de Inversión' AND `Monto Mercado Moneda Cta./Capital Insoluto` > 0
# MAGIC )
# MAGIC
# MAGIC -- Solo con FFMM que partidas de INR tienen?
# MAGIC SELECT DISTINCT
# MAGIC   ffmm.*,
# MAGIC   inr.*
# MAGIC FROM clientes_ffmm ffmm
# MAGIC LEFT JOIN clientes_cfi_ac cfi
# MAGIC   ON ffmm.rut = cfi.rut
# MAGIC LEFT JOIN analytics_inversiones.t_pdlb_inr inr
# MAGIC   ON ffmm.rut = inr.Te_rut
# MAGIC   and inr.Te_periodo_ref  202310
# MAGIC   and trim(inr.Tc_codigo) = '20_FIL' -- 20_fil es cfi?
# MAGIC --  and trim(inr.Tc_tipo) = 'FONDOS MUTUOS' -- 20_fil es cfi?
# MAGIC WHERE cfi.rut IS NULL

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT *
# MAGIC FROM t_aum_ope_bpr 
# MAGIC WHERE padre = 'Fondos de Inversión' AND `Monto Mercado Moneda Cta./Capital Insoluto` > 0

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   *,
# MAGIC   `Monto Mercado Moneda Cta./Capital Insoluto`* 1/12 * .5/100
# MAGIC FROM t_aum_ope_bpr where rut = 79934710

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_inr where Te_rut = 79934710 and Te_periodo_ref =202310;

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC #5. Analisis Wealth - Mayo

# COMMAND ----------

# MAGIC %sql
# MAGIC select distinct 
# MAGIC   TRIM(UPPER(Padre)), 
# MAGIC   UPPER(TRIM(arbol)) 
# MAGIC from T_AI_PDLB_AUM_BPR_OPE;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   UPPER(cart.Padre)                as Asset_class
# MAGIC   ,UPPER(cart.Arbol)               as Subyacente
# MAGIC   ,count(distinct cart.rut) as N_clientes
# MAGIC   ,count(distinct cart.`Nemotecnico/Cta Cte/Codigo Credito` )  as N_instrumentos
# MAGIC   ,SUM(`Monto Mercado Moneda Cta./Capital Insoluto` )/1e6          as AUM
# MAGIC   , CASE WHEN UPPER(cart.Padre) in ("Fondos de Inversión", "ACTIVOS", "PASIVOS", "DERIVADOS", "Swaps") THEN 0 ELSE 1 END as WM
# MAGIC FROM 
# MAGIC   T_AI_PDLB_AUM_BPR_OPE cart 
# MAGIC WHERE
# MAGIC   cart.Padre in ("Fondos de Inversión", "ACTIVOS", "PASIVOS", "DERIVADOS", "Swaps", "Fondos Mutuos", "Renta Variable", "Renta Fija")
# MAGIC GROUP BY 
# MAGIC   Asset_class
# MAGIC   , Subyacente
# MAGIC ORDER BY WM
# MAGIC ;

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns

df = spark.sql("""
                SELECT 
                  UPPER(cart.Padre)                as Asset_class
                  ,UPPER(cart.Arbol)               as Subyacente
                  ,count(distinct cart.rut) as N_clientes
                  ,count(distinct cart.`Nemotecnico/Cta Cte/Codigo Credito` )  as N_instrumentos
                  ,SUM(`Monto Mercado Moneda Cta./Capital Insoluto` )/1e6          as AUM
                  , CASE WHEN UPPER(cart.Padre) in ("FONDOS DE INVERSIÓN", "ACTIVOS", "PASIVOS", "DERIVADOS", "SWAPS") THEN "Sin data" ELSE "Con data" END as WM
                FROM 
                  T_AI_PDLB_AUM_BPR_OPE cart 
                WHERE
                  cart.Padre in ("Fondos de Inversión", "ACTIVOS", "PASIVOS", "DERIVADOS", "Swaps", "Fondos Mutuos", "Renta Variable", "Renta Fija")
                GROUP BY 
                  Asset_class
                  , Subyacente
                ORDER BY WM
               """).toPandas()
df_pivot = df.pivot(index='Asset_class', columns='Subyacente', values='AUM').fillna(0)
df_pivot.plot(kind='bar', stacked=True, figsize=(10,7))

# Añadimos título y etiquetas
plt.title('AUM por Asset_class y Subyacente')
plt.xlabel('Asset_class')
plt.ylabel('AUM')

# Mostramos el gráfico
plt.show()


# COMMAND ----------

from matplotlib import font_manager as fm
path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name(), style = 'white')
fm.fontManager.ttflist.append(new_font)

# COMMAND ----------

# MAGIC %sql
# MAGIC                 SELECT 
# MAGIC                   UPPER(cart.Arbol)               as Asset_class
# MAGIC                   , SUM(`Monto Mercado Moneda Cta./Capital Insoluto` )/1e9          as AUM
# MAGIC                   , count(distinct cart.rut) as N_clientes
# MAGIC                   , CASE 
# MAGIC                     WHEN TRIM(UPPER(cart.Padre)) not in ("FONDOS MUTUOS", "RENTA VARIABLE", "RENTA FIJA")
# MAGIC                       THEN "Sin data" 
# MAGIC                       ELSE "Con data" 
# MAGIC                     END as WM
# MAGIC                 FROM 
# MAGIC                   T_AI_PDLB_AUM_BPR_OPE cart 
# MAGIC                 WHERE
# MAGIC                   TRIM(UPPER(cart.Padre)) in ("FONDOS MUTUOS", "RENTA VARIABLE", "RENTA FIJA", "ACTIVOS", "PASIVOS", "FONDOS DE INVERSIÓN")
# MAGIC                   AND TRIM(UPPER(cart.Arbol)) <> "ADMINISTRACIÓN DE CARTERA"
# MAGIC                 GROUP BY 
# MAGIC                   Asset_class
# MAGIC                   , TRIM(UPPER(cart.Padre))

# COMMAND ----------

df = spark.sql("""
                SELECT 
                  UPPER(cart.Arbol)               as Asset_class
                  , SUM(`Monto Mercado Moneda Cta./Capital Insoluto` )/1e9          as AUM
                  , count(distinct cart.rut) as N_clientes
                  , CASE 
                    WHEN TRIM(UPPER(cart.Padre)) not in ("FONDOS MUTUOS")
                      THEN "Sin data" 
                      ELSE "Con data" 
                    END as WM
                FROM 
                  T_AI_PDLB_AUM_BPR_OPE cart 
                WHERE
                  TRIM(UPPER(cart.Padre)) in ("FONDOS DE INVERSIÓN", "FONDOS MUTUOS")
                  OR (UPPER(cart.Arbol) = "ADMINISTRACIÓN DE CARTERA")
                GROUP BY 
                  Asset_class
                  , TRIM(UPPER(cart.Padre))
--                  , Subyacente
                ORDER BY WM
               """).toPandas()


palette = {"Sin data":"#c9101c" , "Con data": "#0360a0"}
font_size = 35
plt.figure(figsize=(35,20))
barplot = sns.barplot(data=df, x='Asset_class', y='AUM', hue='WM', palette=palette, ci=None)
barplot.set_xticklabels(barplot.get_xticklabels(), ha="center")
barplot.set_ylim([0, 650])

for p in barplot.patches:
    if p.get_height() > 0: # Esto evita los problemas con barras sin valor
        barplot.annotate(
            format(p.get_height(), '.0f'), 
            (p.get_x() + p.get_width() / 2., p.get_height()), 
            ha = 'center', 
            va = 'center', 
            xytext = (0, 10), 
            textcoords = 'offset points', 
            fontsize = font_size
        )

for index, row in enumerate(df['N_clientes']):
    plt.annotate('{:.0f}'.format(round(row, 0)), xy=(index, 530), fontsize=font_size+5, c="black")

# Cambiamos el tamaño de la letra de los ejes
plt.xticks(fontsize=font_size, rotation=90)
plt.yticks(fontsize=font_size)
plt.xlabel("")
plt.ylabel("Miles de Millones de Pesos (MMM)", fontsize=font_size)
plt.legend(fontsize=font_size)

# Mostramos el gráfico
plt.show()

# COMMAND ----------

# MAGIC %sql
# MAGIC                 SELECT 
# MAGIC                   UPPER(cart.Padre)                as Asset_class
# MAGIC                   ,UPPER(cart.Arbol)               as Subyacente
# MAGIC                   ,count(distinct cart.rut) as N_clientes
# MAGIC                   ,count(distinct cart.`Nemotecnico/Cta Cte/Codigo Credito` )  as N_instrumentos
# MAGIC                   ,SUM(`Monto Mercado Moneda Cta./Capital Insoluto` )/1e6          as AUM
# MAGIC                   , CASE WHEN UPPER(cart.Padre) in ("FONDOS DE INVERSIÓN", "ACTIVOS", "PASIVOS", "DERIVADOS", "SWAPS") THEN "Sin data" ELSE "Con data" END as WM
# MAGIC                 FROM 
# MAGIC                   T_AI_PDLB_AUM_BPR_OPE cart 
# MAGIC                 WHERE
# MAGIC                   cart.Padre in ("Fondos de Inversión", "ACTIVOS", "PASIVOS", "DERIVADOS", "Swaps", "Fondos Mutuos", "Renta Variable", "Renta Fija")
# MAGIC                 GROUP BY 
# MAGIC                   Asset_class
# MAGIC                   , Subyacente

# COMMAND ----------

# MAGIC %md
# MAGIC ##i. Instrumentos en los ADC

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from T_AI_PDLB_AUM_BPR_OPE cart where UPPER(cart.Arbol) in ("ADMINISTRACIÓN DE CARTERA");

# COMMAND ----------

# MAGIC %md
# MAGIC ##ii. Ejemplos de solo FIP

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   cart.rut
# MAGIC   , cart.nombre
# MAGIC   , cab.NOMBRE_CABECERA
# MAGIC   , cab.SEGMENTO
# MAGIC   , cab.BANQUERO
# MAGIC   , fip.AUM_ADC / 1e6 as AUM_ADC_mmclp 
# MAGIC   , aum.AUM           as AUM_mmclp
# MAGIC FROM (
# MAGIC           SELECT DISTINCT
# MAGIC             nomb.rut
# MAGIC             , nomb.nombre
# MAGIC           FROM T_AI_PDLB_AUM_BPR_OPE nomb 
# MAGIC           ) cart
# MAGIC LEFT JOIN (
# MAGIC           SELECT
# MAGIC             rut
# MAGIC           , SUM(`Monto Mercado Moneda Cta./Capital Insoluto`) as AUM_ADC
# MAGIC           FROM T_AI_PDLB_AUM_BPR_OPE
# MAGIC           WHERE 
# MAGIC             UPPER(Arbol) in ("ADMINISTRACIÓN DE CARTERA")
# MAGIC           GROUP BY 1
# MAGIC           ) fip
# MAGIC   ON cart.rut = fip.rut
# MAGIC LEFT JOIN (
# MAGIC           SELECT
# MAGIC             rut
# MAGIC           , SUM(`Monto Mercado Moneda Cta./Capital Insoluto`) as AUM
# MAGIC           FROM T_AI_PDLB_AUM_BPR_OPE
# MAGIC           WHERE 
# MAGIC             Padre in ("Fondos de Inversión", "ACTIVOS", "DERIVADOS", "Swaps", "Fondos Mutuos", "Renta Variable", "Renta Fija")
# MAGIC           GROUP BY 1
# MAGIC           ) aum
# MAGIC   ON cart.rut = aum.rut
# MAGIC LEFT JOIN analytics_inversiones.t_pdlb_ai_cabeceras cab
# MAGIC   ON cart.rut = cab.rut
# MAGIC WHERE
# MAGIC   fip.AUM_ADC = aum.AUM
# MAGIC   ;

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from  T_AI_PDLB_AUM_BPR_OPE where rut in (76121518,
# MAGIC 76121515,
# MAGIC 76749900)

# COMMAND ----------

# MAGIC %md
# MAGIC ##iii. Ejemplo solo FIP

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC   cart.rut
# MAGIC   , cart.nombre
# MAGIC   , cab.NOMBRE_CABECERA
# MAGIC   , cab.SEGMENTO
# MAGIC   , cab.BANQUERO
# MAGIC   , fip.AUM_FIP / 1e6 as AUM_FIP_mmclp 
# MAGIC   , aum.AUM           as AUM_mmclp
# MAGIC FROM (
# MAGIC           SELECT DISTINCT
# MAGIC             nomb.rut
# MAGIC             , nomb.nombre
# MAGIC           FROM T_AI_PDLB_AUM_BPR_OPE nomb 
# MAGIC           ) cart
# MAGIC LEFT JOIN (
# MAGIC           SELECT
# MAGIC             fip.rut
# MAGIC           , SUM(fip.`Monto Mercado Moneda Cta./Capital Insoluto`) as AUM_FIP
# MAGIC           FROM T_AI_PDLB_AUM_BPR_OPE fip 
# MAGIC           WHERE 
# MAGIC             fip.Padre in ("Fondos de Inversión")
# MAGIC           GROUP BY 1
# MAGIC           ) fip
# MAGIC   ON cart.rut = fip.rut
# MAGIC LEFT JOIN (
# MAGIC           SELECT
# MAGIC             fip.rut
# MAGIC           , SUM(fip.`Monto Mercado Moneda Cta./Capital Insoluto`) as AUM
# MAGIC           FROM T_AI_PDLB_AUM_BPR_OPE fip 
# MAGIC           WHERE 
# MAGIC             fip.Padre in ("Fondos de Inversión", "ACTIVOS", "DERIVADOS", "Swaps", "Fondos Mutuos", "Renta Variable", "Renta Fija")
# MAGIC           GROUP BY 1
# MAGIC           ) aum
# MAGIC   ON cart.rut = aum.rut
# MAGIC LEFT JOIN analytics_inversiones.t_pdlb_ai_cabeceras cab
# MAGIC   ON cart.rut = cab.rut
# MAGIC WHERE
# MAGIC   fip.AUM_FIP = aum.AUM
# MAGIC   ;

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   * 
# MAGIC from T_AI_PDLB_AUM_BPR_OPE cart where UPPER(cart.Arbol) in ("ADMINISTRACIÓN DE CARTERA");