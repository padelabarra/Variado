# Databricks notebook source
# MAGIC %md
# MAGIC Buscamos hacer un analisis de los **componentes principales de households de la banca privada**, para ello usamos el tablón analítico correspondiente y luego hacemos un PCA. <br><br> Todo de manera de lograr un **índice de vinculación** de los clientes a nivel de Household. 
# MAGIC
# MAGIC Se toman las siguientes **fuentes de información**:
# MAGIC 1. Mallas Societarias
# MAGIC 2. Mallas familiares
# MAGIC 3. Registros de interacciones con ejecutivos en Salesforce
# MAGIC 4. Mix de productos financieros que considera
# MAGIC
# MAGIC Este notebook busca identificar potenciales direcciones con las cuales caracterizar a los HouseHolds, intentando entender las direcciones de varianza explicada dentro de las dimensiones globales. 

# COMMAND ----------

# MAGIC %md
# MAGIC **Variables**
# MAGIC #### A.Estructura Household: 
# MAGIC ¿Quién es el cabecera? ¿Quiénes son los relacionados? ¿Cómo se compone el Household? <br>
# MAGIC 1. **Clientes en HH**: PJ, PN, con Inversiones, con Dap, con CDB, con FFMM, con deuda, con Deuda Hip., con CN, con CMX, con compra de monedas, con disparos, con tarjeta BCI
# MAGIC 2. **MF Relacionados**: cuantos padres, cuantos casados
# MAGIC 3. **MF Cabecera**: Casado, N hijos, N hermanos
# MAGIC 4. **Salesforce**: mujeres, hombres, n cta corriente, n ffmmm, n credito
# MAGIC 5. **MS**: empresas relacionadas al holding, empresas relacionadas al cabecera
# MAGIC
# MAGIC #### B. Variables Inversiones: Necesidades de Capital, Control y Sofisticación Inv.  
# MAGIC
# MAGIC Frecuencia de retiros, para que se usa la liquidez, ¿cliente controlador/delegador?, ¿sofisticado? <br>
# MAGIC 1. **Número**:  DAP, CDB, FFMM, Saldo CCT, Saldo MX
# MAGIC 2. **Monto máximo 12M (LOG)**: FFMM, DAP, CDB
# MAGIC 3. **Monto promedio 12M (LOG)**: FFMM, DAP, CDB
# MAGIC 4. **Saldo CCT (LOG)**: promedio MN y MX 3m, maximo 12M, 
# MAGIC 5. **Monto Competencia (LOG)**: TEF, LBTR, ODP
# MAGIC 6. **Bienes raices (LOG)**: monto promedio 3M
# MAGIC 7. **Deuda (LOG)**: BCI 3M, SF 3M
# MAGIC 8. Recurrencia en retiros-> pendiente, definida como rescates que terminan en cuenta corriente y luego desaparecen
# MAGIC
# MAGIC #### C. Variables Comerciales: Productos financieros
# MAGIC ¿Que productos ocupa del banco? ¿Con qué frecuencia? ¿Qué le podemos ofrecer? ¿Quiénes dentro del HH los ocupan?<br><br>
# MAGIC 1. **N clientes**: Tarjeta Cred., Tarjeta Deb., LBTR, ODP, TEF, Saldos Vista, Saldos MX, Productos INV, Creditos, 
# MAGIC 2. **Monto 12M**: Tarjeta Cred., Tarjeta Deb., Creditos Consumo, Hipotecarios, Comerciales, Saldos Inversiones, 
# MAGIC 3. **N de transacciones 12M**: Tarjetas,  Creditos, LBTR, ODP, TEF, Inversiones
# MAGIC 4. **Ingresos generados por tipo de Producto**: Margen Bruto, INR por producto (proratta)
# MAGIC 5. **Clasificacion SF Cliente**: Clasificacion del cliente por producto en SF
# MAGIC
# MAGIC ####D. Variables Internacionales: Productos Offshore
# MAGIC ¿Clientes con evidencia internacional? <br> <br>
# MAGIC 1. **Número Clientes**: N clientes operacion FX, N clientes con FFMM int, N clientes con disparos a la competencia, 
# MAGIC 2. **Monto 12M en USD**: FFMM, monto comprado/vendido USD, AUM en USD promedio, Saldo promedio MX, saldo maximo MX, Monto promedio compra USD, Monto promedio vendido USD 
# MAGIC 3. **Número de Trx**: ODP_emi, ODP_rec, uso de tarjeta en USD, Compra/Venta monedas
# MAGIC 4. **Competencia**: N trx recibidas competencia, N trx enviadas, Monto recibido, Monto enviado,
# MAGIC
# MAGIC #### E. Variables Interacciones: Relacion con Banco  
# MAGIC ¿Quienes interactuan con el cliente? ¿Con que frecuencia? ¿Que canal es el preferido? ¿Existe algun posible sucesor? ¿Quién es el que ocupa más capacity asistido? <br> <br>
# MAGIC
# MAGIC 1. **Interacciones**: N de interacciones, N con consejero, N con banquero, N por relacionados, N por clientes, Motivos, Canal
# MAGIC 2. **Composicion**: PN, PJ, relacionados, Mujeres, Hombres, Edad Cabecera
# MAGIC 3. **Productos Financieros**: INR, Margen Bruto, AUM, Uso de Tarjetas

# COMMAND ----------

# MAGIC %md
# MAGIC ### 0) Leer datos

# COMMAND ----------

tablon = """
SELECT * FROM DL_BP_BPriv.T_AI_SEGMENTACION_EST_BPR
"""

df = spark.read \
    .format("jdbc") \
    .option("url", "jdbc:teradata://teraprod.bci.cl/CHARSET=UTF8,TYPE=FASTEXPORT,COLUMN_NAME=ON,LOGMECH='LDAP")\
    .option("driver", "com.teradata.jdbc.TeraDriver") \
    .option("query", tablon) \
    .option("user", 'pdelabo') \
    .option("password", 'Epr3a%dl') \
    .option("numPartitions", 8) \
    .load()

df.createOrReplaceTempView("t_pdlb_bpr_pca")

# COMMAND ----------

# MAGIC %sql
# MAGIC use analytics_inversiones;
# MAGIC create or replace table t_pdlb_pca_bpr as (select * from t_pdlb_bpr_pca);

# COMMAND ----------

# Cargando el DataFrame desde Delta Lake
df = spark.sql("""
               SELECT * 
               FROM analytics_inversiones.t_pdlb_pca_bpr
               """).toPandas()

# Calcular la suma de valores nulos en cada columna
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print(null_columns)
print(df.shape)
# Calcula las columnas con valores menores a 0
df_numeric = df.select_dtypes(include=[np.number])
negative_columns = df_numeric.columns[(df_numeric < 0).any()]
print("Columnas con valores negativos:")
print(negative_columns)

# COMMAND ----------

# MAGIC %md
# MAGIC ###I) PCA Variables simples

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""
                      SELECT
                          -- Variables Target
                          Td_cabecera                           as Target_Cabecera,
                          CASE 
                            WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                            ELSE -1 * log10(ABS(Td_INR_12m))
                          END                   as Target_INR,
                          log10(Td_aum_bci+1)                     as Target_AUM,
                          COALESCE(Tc_segmento, 'Sin Segmento') as Target_Segmento,
                          log10(Td_deuda_bci_avg3m+1)             as Target_Deuda,
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio,
                          Td_n_inter                            as Target_Interacciones,

                          -- Estructura del HH
                          (Td_n_pn + Td_n_pj) as Td_N,

                          -- Productos Financieros: Deuda
                          log10(Td_deuda_sf_avg3m+1) as Td_deuda_sf_avg3m,

                          -- Productos Financieros: Inversiones
                          log10(Td_aum_bci + 1)           as Te_aum,

                          -- Principalidad: Everyday Banking                      
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
                          log10(Td_monto_trx_tc + Td_monto_trx_td + 1)  as Te_monto_trj,
                          CASE 
                            WHEN ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1) > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                            ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                          END  as Td_saldo_vista,
                          log10(Td_volumen_mesa_12m + 1)                            as Te_vol_mesa,

                          -- Interacciones
                          Td_n_inter
                      FROM analytics_inversiones.t_pdlb_pca_bpr
                      where Tc_segmento is not null
                    """).toPandas()

##--/* ***************************************************************************
##--**            TRANSFORMAR LOS DATOS
##--******************************************************************************
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = pandas_df[target_cols]

# Retira las columnas target del PCA
pandas_df = pandas_df.drop(columns=target_cols)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ####i) Distribuciones

# COMMAND ----------

# Pairplot
sns.pairplot(pandas_df)
plt.show()

# Calcula la matriz de correlación
corr = pandas_df.corr()

# Genera el heatmap de las correlaciones
plt.figure(figsize=(15, 15))
sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ####ii) PCA

# COMMAND ----------

import matplotlib.cm as cm
from matplotlib.ticker import PercentFormatter

##--/* ***************************************************************************
##--**            PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA()
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}".format(sum(pca.explained_variance_ratio_[:3]), 
                                                                sum(pca.explained_variance_ratio_[:6])))

##--/* ***************************************************************************
##--**             GRAFICO AGRUPADO POR TODAS LAS COMPONENTES			**
##--******************************************************************************
# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(12,8))
bars = plt.bar(range(len(explained_variance)), explained_variance)

# Set labels
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada (%)')

# Añadir porcentaje encima de cada barra
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01,
             '{:.2%}'.format(yval), ha='center', va='bottom')  # redondea a 2 decimales y forma de porcentaje

# Cambiar scale de Y a porcentaje
plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
plt.xticks(np.arange(len(explained_variance)), np.arange(1, len(explained_variance)+1))
plt.show()

##--/* ***************************************************************************
##--**             GRAFICO POR COMPONENTE			**
##--******************************************************************************
# Crear un mapa de colores
colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))

# Grafica los loadings para cada componente
for i, component in enumerate(pca.components_):
    # Crear un mapa de colores
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component, color=colors[i])
    plt.xticks(np.arange(len(component)), list(pandas_df.columns[:len(component)]), rotation=90)
    plt.title(f"Componente Principal {i+1}")
    plt.show()

# COMMAND ----------

import numpy as np
import itertools

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data=principal_components[:, :2], columns=["PC1", "PC2"])
combinations = list(itertools.combinations(range(pca.n_components_), 2))

# Crear diccionarios para almacenar las diez mejores características y sus loadings para cada componente
top_features_per_component = {}

for i in range(pca.n_components_):
    # Ordenamos los loadings de cada componente en orden descendente por valor absoluto
    sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending=False)
    
    # Guardamos las diez mejores características y sus loadings
    top_features_per_component['PC'+str(i+1)] = sorted_loadings[:10]
    
for combo in combinations:
    fig, ax = plt.subplots()
    
    # Tomamos las diez mejores características para cada componente en la combinación actual
    relevant_features = top_features_per_component['PC'+str(combo[0]+1)].index.union(top_features_per_component['PC'+str(combo[1]+1)].index)
    
    # Agregamos las flechas solo para las características relevantes
    for feature in relevant_features:
        ax.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*3, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*3, color='r', alpha=0.5)
        ax.text(pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*3.15, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*3.15, feature, color='g')

    ax.set_xlabel('PC' + str(combo[0]+1))
    ax.set_ylabel('PC' + str(combo[1]+1))
    ax.set_title(f'Gráfico de Componente Principal {combo[0]+1} vs Componente Principal {combo[1]+1}')
    plt.show()

# Imprimir las listas de las diez mejores características para cada componente
for component, top_features in top_features_per_component.items():
    print("\n\n", component)
    print(top_features)

# COMMAND ----------

# MAGIC %md
# MAGIC ### II) PCA Variables simples v2
# MAGIC Segunda iteración para entender la data hacia donde varía

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""
                      SELECT
                          -- Variables Target
                          Td_cabecera                           as Target_Cabecera,
                          CASE 
                            WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                            ELSE -1 * log10(ABS(Td_INR_12m))
                          END                   as Target_INR,
                          log10(Td_aum_bci+1)                     as Target_AUM,
                          Tc_segmento                           as Target_Segmento,
                          log10(Td_deuda_bci_avg3m+1)             as Target_Deuda,
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio,
                          Td_n_inter                            as Target_Interacciones,

                          -- Estructura del HH
                          Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn,
                          --COALESCE(Td_hijos_cab + Td_familia_origen_cab + Td_familia_2do_orden_cab, 0) / CASE WHEN Td_n_pn < 1 THEN 1 ELSE Td_n_pn END AS Td_rel_fam_cabecera,
                          --COALESCE(Td_n_emp_rel_cab, 0)  / CASE WHEN Td_n_pj < 1 THEN 1 ELSE Td_n_pj END  as Td_rel_emp_cabecera,

                          -- Productos Financieros: Deuda
                          log10(Td_deuda_sf_cons_avg3m+1) as Td_deuda_sf_cons_avg3m,
                          log10(Td_deuda_sf_com_avg3m+1)  as Td_deuda_sf_com_avg3m,
                          log10(Td_deuda_sf_hip_avg3m+1)  as Td_deuda_sf_hip_avg3m,

                          -- Productos Financieros: Inversiones
                          log10(Td_inv_dap_avg12m+1) Td_inv_dap_avg12m,
                          log10(Td_inv_ffmm_avg12m+1) Td_inv_ffmm_avg12m,
                          log10(Td_inv_cdb_avg12m+1) Td_inv_cdb_avg12m,

                          -- Principalidad: Everyday Banking                      
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
                          log10(Td_monto_trx_tc + Td_monto_trx_td + 1)  as Te_monto_trj,
                          CASE 
                            WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                            ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                          END  as Td_saldo_vista,
                          log10(Td_volumen_mesa_12m + 1)                            as Te_vol_mesa,

                          -- Interacciones
                          Td_n_inter_banquero / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_banquero,
                          Td_n_inter_cabecera / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_cabecera,
                          Td_n_inter_presencial / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_pres

                          -- INR
                          /*CASE 
                            WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                            ELSE -1 * log10(ABS(Td_INR_12m))
                          END  as Td_INR_12m*/
                      FROM analytics_inversiones.t_pdlb_pca_bpr
                      where Tc_segmento is not null
                    """).toPandas()

######################## TRANSFORMAR DATOS ########################
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = pandas_df[target_cols]

# Retira las columnas target del PCA
df = pandas_df.drop(columns=target_cols)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC ####i) Distribuciones

# COMMAND ----------

# Pairplot
sns.pairplot(pandas_df)
plt.show()

# Calcula la matriz de correlación
corr = pandas_df.corr()

# Genera el heatmap de las correlaciones
plt.figure(figsize=(15, 15))
sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ####ii) PCA

# COMMAND ----------

import matplotlib.cm as cm
from matplotlib.ticker import PercentFormatter

##--/* ***************************************************************************
##--**            PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=6)
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}".format(sum(pca.explained_variance_ratio_[:3]), 
                                                                sum(pca.explained_variance_ratio_[:6])))

##--/* ***************************************************************************
##--**             GRAFICO AGRUPADO POR TODAS LAS COMPONENTES			**
##--******************************************************************************
# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(12,8))
bars = plt.bar(range(len(explained_variance)), explained_variance)

# Set labels
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada (%)')

# Añadir porcentaje encima de cada barra
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01,
             '{:.2%}'.format(yval), ha='center', va='bottom')  # redondea a 2 decimales y forma de porcentaje

# Cambiar scale de Y a porcentaje
plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
plt.xticks(np.arange(len(explained_variance)), np.arange(1, len(explained_variance)+1))
plt.show()

##--/* ***************************************************************************
##--**             GRAFICO POR COMPONENTE			**
##--******************************************************************************
# Crear un mapa de colores
colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))

# Grafica los loadings para cada componente
for i, component in enumerate(pca.components_):
    # Crear un mapa de colores
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component, color=colors[i])
    plt.xticks(np.arange(len(component)), list(df.columns[:len(component)]), rotation=90)
    plt.title(f"Componente Principal {i+1}")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### III) PCA Variables simples v3
# MAGIC Tercera iteración para entender la data hacia donde varía

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""
                      SELECT
                          -- Variables Target
                          Td_cabecera                           as Target_Cabecera,
                          CASE 
                            WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                            ELSE -1 * log10(ABS(Td_INR_12m))
                          END                   as Target_INR,
                          log10(Td_aum_bci)                     as Target_AUM,
                          Tc_segmento                           as Target_Segmento,
                          log10(Td_deuda_bci_avg3m)             as Target_Deuda,
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m)  as Target_Patrimonio,
                          Td_n_inter                            as Target_Interacciones,

                          -- Estructura del HH
                          (Td_hijos_cab + Td_familia_origen_cab + Td_familia_2do_orden_cab) / (Td_n_pn+1)  as Td_rel_fam_cabecera,
                          Td_n_emp_rel_cab  / CASE WHEN Td_n_pj < 1 THEN 1 ELSE Td_n_pj END  as Td_rel_emp_cabecera,
                          Td_n_pn / (Td_n_pn + Td_n_pj + 1) as Td_porc_pn,

                          -- Productos Financieros: Deuda
                          Td_deuda_sf_com_avg3m / (Td_deuda_sf_avg3m+1)  as Td_deuda_mix_com_avg3m,
                          Td_deuda_sf_hip_avg3m / (Td_deuda_sf_avg3m+1)  as Td_deuda_mix_hip_avg3m,
--                          Td_deuda_sf_cons_avg3m / (Td_deuda_sf_avg3m+1)  as Td_deuda_mix_cons_avg3m,

                          -- Productos Financieros: Inversiones
                          Td_inv_dap_avg12m /  CASE WHEN Td_aum_bci < 1 THEN 1 ELSE Td_aum_bci END as Td_mix_inv_dap,
                          Td_inv_ffmm_avg12m / CASE WHEN Td_aum_bci < 1 THEN 1 ELSE Td_aum_bci END as Td_mix_inv_ffmm,
                          CASE WHEN Td_n_tef_comp_12m + Td_n_lbtr_comp_12m + Td_n_odp_comp_12m > 1 THEN 1 ELSE 0 END as Te_competencia,

                          -- Principalidad: Everyday Banking Montos                      
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
                          log10(Td_monto_trx_tc + Td_monto_trx_td + 1)  as Te_monto_trj,
                          CASE 
                            WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                            ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                          END  as Td_saldo_vista,
                          log10(Td_volumen_mesa_12m + 1)                            as Te_vol_mesa,

                          -- Principalidad: Productos financieros
                          Td_num_trx_td_12m + Td_num_trx_td_12m         as Te_num_trj,
                          Td_num_tef_12m                                as Te_num_tef,

                          -- Tiene otros productos?
                          CASE WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 END  as Te_transfer,
                          CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END  Te_cheque,
                          CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       Te_lbtr,
                          CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    Te_odp,
                          CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   Te_vvta,
                          --CASE WHEN Te_inr_leas_fact > 0 THEN 1 ELSE 0 END      Te_leasing,
                          --CASE WHEN Te_inr_seguros > 0 THEN 1 ELSE 0 END        Te_seguros,

                          -- Interacciones
                          Td_n_inter_banquero / (Td_n_inter_consejero + Td_n_inter_banquero+1)   as Td_porc_inter_banquero ,
                          Td_n_inter_presencial / (Td_n_inter_consejero + Td_n_inter_banquero+1) as Td_porc_inter_presencial ,
                          Td_n_inter_cabecera / (Td_n_inter_consejero + Td_n_inter_banquero+1)   as Td_porc_inter_cabecera

                      FROM analytics_inversiones.t_pdlb_pca_bpr
                      where Tc_segmento is not null
                    """).toPandas()

######################## TRANSFORMAR DATOS ########################
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = pandas_df[target_cols]

# Retira las columnas target del PCA
df = pandas_df.drop(columns=target_cols)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC ####i) Distribuciones

# COMMAND ----------

# Pairplot
sns.pairplot(pandas_df)
plt.show()

# Calcula la matriz de correlación
corr = pandas_df.corr()

# Genera el heatmap de las correlaciones
plt.figure(figsize=(15, 15))
sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ####ii) PCA

# COMMAND ----------

import matplotlib.cm as cm
from matplotlib.ticker import PercentFormatter

##--/* ***************************************************************************
##--**            PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=6)
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}".format(sum(pca.explained_variance_ratio_[:3]), 
                                                                sum(pca.explained_variance_ratio_[:6])))

##--/* ***************************************************************************
##--**             GRAFICO AGRUPADO POR TODAS LAS COMPONENTES			**
##--******************************************************************************
# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(12,8))
bars = plt.bar(range(len(explained_variance)), explained_variance)

# Set labels
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada (%)')

# Añadir porcentaje encima de cada barra
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01,
             '{:.2%}'.format(yval), ha='center', va='bottom')  # redondea a 2 decimales y forma de porcentaje

# Cambiar scale de Y a porcentaje
plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
plt.xticks(np.arange(len(explained_variance)), np.arange(1, len(explained_variance)+1))
plt.show()

##--/* ***************************************************************************
##--**             GRAFICO POR COMPONENTE			**
##--******************************************************************************
# Crear un mapa de colores
colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))

# Grafica los loadings para cada componente
for i, component in enumerate(pca.components_):
    # Crear un mapa de colores
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component, color=colors[i])
    plt.xticks(np.arange(len(component)), list(df.columns[:len(component)]), rotation=90)
    plt.title(f"Componente Principal {i+1}")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ###IV) PCA Variables v4

# COMMAND ----------

# MAGIC %md
# MAGIC #####i) Distribucion de Variables

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""
                      SELECT
                          -- Variables Target
                          Td_cabecera                           as Target_Cabecera,
                          CASE 
                            WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                            ELSE -1 * log10(ABS(Td_INR_12m))
                          END                   as Target_INR,
                          log10(Td_aum_bci+1)                     as Target_AUM,
                          Tc_segmento                           as Target_Segmento,
                          log10(Td_deuda_bci_avg3m+1)             as Target_Deuda,
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio,
                          Td_n_inter                            as Target_Interacciones,

                          -- Estructura del HH
                          Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn,
                         -- COALESCE(Td_hijos_cab + Td_familia_origen_cab + Td_familia_2do_orden_cab, 0) / CASE WHEN Td_n_pn < 1 THEN 1 ELSE Td_n_pn END AS Td_rel_fam_cabecera,
                          --COALESCE(Td_n_emp_rel_cab, 0)  / CASE WHEN Td_n_pj < 1 THEN 1 ELSE Td_n_pj END  as Td_rel_emp_cabecera,

                          -- Productos Financieros: Deuda
                          log10(Td_deuda_sf_cons_avg3m+1) as Td_deuda_sf_cons_avg3m,
                          log10(Td_deuda_sf_com_avg3m+1)  as Td_deuda_sf_com_avg3m,
                          log10(Td_deuda_sf_hip_avg3m+1)  as Td_deuda_sf_hip_avg3m,

                          -- Productos Financieros: Inversiones
                          log10(Td_inv_dap_avg12m+1) Td_inv_dap_avg12m,
                          log10(Td_inv_ffmm_avg12m+1) Td_inv_ffmm_avg12m,
                          log10(Td_inv_cdb_avg12m+1) Td_inv_cdb_avg12m,
                          log10(Td_monto_emi_inst_fin_clp + 850*Td_monto_emi_inst_fin_odp + 1) Td_inv_comp_avg_12m,

                          -- Principalidad: Everyday Banking                      
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
                          log10(Td_monto_trx_tc + Td_monto_trx_td + 1)  as Te_monto_trj,
                          CASE 
                            WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                            ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                          END  as Td_saldo_vista,
                          log10(Td_volumen_mesa_12m + 1)                            as Te_vol_mesa,
                          
                          -- Cotidianidad bancaria
                          --Td_num_trx_td_12m + Td_num_trx_td_12m         as Te_num_trj,
                          Td_num_tef_12m                                as Te_num_tef,

                          -- Interacciones
                          Td_n_inter_banquero / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_banquero,
                          Td_n_inter_cabecera / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_cabecera,
                          Td_n_inter_presencial / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_pres,

                          -- Tiene otros productos? Complejidad
                          CASE WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 END  +
                          CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END +
                          CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
                          CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
                          CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   AS Td_n_prod_fin

                      FROM analytics_inversiones.t_pdlb_pca_bpr
                      where Tc_segmento is not null
                    """).toPandas()

######################## TRANSFORMAR DATOS ########################
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = pandas_df[target_cols]

# Retira las columnas target del PCA
df = pandas_df.drop(columns=target_cols)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC #####ii) PCA

# COMMAND ----------

import matplotlib.cm as cm
from matplotlib.ticker import PercentFormatter

##--/* ***************************************************************************
##--**            PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=6)
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}".format(sum(pca.explained_variance_ratio_[:3]), 
                                                                sum(pca.explained_variance_ratio_[:6])))

##--/* ***************************************************************************
##--**             GRAFICO AGRUPADO POR TODAS LAS COMPONENTES			**
##--******************************************************************************
# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(12,8))
bars = plt.bar(range(len(explained_variance)), explained_variance)

# Set labels
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada (%)')

# Añadir porcentaje encima de cada barra
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01,
             '{:.2%}'.format(yval), ha='center', va='bottom')  # redondea a 2 decimales y forma de porcentaje

# Cambiar scale de Y a porcentaje
plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
plt.xticks(np.arange(len(explained_variance)), np.arange(1, len(explained_variance)+1))
plt.show()

##--/* ***************************************************************************
##--**             GRAFICO POR COMPONENTE			**
##--******************************************************************************
# Crear un mapa de colores
colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))

# Grafica los loadings para cada componente
for i, component in enumerate(pca.components_):
    # Crear un mapa de colores
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component, color=colors[i])
    plt.xticks(np.arange(len(component)), list(df.columns[:len(component)]), rotation=90)
    plt.title(f"Componente Principal {i+1}")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ###V) PCA Safe-Bet

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""
                      SELECT
                          -- Variables Target
                          Td_cabecera                           as Target_Cabecera,
                          CASE 
                            WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                            ELSE -1 * log10(ABS(Td_INR_12m))
                          END                   as Target_INR,
                          log10(Td_aum_bci+1)                     as Target_AUM,
                          Tc_segmento                           as Target_Segmento,
                          log10(Td_deuda_bci_avg3m+1)             as Target_Deuda,
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio,
                          Td_n_inter                            as Target_Interacciones,

                          -- Estructura del HH
                          Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn,
                          COALESCE(Td_n_emp_rel_cab, 0)  / CASE WHEN Td_n_pj < 1 THEN 1 ELSE Td_n_pj END  as Td_rel_emp_cabecera,

                          -- Productos Financieros: Deuda
                          log10(Td_deuda_sf_cons_avg3m+1) as Td_deuda_sf_cons_avg3m,
                          log10(Td_deuda_sf_com_avg3m+1)  as Td_deuda_sf_com_avg3m,
                          log10(Td_deuda_sf_hip_avg3m+1)  as Td_deuda_sf_hip_avg3m,

                          -- Productos Financieros: Inversiones
                          log10(Td_inv_dap_avg12m+1) Td_inv_dap_avg12m,
                          log10(Td_inv_ffmm_avg12m+1) Td_inv_ffmm_avg12m,
                          log10(Td_inv_cdb_avg12m+1) Td_inv_cdb_avg12m,
                          log10(Td_monto_emi_inst_fin_clp + 850*Td_monto_emi_inst_fin_odp + 1) Td_inv_comp_avg_12m,

                          -- Principalidad: Everyday Banking                      
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
                          log10(Td_monto_trx_tc + Td_monto_trx_td + 1)  as Te_monto_trj,
                          CASE 
                            WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                            ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                          END  as Td_saldo_vista,
                          log10(Td_volumen_mesa_12m + 1)                            as Te_vol_mesa,
                          
                          -- Cotidianidad bancaria
                          Td_num_trx_td_12m + Td_num_trx_td_12m + Td_num_tef_12m         as Te_num_trj_tef,

                          -- Interacciones
                          Td_n_inter_banquero / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_banquero,
                          Td_n_inter_cabecera / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_cabecera,
                          Td_n_inter_presencial / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_pres,

                          -- Tiene otros productos? Complejidad
                          CASE WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 END  +
                          CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END +
                          CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
                          CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
                          CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   AS Td_n_prod_fin

                      FROM analytics_inversiones.t_pdlb_pca_bpr
                      where Tc_segmento is not null
                    """).toPandas()

######################## TRANSFORMAR DATOS ########################
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = pandas_df[target_cols]

# Retira las columnas target del PCA
df = pandas_df.drop(columns=target_cols)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

import matplotlib.cm as cm
from matplotlib.ticker import PercentFormatter

##--/* ***************************************************************************
##--**            PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=6)
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}".format(sum(pca.explained_variance_ratio_[:3]), 
                                                                sum(pca.explained_variance_ratio_[:6])))

##--/* ***************************************************************************
##--**             GRAFICO AGRUPADO POR TODAS LAS COMPONENTES			**
##--******************************************************************************
# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(12,8))
bars = plt.bar(range(len(explained_variance)), explained_variance)

# Set labels
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada (%)')

# Añadir porcentaje encima de cada barra
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01,
             '{:.2%}'.format(yval), ha='center', va='bottom')  # redondea a 2 decimales y forma de porcentaje

# Cambiar scale de Y a porcentaje
plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
plt.xticks(np.arange(len(explained_variance)), np.arange(1, len(explained_variance)+1))
plt.show()

##--/* ***************************************************************************
##--**             GRAFICO POR COMPONENTE			**
##--******************************************************************************
# Crear un mapa de colores
colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))

# Grafica los loadings para cada componente
for i, component in enumerate(pca.components_):
    # Crear un mapa de colores
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component, color=colors[i])
    plt.xticks(np.arange(len(component)), list(df.columns[:len(component)]), rotation=90)
    plt.title(f"Componente Principal {i+1}")
    plt.show()