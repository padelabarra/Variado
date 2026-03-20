# Databricks notebook source
# MAGIC %md
# MAGIC #I. PCA: Tablon Analitico BPR

# COMMAND ----------

# MAGIC %md
# MAGIC Buscamos hacer un analisis de los **componentes principales de households de la banca privada**, para ello usamos el tablón analítico correspondiente y luego hacemos un PCA. <br> Todo de manera de lograr un **índice de vinculación** de los clientes a nivel de Household. 
# MAGIC
# MAGIC Se toman las siguientes fuentes de información:
# MAGIC 1. Mallas Societarias
# MAGIC 2. Mallas familiares
# MAGIC 3. Registros de interacciones con ejecutivos en Salesforce

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Leer datos a Teradata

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

# MAGIC %md
# MAGIC ## 2. Analisis por Categoría de Variables

# COMMAND ----------

# MAGIC %md
# MAGIC Se tienen multiples variables que se agruparon en **cinco categorías distintas**, las correspondientes a:
# MAGIC
# MAGIC A. Variables de Estructura del HH <br>
# MAGIC B. Variables relacionadas a Inversiones y Necesidades de Capital <br>
# MAGIC C. Variables relacionadas a Productos Financieros del Banco<br>
# MAGIC D. Variables Internacionales<br>
# MAGIC E. Variables relacionadas a las Interacciones del HH con el Banco

# COMMAND ----------

# MAGIC %md
# MAGIC #### A. Variables Estructura: Estructura del HouseHold
# MAGIC ¿Quién es el cabecera? ¿Quiénes son los relacionados? ¿Cómo se compone el Household? <br><br>. 
# MAGIC 1. **Clientes en HH**: PJ, PN, con Inversiones, con Dap, con CDB, con FFMM, con deuda, con Deuda Hip., con CN, con CMX, con compra de monedas, con disparos, con tarjeta BCI
# MAGIC 2. **MF Relacionados**: cuantos padres, cuantos casados
# MAGIC 3. **MF Cabecera**: Casado, N hijos, N hermanos
# MAGIC 4. **Salesforce**: mujeres, hombres, n cta corriente, n ffmmm, n credito
# MAGIC 5. **MS**: empresas relacionadas al holding, empresas relacionadas al cabecera

# COMMAND ----------

# MAGIC %md
# MAGIC #####i) Pairplot

# COMMAND ----------

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""select
                          Td_n_pj,
                          Td_n_pn,
                          Td_n_inv,
                          Td_n_dap,
                          Td_n_cdb,
                          Td_n_ffmm,
                          Td_n_deuda,
                          Td_n_deuda_hip,
                          Td_n_deuda_comer,
                          Td_n_saldo_vista,
                          Td_n_saldo_ccx,
                          Td_n_compra_venta_divisas,
                          Td_n_interactua_compt_mn,
                          Td_n_usa_trj_bci,
                          Td_hijos_cab,
                          Td_familia_origen_cab,
                          Td_familia_2do_orden_cab,
                          Td_n_emp_rel_hh,
                          Td_n_emp_rel_cab,
                          Td_n_mujeres,
                          Td_n_hombres,
                          Td_n_sf_cta_corriente,
                          Td_n_sf_credito
                        from analytics_inversiones.t_pdlb_pca_bpr""").toPandas()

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
# MAGIC #####ii) PCA

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""select
                          -- Variables Target
                          Td_cabecera as Target_Cabecera,
                          log10(Td_INR_12m)  as Target_INR,
                          log10(Td_aum_bci)  as Target_AUM,
                          Tc_segmento as Target_Segmento,
                          log10(Td_deuda_bci_avg3m) as Target_Deuda,
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m) as Target_Patrimonio,
                          Td_n_inter  as Target_Interacciones,

                          -- Features
                          Td_n_pj, 
                          Td_n_pn,
                          Td_n_inv, -- tiene o no tiene 
                          Td_n_dap, -- ratio de 
                          Td_n_cdb,
                          Td_n_ffmm, -- composiciones no correlacionada con Q de todos
                          Td_n_deuda,
                          Td_n_deuda_hip,
                          Td_n_deuda_comer,
                          Td_n_saldo_vista,
                          Td_n_saldo_ccx,
                          Td_n_compra_venta_divisas,
                          Td_n_interactua_compt_mn,
                          Td_n_usa_trj_bci,
                          Td_familia_origen_hh,
                          Td_familia_2do_orden_hh,
                          Td_conyuge_cab,
                          Td_hijos_cab,
                          Td_familia_origen_cab,
                          Td_familia_2do_orden_cab,
                          Td_n_emp_rel_hh,
                          Td_n_emp_rel_cab,
                          Td_n_mujeres,
                          Td_n_hombres,
                          Td_n_sf_cta_corriente,
                          Td_n_sf_credito
                        from analytics_inversiones.t_pdlb_pca_bpr
                        where Tc_segmento is not null
                        """).toPandas()

# Almacena las características
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = pandas_df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = pandas_df.drop(columns=target_cols)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(10,5))
plt.bar(range(len(explained_variance)), explained_variance)
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada')
plt.show()

# Realizamos los gráficos de cada componente principal
n_pcs = pca.components_.shape[0]

for i, component in enumerate(pca.components_):
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component)
    plt.xticks(np.arange(len(component)), list(pandas_df.columns), rotation=90)
    plt.title(f"Componente Principal {i}")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####iii) Biplot PCA

# COMMAND ----------

import numpy as np

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data=principal_components[:, :2], columns=["PC1", "PC2"])
combinations = list(itertools.combinations(range(3), 2))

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

import seaborn as sns

# Vamos a utilizar las dos primeras componentes
principal_df = pd.DataFrame(data=principal_components[:, :2],
                            columns=["componente_1", "componente_2"])

# Ahora puedes concatenar `preserved_df` con `principal_df`
final_df = pd.concat([preserved_df, principal_df], axis=1)

# Vamos a visualizar los scores en un gráfico de dispersión
for i in target_cols:
    plt.figure(figsize=(10, 10))
    sns.scatterplot(data=final_df, x="componente_1", y="componente_2", hue=i)
    plt.title("Biplot PCA {0}".format(i))
    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")
    plt.axhline(0, color='black',linewidth=1) # Linea horizontal
    plt.axvline(0, color='black',linewidth=1) # Linea vertical
    plt.xlim([-4, 4])
    plt.ylim([-4, 4])
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### B. Variables Inversiones: Necesidades de Capital, Control y Sofisticación Inv.  
# MAGIC
# MAGIC Frecuencia de retiros, para que se usa la liquidez, ¿cliente controlador/delegador?, ¿sofisticado? <br><br>
# MAGIC 1. **Número**:  DAP, CDB, FFMM, Saldo CCT, Saldo MX
# MAGIC 2. **Monto máximo 12M (LOG)**: FFMM, DAP, CDB
# MAGIC 3. **Monto promedio 12M (LOG)**: FFMM, DAP, CDB
# MAGIC 4. **Saldo CCT (LOG)**: promedio MN y MX 3m, maximo 12M, 
# MAGIC 5. **Monto Competencia (LOG)**: TEF, LBTR, ODP
# MAGIC 6. **Bienes raices (LOG)**: monto promedio 3M
# MAGIC 7. **Deuda (LOG)**: BCI 3M, SF 3M
# MAGIC 8. Recurrencia en retiros-> pendiente, definida como rescates que terminan en cuenta corriente y luego desaparecen

# COMMAND ----------

# MAGIC %md
# MAGIC #####i) Pairplot y Correlaciones

# COMMAND ----------

# MAGIC %md
# MAGIC import seaborn as sns
# MAGIC from pyspark.sql.functions import col
# MAGIC
# MAGIC # Transforma tu DataFrame de Spark a Pandas
# MAGIC df = spark.sql("""select
# MAGIC                     Td_n_dap,
# MAGIC                     Td_n_ffmm,
# MAGIC                     Td_n_cdb,
# MAGIC                     Td_n_saldo_vista,
# MAGIC                     Td_n_saldo_ccx,
# MAGIC                     log10(Td_inv_clp_avg12m),
# MAGIC                     log10(Td_inv_usd_avg12m),
# MAGIC                     log10(Td_inv_monex_avg12m),
# MAGIC                     log10(Td_max_dap_mn_12m),
# MAGIC                     log10(Td_inv_ffmm_max12m),
# MAGIC                     log10(Td_inv_cdb_max12m),
# MAGIC                     log10(Td_deuda_bci_avg3m),
# MAGIC                     log10(Td_deuda_sf_avg3m),
# MAGIC                     log10(Td_bbrr_avg3m),
# MAGIC                     log10(Td_veh_avg_3m),
# MAGIC                     log10(Td_venta_mx_12m),
# MAGIC                     log10(Td_compra_mx_12m),
# MAGIC                     log10(Td_monto_emi_inst_fin_clp),
# MAGIC                     log10(Td_n_emi_inst_fin_clp),
# MAGIC                     log10(Td_monto_emi_inst_fin_odp),
# MAGIC                     log10(Td_monto_rec_inst_fin_odp),
# MAGIC                     log10(Td_saldo_mn_avg3m),
# MAGIC                     log10(Td_saldo_mx_avg3m)
# MAGIC                   from analytics_inversiones.t_pdlb_pca_bpr
# MAGIC                   """)
# MAGIC
# MAGIC # Asumo que tienes un DataFrame llamado "df" 
# MAGIC pandas_df = df.select(*(col(c).cast("float") for c in df.columns)).toPandas()
# MAGIC sns.pairplot(pandas_df)
# MAGIC plt.show()
# MAGIC
# MAGIC # Calcula la matriz de correlación
# MAGIC corr = pandas_df.corr()
# MAGIC
# MAGIC # Genera el heatmap de las correlaciones
# MAGIC plt.figure(figsize=(15, 15))
# MAGIC sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
# MAGIC plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####ii) PCA

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""select
                          -- Variables Target
                          Td_cabecera as Target_Cabecera,
                          log10(Td_INR_12m)  as Target_INR,
                          log10(Td_aum_bci)  as Target_AUM,
                          Tc_segmento as Target_Segmento,
                          log10(Td_deuda_bci_avg3m) as Target_Deuda,
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m) as Target_Patrimonio,
                          Td_n_inter  as Target_Interacciones,

                          -- Variables Features
                          Td_n_dap,
                          Td_n_ffmm,
                          Td_n_cdb,
                          Td_n_saldo_vista,
                          Td_n_saldo_ccx,
                          log10(Td_inv_clp_avg12m),
                          log10(Td_inv_usd_avg12m),
                          log10(Td_inv_monex_avg12m),
                          log10(Td_max_dap_mn_12m),
                          log10(Td_inv_ffmm_max12m),
                          log10(Td_inv_cdb_max12m),
                          log10(Td_deuda_bci_avg3m),
                          log10(Td_deuda_sf_avg3m),
                          log10(Td_bbrr_avg3m),
                          log10(Td_veh_avg_3m),
                          log10(Td_venta_mx_12m),
                          log10(Td_compra_mx_12m),
                          log10(Td_monto_emi_inst_fin_clp),
                          log10(Td_n_emi_inst_fin_clp),
                          log10(Td_monto_emi_inst_fin_odp),
                          log10(Td_monto_rec_inst_fin_odp),
                          log10(Td_saldo_mn_avg3m),
                          log10(Td_saldo_mx_avg3m)
                        from analytics_inversiones.t_pdlb_pca_bpr
                        where Tc_segmento is not null
                        """).toPandas()

pandas_df = pandas_df.fillna(0)

# Almacena las características
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = pandas_df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = pandas_df.drop(columns=target_cols)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(10,5))
plt.bar(range(len(explained_variance)), explained_variance)
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada')
plt.show()

# Realizamos los gráficos de cada componente principal
n_pcs = pca.components_.shape[0]

for i, component in enumerate(pca.components_):
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component)
    plt.xticks(np.arange(len(component)), list(pandas_df.columns), rotation=90)
    plt.title(f"Componente Principal {i}")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####iii) Biplot PCA

# COMMAND ----------

import numpy as np

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data=principal_components[:, :2], columns=["PC1", "PC2"])
combinations = list(itertools.combinations(range(3), 2))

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

import seaborn as sns

# Vamos a utilizar las dos primeras componentes
principal_df = pd.DataFrame(data=principal_components[:, :2],
                            columns=["componente_1", "componente_2"])

# Ahora puedes concatenar `preserved_df` con `principal_df`
final_df = pd.concat([preserved_df, principal_df], axis=1)

# Vamos a visualizar los scores en un gráfico de dispersión
for i in target_cols:
    plt.figure(figsize=(10, 10))
    sns.scatterplot(data=final_df, x="componente_1", y="componente_2", hue=i)
    plt.title("Biplot PCA {0}".format(i))
    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")
    plt.xlim([-4, 4])
    plt.ylim([-4, 4])
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### C. Variables Comerciales: Productos financieros
# MAGIC ¿Que productos ocupa del banco? ¿Con qué frecuencia? ¿Qué le podemos ofrecer? ¿Quiénes dentro del HH los ocupan?<br><br>
# MAGIC 1. **N clientes**: Tarjeta Cred., Tarjeta Deb., LBTR, ODP, TEF, Saldos Vista, Saldos MX, Productos INV, Creditos, 
# MAGIC 2. **Monto 12M**: Tarjeta Cred., Tarjeta Deb., Creditos Consumo, Hipotecarios, Comerciales, Saldos Inversiones, 
# MAGIC 3. **N de transacciones 12M**: Tarjetas,  Creditos, LBTR, ODP, TEF, Inversiones
# MAGIC 4. **Ingresos generados por tipo de Producto**: Margen Bruto, INR por producto (proratta)
# MAGIC 5. **Clasificacion SF Cliente**: Clasificacion del cliente por producto en SF
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #####i) Pairplot y Correlaciones

# COMMAND ----------

# MAGIC %md
# MAGIC import seaborn as sns
# MAGIC from pyspark.sql.functions import col
# MAGIC
# MAGIC # Transforma tu DataFrame de Spark a Pandas
# MAGIC df = spark.sql("""select/*
# MAGIC                     Td_n_dap,
# MAGIC                     Td_n_ffmm,
# MAGIC                     Td_n_cdb,
# MAGIC                     Td_n_saldo_vista,
# MAGIC                     Td_n_saldo_ccx,
# MAGIC                     Td_n_usa_trj_bci,
# MAGIC                     Td_n_lbtr,
# MAGIC                     Td_n_tef,
# MAGIC                     Td_n_odp,
# MAGIC                     Td_n_deuda_hip,
# MAGIC                     Td_n_deuda_cons,
# MAGIC                     Td_n_deuda_comer,
# MAGIC                     Td_num_tef_12m,
# MAGIC                     Td_num_vvta_emi_12m,
# MAGIC                     Td_num_vvta_rec_12m,
# MAGIC                     Td_num_odp_rec_12m,
# MAGIC                     Td_num_odp_emi_12m,
# MAGIC                     Td_num_lbtr_12m,
# MAGIC                     Td_volumen_mesa_12m,
# MAGIC                     Te_num_trnf_rem_emi_12m,
# MAGIC                     Te_num_trnf_rem_rec_12m,
# MAGIC                     Te_num_trnf_div_emi_12m,
# MAGIC                     Te_num_trnf_div_rec_12m,
# MAGIC                     Te_num_trnf_prv_emi_12m,
# MAGIC                     Te_num_trnf_prv_rec_12m,*/
# MAGIC                     log10(Td_venta_mx_12m),
# MAGIC                     log10(Td_compra_mx_12m),
# MAGIC                     log10(Te_monto_trnf_rem_emi_12m),
# MAGIC                     log10(Te_monto_trnf_rem_rec_12m),
# MAGIC                     log10(Te_monto_trnf_div_emi_12m),
# MAGIC                     log10(Te_monto_trnf_div_rec_12m),
# MAGIC                     log10(Te_monto_trnf_prv_emi_12m),
# MAGIC                     log10(Te_monto_trnf_prv_rec_12m),
# MAGIC                     log10(Td_monto_trx_tc),
# MAGIC                     log10(Td_monto_trx_td),
# MAGIC                     log10(Td_deuda_bci_com_avg3m),
# MAGIC                     log10(Td_deuda_bci_cons_avg3m),
# MAGIC                     log10(Td_deuda_bci_hip_avg3m),
# MAGIC                     log10(Td_deuda_sf_cons_avg3m),
# MAGIC                     log10(Td_deuda_sf_com_avg3m),
# MAGIC                     log10(Td_deuda_sf_hip_avg3m),
# MAGIC                     log10(Td_bbrr_avg3m),
# MAGIC                     log10(Td_veh_avg_3m),
# MAGIC                     log10(Td_INR_12m),
# MAGIC                     log10(Td_margen_bruto_12m),
# MAGIC                     log10(Td_monto_emi_inst_fin_clp),
# MAGIC                     log10(Td_n_emi_inst_fin_clp),
# MAGIC                     log10(Td_monto_emi_inst_fin_odp),
# MAGIC                     log10(Td_monto_rec_inst_fin_odp),
# MAGIC                     log10(Td_saldo_mn_avg3m),
# MAGIC                     log10(Td_saldo_mx_avg3m)
# MAGIC                   from analytics_inversiones.t_pdlb_pca_bpr
# MAGIC                   """)
# MAGIC
# MAGIC # Asumo que tienes un DataFrame llamado "df" 
# MAGIC pandas_df = df.select(*(col(c).cast("float") for c in df.columns)).toPandas()
# MAGIC sns.pairplot(pandas_df)
# MAGIC plt.show()
# MAGIC
# MAGIC # Calcula la matriz de correlación
# MAGIC corr = pandas_df.corr()
# MAGIC
# MAGIC # Genera el heatmap de las correlaciones
# MAGIC plt.figure(figsize=(15, 15))
# MAGIC sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
# MAGIC plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####ii) PCA

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""select
                    -- Variables Target
                    Td_cabecera as Target_Cabecera,
                    log10(Td_INR_12m)  as Target_INR,
                    log10(Td_aum_bci)  as Target_AUM,
                    Tc_segmento as Target_Segmento,
                    log10(Td_deuda_bci_avg3m) as Target_Deuda,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m) as Target_Patrimonio,
                    Td_n_inter  as Target_Interacciones,
                    
                    -- Variables Features
                    Td_n_dap,
                    Td_n_ffmm,
                    Td_n_cdb,
                    Td_n_saldo_vista,
                    Td_n_saldo_ccx,
                    Td_n_usa_trj_bci,
                    Td_n_lbtr,
                    Td_n_tef,
                    Td_n_odp,
                    Td_n_deuda_hip,
                    Td_n_deuda_cons,
                    Td_n_deuda_comer,
                    Td_num_vvta_emi_12m,
                    Td_num_vvta_rec_12m,
                    Td_num_odp_rec_12m,
                    Td_num_odp_emi_12m,
                    Td_num_lbtr_12m,
                    Td_num_tef_12m,
                    Td_volumen_mesa_12m,
                    Te_num_trnf_rem_emi_12m,
                    Te_num_trnf_rem_rec_12m,
                    Te_num_trnf_div_emi_12m,
                    Te_num_trnf_div_rec_12m,
                    log10(Td_venta_mx_12m),
                    log10(Td_compra_mx_12m),
                    log10(Te_monto_trnf_rem_emi_12m),
                    log10(Te_monto_trnf_rem_rec_12m),
                    log10(Te_monto_trnf_div_emi_12m),
                    log10(Te_monto_trnf_div_rec_12m),
                    log10(Td_monto_trx_tc),
                    log10(Td_monto_trx_td),
                    log10(Td_deuda_bci_com_avg3m),
                    log10(Td_deuda_bci_cons_avg3m),
                    log10(Td_deuda_bci_hip_avg3m),
                    log10(Td_deuda_sf_cons_avg3m),
                    log10(Td_deuda_sf_com_avg3m),
                    log10(Td_deuda_sf_hip_avg3m),
                    log10(Td_bbrr_avg3m),
                    log10(Td_veh_avg_3m),
                    log10(Td_INR_12m),
                    log10(Td_margen_bruto_12m),
                    log10(Td_compra_mx_12m),
                    log10(Td_monto_emi_inst_fin_clp),
                    log10(Td_n_emi_inst_fin_clp),
                    log10(Td_monto_emi_inst_fin_odp),
                    log10(Td_monto_rec_inst_fin_odp),
                    log10(Td_saldo_mn_avg3m),
                    log10(Td_saldo_mx_avg3m)
                  from analytics_inversiones.t_pdlb_pca_bpr
                        where Tc_segmento is not null
                  """).toPandas()

# Almacena las características
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = pandas_df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = pandas_df.drop(columns=target_cols)
pandas_df = pandas_df.fillna(0)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(10,5))
plt.bar(range(len(explained_variance)), explained_variance)
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada')
plt.show()

# Grafica los loadings para cada componente
for i, component in enumerate(pca.components_):
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component)
    plt.xticks(np.arange(len(component)), list(pandas_df.columns), rotation=90)
    plt.title(f"Componente Principal {i}")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####iii) Biplot PCA

# COMMAND ----------

# MAGIC %md
# MAGIC import numpy as np
# MAGIC
# MAGIC pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
# MAGIC principal_df = pd.DataFrame(data=principal_components[:, :2], columns=["PC1", "PC2"])
# MAGIC combinations = list(itertools.combinations(range(3), 2))
# MAGIC
# MAGIC # Crear diccionarios para almacenar las diez mejores características y sus loadings para cada componente
# MAGIC top_features_per_component = {}
# MAGIC
# MAGIC for i in range(pca.n_components_):
# MAGIC     # Ordenamos los loadings de cada componente en orden descendente por valor absoluto
# MAGIC     sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending=False)
# MAGIC     
# MAGIC     # Guardamos las diez mejores características y sus loadings
# MAGIC     top_features_per_component['PC'+str(i+1)] = sorted_loadings[:10]
# MAGIC     
# MAGIC for combo in combinations:
# MAGIC     fig, ax = plt.subplots()
# MAGIC     
# MAGIC     # Tomamos las diez mejores características para cada componente en la combinación actual
# MAGIC     relevant_features = top_features_per_component['PC'+str(combo[0]+1)].index.union(top_features_per_component['PC'+str(combo[1]+1)].index)
# MAGIC     
# MAGIC     # Agregamos las flechas solo para las características relevantes
# MAGIC     for feature in relevant_features:
# MAGIC         ax.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*3, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*3, color='r', alpha=0.5)
# MAGIC         ax.text(pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*5, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*5, feature, color='g', fontsize=8)
# MAGIC
# MAGIC     ax.set_xlabel('PC' + str(combo[0]+1))
# MAGIC     ax.set_ylabel('PC' + str(combo[1]+1))
# MAGIC     ax.set_title(f'Gráfico de Componente Principal {combo[0]+1} vs Componente Principal {combo[1]+1}')
# MAGIC     plt.show()
# MAGIC
# MAGIC # Imprimir las listas de las diez mejores características para cada componente
# MAGIC for component, top_features in top_features_per_component.items():
# MAGIC     print("\n\n", component)
# MAGIC     print(top_features)

# COMMAND ----------

# Transformamos los componentes a dataframe
pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data=principal_components[:, :2], columns=["PC1", "PC2"])

# Ahora puedes concatenar `preserved_df` con `principal_df`
final_df = pd.concat([preserved_df, principal_df], axis=1)

for i in target_cols:
    plt.figure(figsize=(10, 10))
    sns.scatterplot(data=final_df, x="PC1", y="PC2", hue=i)

    # Agregamos las líneas representando las variables
    for i in range(pca_loadings.shape[0]):
        plt.arrow(0, 0, pca_loadings.PC1[i]*3, pca_loadings.PC2[i]*3, color='r',alpha=0.5)
        if i < 10: # Mostrar solo para las 10 primeras variables
            plt.text(pca_loadings.PC1[i]* 3.15, pca_loadings.PC2[i] * 3.15, pca_loadings.index[i], color='g', ha='center', va='center')
      
    plt.title("Biplot PCA {0}".format(i))
    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")
    plt.axhline(0, color='black',linewidth=1) # Linea horizontal
    plt.axvline(0, color='black',linewidth=1) # Linea vertical
    plt.xlim([-4, 4])
    plt.ylim([-4, 4])
    plt.grid()
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### D. Variables Internacionales: Productos Offshore
# MAGIC ¿Clientes con evidencia internacional? <br> <br>
# MAGIC 1. **Número Clientes**: N clientes operacion FX, N clientes con FFMM int, N clientes con disparos a la competencia, 
# MAGIC 2. **Monto 12M en USD**: FFMM, monto comprado/vendido USD, AUM en USD promedio, Saldo promedio MX, saldo maximo MX, Monto promedio compra USD, Monto promedio vendido USD 
# MAGIC 3. **Número de Trx**: ODP_emi, ODP_rec, uso de tarjeta en USD, Compra/Venta monedas
# MAGIC 4. **Competencia**: N trx recibidas competencia, N trx enviadas, Monto recibido, Monto enviado, 

# COMMAND ----------

# MAGIC %md
# MAGIC #####i) Pairplot y Correlaciones

# COMMAND ----------

# MAGIC %md
# MAGIC import seaborn as sns
# MAGIC from pyspark.sql.functions import col
# MAGIC
# MAGIC # Transforma tu DataFrame de Spark a Pandas
# MAGIC df = spark.sql("""select
# MAGIC                     log10(Td_monto_emi_inst_fin_clp),
# MAGIC                     Td_n_emi_inst_fin_clp,
# MAGIC                     log10(Td_monto_emi_inst_fin_odp),
# MAGIC                     log10(Td_monto_rec_inst_fin_odp),
# MAGIC                     Td_n_tef_comp_12m,
# MAGIC                     Td_n_lbtr_comp_12m,
# MAGIC                     log10(a.Td_monto_tef_comp_12m),
# MAGIC                     log10(a.Td_monto_lbtr_comp_12m),
# MAGIC                     a.Td_n_odp_comp_12m,
# MAGIC                     log10(a.Td_monto_odp_comp_12m),
# MAGIC                     log10(a.Td_max_odp_comp_12m)
# MAGIC                   from analytics_inversiones.t_pdlb_pca_bpr a
# MAGIC                   """)
# MAGIC
# MAGIC # Asumo que tienes un DataFrame llamado "df" 
# MAGIC pandas_df = df.select(*(col(c).cast("float") for c in df.columns)).toPandas()
# MAGIC sns.pairplot(pandas_df)
# MAGIC plt.show()
# MAGIC
# MAGIC # Calcula la matriz de correlación
# MAGIC corr = pandas_df.corr()
# MAGIC
# MAGIC # Genera el heatmap de las correlaciones
# MAGIC plt.figure(figsize=(15, 15))
# MAGIC sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
# MAGIC plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####ii) PCA

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np

# Transforma tu DataFrame de Spark a Pandas
df = spark.sql("""select
                    -- Variables Target
                    Td_cabecera as Target_Cabecera,
                    log10(Td_INR_12m)  as Target_INR,
                    log10(Td_aum_bci)  as Target_AUM,
                    Tc_segmento as Target_Segmento,
                    log10(Td_deuda_bci_avg3m) as Target_Deuda,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m) as Target_Patrimonio,
                    Td_n_inter  as Target_Interacciones,

                    -- Variables features
                    log10(Td_monto_emi_inst_fin_clp),
                    Td_n_emi_inst_fin_clp,
                    log10(Td_monto_emi_inst_fin_odp),
                    log10(Td_monto_rec_inst_fin_odp),
                    Td_n_tef_comp_12m,
                    Td_n_lbtr_comp_12m,
                    log10(a.Td_monto_tef_comp_12m),
                    log10(a.Td_monto_lbtr_comp_12m),
                    a.Td_n_odp_comp_12m,
                    log10(a.Td_monto_emi_inst_fin_odp),
                    log10(a.Td_max_odp_comp_12m)
                  from analytics_inversiones.t_pdlb_pca_bpr a
                        where Tc_segmento is not null
                  """).toPandas()

# Almacena las características
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = df.drop(columns=target_cols)
pandas_df = pandas_df.fillna(0)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data=principal_components[:, :2], columns=["PC1", "PC2"])
combinations = list(itertools.combinations(range(3), 2))

# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(10,5))
plt.bar(range(len(explained_variance)), explained_variance)
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada')
plt.show()

# Grafica los loadings para cada componente
for i, component in enumerate(pca.components_):
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component)
    plt.xticks(np.arange(len(component)), list(pandas_df.columns), rotation=90)
    plt.title(f"Componente Principal {i}")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####iii) Biplot PCA

# COMMAND ----------

# MAGIC %md
# MAGIC import numpy as np
# MAGIC
# MAGIC combinations = list(itertools.combinations(range(3), 2))
# MAGIC
# MAGIC # Crear diccionarios para almacenar las diez mejores características y sus loadings para cada componente
# MAGIC top_features_per_component = {}
# MAGIC
# MAGIC for i in range(pca.n_components_):
# MAGIC     # Ordenamos los loadings de cada componente en orden descendente por valor absoluto
# MAGIC     sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending=False)
# MAGIC     
# MAGIC     # Guardamos las diez mejores características y sus loadings
# MAGIC     top_features_per_component['PC'+str(i+1)] = sorted_loadings[:10]
# MAGIC     
# MAGIC for combo in combinations:
# MAGIC     fig, ax = plt.subplots()
# MAGIC     
# MAGIC     # Tomamos las diez mejores características para cada componente en la combinación actual
# MAGIC     relevant_features = top_features_per_component['PC'+str(combo[0]+1)].index.union(top_features_per_component['PC'+str(combo[1]+1)].index)
# MAGIC     
# MAGIC     # Agregamos las flechas solo para las características relevantes
# MAGIC     for feature in relevant_features:
# MAGIC         ax.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*3, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*3, color='r', alpha=0.5)
# MAGIC         ax.text(pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*3.15, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*3.15, feature, color='g')
# MAGIC
# MAGIC     ax.set_xlabel('PC' + str(combo[0]+1))
# MAGIC     ax.set_ylabel('PC' + str(combo[1]+1))
# MAGIC     ax.set_title(f'Gráfico de Componente Principal {combo[0]+1} vs Componente Principal {combo[1]+1}')
# MAGIC     plt.show()
# MAGIC
# MAGIC # Imprimir las listas de las diez mejores características para cada componente
# MAGIC for component, top_features in top_features_per_component.items():
# MAGIC     print("\n\n", component)
# MAGIC     print(top_features)

# COMMAND ----------

import seaborn as sns

# Vamos a utilizar las dos primeras componentes
principal_df = pd.DataFrame(data=principal_components[:, :2],
                            columns=["componente_1", "componente_2"])

# Ahora puedes concatenar `preserved_df` con `principal_df`
final_df = pd.concat([preserved_df, principal_df], axis=1)

# Vamos a visualizar los scores en un gráfico de dispersión
for i in target_cols:
    plt.figure(figsize=(10, 10))
    sns.scatterplot(data=final_df, x="componente_1", y="componente_2", hue=i)
    plt.title("Biplot PCA {0}".format(i))
    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")
    plt.xlim([-4, 4])
    plt.ylim([-4, 4])
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### E. Variables Interacciones: Relacion con Banco  
# MAGIC ¿Quienes interactuan con el cliente? ¿Con que frecuencia? ¿Que canal es el preferido? ¿Existe algun posible sucesor? ¿Quién es el que ocupa más capacity asistido? <br> <br>
# MAGIC
# MAGIC 1. **Interacciones**: N de interacciones, N con consejero, N con banquero, N por relacionados, N por clientes, Motivos, Canal
# MAGIC 2. **Composicion**: PN, PJ, relacionados, Mujeres, Hombres, Edad Cabecera
# MAGIC 3. **Productos Financieros**: INR, Margen Bruto, AUM, Uso de Tarjetas

# COMMAND ----------

# MAGIC %md
# MAGIC #####i) Pairplot y Correlaciones

# COMMAND ----------

# MAGIC %md
# MAGIC import seaborn as sns
# MAGIC from pyspark.sql.functions import col
# MAGIC
# MAGIC # Transforma tu DataFrame de Spark a Pandas
# MAGIC df = spark.sql("""select
# MAGIC                     Td_n_inter,
# MAGIC                     Td_n_inter_banquero,
# MAGIC                     Td_n_inter_consejero,
# MAGIC                     Td_n_inter_cabecera,
# MAGIC                     Td_n_inter_relacionado,
# MAGIC                     Td_n_inter_presencial,
# MAGIC                     Td_n_inter_remotas,
# MAGIC                     log10(Td_INR_12m),
# MAGIC                     log10(Td_aum_bci),
# MAGIC                     Td_n_usa_trj_bci,
# MAGIC                     Td_n_emp_rel_hh,
# MAGIC                     Td_n_interactua_compt_mn,
# MAGIC                     Td_n_mujeres,
# MAGIC                     Td_n_hombres,
# MAGIC                     Td_n_pn,
# MAGIC                     Td_n_pj
# MAGIC                   from analytics_inversiones.t_pdlb_pca_bpr
# MAGIC                   """)
# MAGIC
# MAGIC # Asumo que tienes un DataFrame llamado "df" 
# MAGIC pandas_df = df.select(*(col(c).cast("float") for c in df.columns)).toPandas()
# MAGIC sns.pairplot(pandas_df)
# MAGIC plt.show()
# MAGIC
# MAGIC # Calcula la matriz de correlación
# MAGIC corr = pandas_df.corr()
# MAGIC
# MAGIC # Genera el heatmap de las correlaciones
# MAGIC plt.figure(figsize=(15, 15))
# MAGIC sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
# MAGIC plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##### ii) PCA

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""select
                    -- Variables Target
                    Td_cabecera as Target_Cabecera,
                    log10(Td_INR_12m)  as Target_INR,
                    log10(Td_aum_bci)  as Target_AUM,
                    Tc_segmento as Target_Segmento,
                    log10(Td_deuda_bci_avg3m) as Target_Deuda,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m) as Target_Patrimonio,
                    Td_n_inter  as Target_Interacciones,

                    -- Variables features
                    Td_n_inter,
                    Td_n_inter_banquero,
                    Td_n_inter_consejero,
                    Td_n_inter_cabecera,
                    Td_n_inter_relacionado,
                    Td_n_inter_presencial,
                    Td_n_inter_remotas,
                    log10(Td_INR_12m),
                    log10(Td_aum_bci),
                    log10(Td_deuda_bci_avg3m),
                    Td_n_usa_trj_bci,
                    Td_n_emp_rel_hh,
                    Td_n_interactua_compt_mn,
                    Td_n_mujeres,
                    Td_n_hombres,
                    Td_n_pn,
                    Td_n_pj
                  from analytics_inversiones.t_pdlb_pca_bpr
                        where Tc_segmento is not null
                  """).toPandas()

# Almacena las características
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = pandas_df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = pandas_df.drop(columns=target_cols)
pandas_df = pandas_df.fillna(0)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(10,5))
plt.bar(range(len(explained_variance)), explained_variance)
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada')
plt.show()

# Grafica los loadings para cada componente
for i, component in enumerate(pca.components_):
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component)
    plt.xticks(np.arange(len(component)), list(pandas_df.columns), rotation=90)
    plt.title(f"Componente Principal {i}")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #####iii) Biplot PCA

# COMMAND ----------

# MAGIC %md
# MAGIC import numpy as np
# MAGIC
# MAGIC pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
# MAGIC principal_df = pd.DataFrame(data=principal_components[:, :2], columns=["PC1", "PC2"])
# MAGIC combinations = list(itertools.combinations(range(3), 2))
# MAGIC
# MAGIC # Crear diccionarios para almacenar las diez mejores características y sus loadings para cada componente
# MAGIC top_features_per_component = {}
# MAGIC
# MAGIC for i in range(pca.n_components_):
# MAGIC     # Ordenamos los loadings de cada componente en orden descendente por valor absoluto
# MAGIC     sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending=False)
# MAGIC     
# MAGIC     # Guardamos las diez mejores características y sus loadings
# MAGIC     top_features_per_component['PC'+str(i+1)] = sorted_loadings[:10]
# MAGIC     
# MAGIC for combo in combinations:
# MAGIC     fig, ax = plt.subplots()
# MAGIC     
# MAGIC     # Tomamos las diez mejores características para cada componente en la combinación actual
# MAGIC     relevant_features = top_features_per_component['PC'+str(combo[0]+1)].index.union(top_features_per_component['PC'+str(combo[1]+1)].index)
# MAGIC     
# MAGIC     # Agregamos las flechas solo para las características relevantes
# MAGIC     for feature in relevant_features:
# MAGIC         ax.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*3, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*3, color='r', alpha=0.5)
# MAGIC         ax.text(pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*3.15, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*3.15, feature, color='g')
# MAGIC
# MAGIC     ax.set_xlabel('PC' + str(combo[0]+1))
# MAGIC     ax.set_ylabel('PC' + str(combo[1]+1))
# MAGIC     ax.set_title(f'Gráfico de Componente Principal {combo[0]+1} vs Componente Principal {combo[1]+1}')
# MAGIC     plt.show()
# MAGIC
# MAGIC # Imprimir las listas de las diez mejores características para cada componente
# MAGIC for component, top_features in top_features_per_component.items():
# MAGIC     print("\n\n", component)
# MAGIC     print(top_features)

# COMMAND ----------

import seaborn as sns

# Vamos a utilizar las dos primeras componentes
principal_df = pd.DataFrame(data=principal_components[:, :2],
                            columns=["componente_1", "componente_2"])

# Ahora puedes concatenar `preserved_df` con `principal_df`
final_df = pd.concat([preserved_df, principal_df], axis=1)

# Vamos a visualizar los scores en un gráfico de dispersión
for i in target_cols:
    plt.figure(figsize=(10, 10))
    sns.scatterplot(data=final_df, x="componente_1", y="componente_2", hue=i)
    plt.title("Biplot PCA {0}".format(i))
    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")
    plt.xlim([-4, 4])
    plt.ylim([-4, 4])
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### F. Bienes Patrimoniales  
# MAGIC Cuanta plata tiene el cliente, en que la gasta? <br> <br>
# MAGIC
# MAGIC 1. **Vehículos**: N de interacciones, N con consejero, N con banquero, N por relacionados, N por clientes, Motivos, Canal
# MAGIC 2. **Deuda**: PN, PJ, relacionados, Mujeres, Hombres, Edad Cabecera

# COMMAND ----------

# MAGIC %md
# MAGIC ##### ii) PCA

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np

# Transforma tu DataFrame de Spark a Pandas
df = spark.sql("""select
                    -- Variables Target
                    Td_cabecera as Target_Cabecera,
                    log10(Td_INR_12m)  as Target_INR,
                    log10(Td_aum_bci)  as Target_AUM,
                    Tc_segmento as Target_Segmento,
                    log10(Td_deuda_bci_avg3m) as Target_Deuda,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m) as Target_Patrimonio,
                    Td_n_inter  as Target_Interacciones,

                    -- Variables features
                          log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
                          log10(Td_deuda_bci_cons_avg3m+1) as Td_deuda_bci_cons_avg3m,
                          log10(Td_deuda_bci_com_avg3m+1) as Td_deuda_bci_com_avg3m,
                          log10(Td_deuda_bci_hip_avg3m+1) as Td_deuda_bci_hip_avg3m,
                          log10(Td_deuda_sf_cons_avg3m+1) as Td_deuda_sf_cons_avg3m,
                          log10(Td_deuda_sf_com_avg3m+1) as Td_deuda_sf_com_avg3m,
                          log10(Td_deuda_sf_hip_avg3m+1) as Td_deuda_sf_hip_avg3m, 
                          log10(Td_bbrr_part_avg3m+1) as Td_bbrr_part_avg3m,
                          log10(Td_bbrr_com_avg3m+1) as Td_bbrr_com_avg3m,
                          log10(Td_bbrr_otr_avg3m+1) as Td_bbrr_otr_avg3m,
                          log10(Td_veh_part_avg_3m+1) as Td_veh_part_avg_3m,
                          log10(Td_veh_com_avg_3m+1) as Td_veh_com_avg_3m,
                          log10(Td_veh_otros_avg_3m+1) as Td_veh_otr_avg_3m
                  from analytics_inversiones.t_pdlb_pca_bpr a
                        where Tc_segmento is not null
                  """).toPandas()

# Almacena las características
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones']
preserved_df = df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = df.drop(columns=target_cols)
pandas_df = pandas_df.fillna(0)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data=principal_components[:, :2], columns=["PC1", "PC2"])
combinations = list(itertools.combinations(range(3), 2))

# Graficando la varianza explicada por cada componente
explained_variance = pca.explained_variance_ratio_
plt.figure(figsize=(10,5))
plt.bar(range(len(explained_variance)), explained_variance)
plt.xlabel('Componente Principal')
plt.ylabel('Proporción de Varianza Explicada')
plt.show()

# Grafica los loadings para cada componente
for i, component in enumerate(pca.components_):
    plt.figure(figsize=(10,3))
    plt.bar(range(len(component)), component)
    plt.xticks(np.arange(len(component)), list(pandas_df.columns), rotation=90)
    plt.title(f"Componente Principal {i}")
    plt.show()