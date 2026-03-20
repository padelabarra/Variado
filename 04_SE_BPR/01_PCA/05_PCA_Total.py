# Databricks notebook source
# MAGIC %md
# MAGIC Ejercicio de ver **todas las variables construidas de forma simultanea** en caso de que se encuentren cosas relevantes. Buscamos identificar que variables son las más relevantes a la hora de vincular a un HouseHold.<br><br>
# MAGIC Marco del proyecto dado por **Segmentación Estrátegica BPR**.

# COMMAND ----------

# MAGIC %md
# MAGIC #Iteración 0

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

# Transforma tu DataFrame de Spark a Pandas
df = spark.sql("""select
                          *
                  from analytics_inversiones.t_pdlb_pca_bpr
                  where tc_segmento is not null
                  """).toPandas()

##--/* ***************************************************************************
##--**             Transformando las variables			**
##--******************************************************************************

# Almacena las características y dropea lo que no sirve
drop_cols = ['Td_cabecera','Tc_segmento','Te_periodo_ref','Tf_cumpleaños_cab', 
               'Tc_profesion_cab','Tc_sexo','Tc_estado_civil_cab','Tc_tipo_cliente_sf_cab', 
               'Td_rut_empresa_max_cab','Td_rut_empresa_max_part_cab',
               'Td_median_rango_porc_part_cab', 'Td_N_rut_mas_participa','Td_rut_mas_participa','Td_INR_12m','Td_aum_bci','Td_deuda_bci_avg3m','Td_bbrr_avg3m', 'Td_veh_avg_3m', 'Td_n_inter', 'Tc_perfil_inv', 'Td_ult_saldo_mx', 'Td_ult_saldo_mn', 'Tc_banquero']

target_cols = ['Tc_segmento', 'Td_INR_12m','Td_aum_bci','Td_deuda_bci_avg3m','Td_bbrr_avg3m'
               ,'Td_veh_avg_3m', 'Td_n_inter', 'Tc_perfil_inv', 'Tc_banquero']

preserved_df = df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = df.drop(columns=drop_cols)
pandas_df = pandas_df.fillna(0)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## a. PCA: Todo

# COMMAND ----------

##--/* ***************************************************************************
##--**             PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA()
principal_components = pca.fit_transform(pandas_df_scaled)

##--/* ***************************************************************************
##--**             GRAFICANDO EL GRAFICO AGREGADO POR COMPONENTE			**
##--******************************************************************************
from matplotlib import font_manager as fm
import seaborn as sns

total_variance = sum(pca.explained_variance_ratio_)
current_variance = 0.0
num_components = 0

for explained_variance in pca.explained_variance_ratio_:
     num_components += 1
     current_variance += explained_variance
     if current_variance/total_variance >= 0.80:
         break

print(f"Se requieren {num_components} componentes para explicar el 80% de la varianza total.")


# COMMAND ----------

##--/* ***************************************************************************
##--**             PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

##--/* ***************************************************************************
##--**             GRAFICANDO EL GRAFICO AGREGADO POR COMPONENTE			**
##--******************************************************************************
from matplotlib import font_manager as fm
import seaborn as sns

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name())
fm.fontManager.ttflist.append(new_font)
fig.patch.set_facecolor('white') # cambiar el color del fondo de la figura

# Suma de los 3 y 6 primeros componentes
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}\nSuma 9 Componentes {2}\nSuma 12 Componentes {3}"
      .format(sum(pca.explained_variance_ratio_[:3]), 
              sum(pca.explained_variance_ratio_[:6]),
              sum(pca.explained_variance_ratio_[:9]),
              sum(pca.explained_variance_ratio_[:12])))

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

colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))

fig, axs = plt.subplots(2, 3, figsize=(23,14))
axs = axs.flatten()
for ax in axs:
    ax.set_facecolor('white')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 
    
for i, component in enumerate(pca.components_[:6]):
    # Se calculan los loadings (pesos) de cada variable en el componente
    loadings = pd.DataFrame(component, index=pandas_df.columns, columns=[f"Componente {i+1}"])
    loadings["Abs_component"] = np.abs(loadings[f"Componente {i+1}"])

    # Se ordenan los loadings de mayor a menor por valor absoluto
    sorted_loadings = loadings.sort_values(by="Abs_component", ascending=False)

    # Se seleccionan las 15 variables más relevantes
    top_15 = sorted_loadings[f"Componente {i+1}"].head(15)
    bars = axs[i].bar(range(15), top_15, color=colors[i])

    axs[i].set_xticks(np.arange(15))
    axs[i].set_xticklabels(list(top_15.index), rotation=90, fontsize=12)
    var_exp = pca.explained_variance_ratio_[i]*100
    axs[i].set_title(f"Componente Principal {i+1} - {var_exp:.2f}%", fontsize=16)
    axs[i].set_ylim(-0.7, 0.7)

    # Añadir porcentaje encima de cada barra
    for bar in bars:
        yval = bar.get_height()
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.6, round(yval*100), ha='center', va='bottom', fontsize=10)
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.7, round(var_exp*yval), ha='center', va='bottom', fontsize=10, color='r')
        
plt.tight_layout()  # Para ajustar automáticamente los parámetros de la subtrama
# Aumentar el espacio entre las filas de subgráficos
fig.subplots_adjust(hspace = 0.65)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Biplot

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import itertools

# Inserciones ya realizadas para el ejemplo a continuación

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data = principal_components[:, :2], columns = ["PC1", "PC2"])
combinations = list(itertools.combinations(range(4), 2))

top_features_per_component = {}

for i in range(pca.n_components_):
    sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending = False)
    top_features_per_component['PC'+str(i+1)] = sorted_loadings[:8]

fig, axs = plt.subplots(2, 2, figsize=(23, 17))  # Cambiar eso para una grilla 2x2

for idx, combo in enumerate(combinations):
    row = idx // 2
    col = idx % 2
    ax = axs[row, col]
    
    relevant_features = top_features_per_component['PC'+str(combo[0]+1)].index.union(top_features_per_component['PC'+str(combo[1]+1)].index)
    
    for feature in relevant_features:
        ax.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*3, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*3, color = 'r', alpha = 0.5)
        ax.text(pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*3.15, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*3.15, feature, color = 'b')

    ax.set_xlabel('PC' + str(combo[0]+1))
    ax.set_facecolor('white')
    ax.set_ylabel('PC' + str(combo[1]+1))
    ax.set_ylim(-0.9,0.9)
    ax.set_title(f'Gráfico de Componente Principal {combo[0]+1} vs Componente Principal {combo[1]+1}')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 

plt.tight_layout() # Esto es para garantizar que las gráficas no se superpongan
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #Iteración 1

# COMMAND ----------

# MAGIC %md
# MAGIC ## a. PCA: Primera segmentación

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
import matplotlib.cm as cm

# Transforma tu DataFrame de Spark a Pandas
df = spark.sql("""select
                    -- Target
                    Td_cabecera                           as Target_Cabecera,
                    Tc_banquero                           as Target_Banquero,
                    CASE 
                    WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                    ELSE -1 * log10(ABS(Td_INR_12m))
                    END                   as Target_INR,
                    log10(Td_aum_bci+1)                     as Target_AUM,
                    Tc_segmento                             as Target_Segmento,
                    log10(Td_deuda_bci_avg3m+1)             as Target_Deuda,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio,
                    Td_n_inter                              as Target_Interacciones,
--/* ***************************************************************************
--**             Estructurales			**
--******************************************************************************
                    Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn,
                    (Te_relacionado_pn + Te_relacionado_pj) / (Td_n_pn + Td_n_pj) as Td_porc_rel, 
                    Td_n_pj,
                    
--/* ***************************************************************************
--**             productos financieros			**
--******************************************************************************
                    -- Transaccionales
                    CASE 
                        WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 
                    END  +
                    CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END  +
                    CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
                    CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
                    CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   +
                    CASE WHEN Td_n_tef > 0 THEN 1 ELSE 0 END   +
                    -- Inversiones
                    CASE WHEN Td_n_dap > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_cdb > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_ffmm > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_inv_derivados > 0 THEN 1 ELSE 0 END +
                    -- Dueda 
                    CASE WHEN Td_deuda_bci_cons_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_hip_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_com_avg3m > 0 THEN 1 ELSE 0 END +
                    -- Saldos 
                    CASE WHEN Td_n_saldo_ccx > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_saldo_vista > 0 THEN 1 ELSE 0 END +
                    -- Tarjetas
                    CASE WHEN Td_num_trx_td_12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_num_trx_tc_12m > 0 THEN 1 ELSE 0 END +
                    -- Internacional
                    CASE WHEN Td_monto_emi_inst_fin_odp > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_volumen_mesa_12m > 0 THEN 1 ELSE 0 END +
                    --Otros
                    CASE WHEN Te_inr_leas_fact > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_seguros > 0 THEN 1 ELSE 0 END
                    AS Td_n_prod_fin,
--/* ***************************************************************************
--**             INR			**
--******************************************************************************
                    CASE WHEN Te_inr_castigos > 0 THEN 1 ELSE 0 END as Te_castigo,
--/* ***************************************************************************
--**             Deuda			**
--******************************************************************************
                    log10(Td_deuda_sf_com_avg3m+1)  as Td_deuda_sf_com_avg3m,
                    log10(Td_deuda_sf_hip_avg3m+1)  as Td_deuda_sf_hip_avg3m,
                    log10(Td_deuda_sf_cons_avg3m+1) as Td_deuda_sf_cons_avg3m,
--/* ***************************************************************************
--**             Inversiones			**
--******************************************************************************
                    log10(Td_inv_cdb_avg12m+1)    as Td_inv_cdb_avg12m,
                    log10(Td_inv_ffmm_avg12m+1)   as Td_inv_ffmm_avg12m,
                    log10(Td_inv_dap_avg12m+1)    as Td_inv_dap_avg12m,
                    log10(Te_inr_inv_derivados+1) as Te_inr_inv_derivados,
--/* ***************************************************************************
--**             Internacional			**
--******************************************************************************
                    log10(COALESCE(Te_inr_miami, 0)+1)    as Te_inr_miami,
                    log10(Td_monto_emi_inst_fin_odp+1)    as Td_monto_emi_inst_fin_odp,
                    log10(Td_compra_mx_12m+1)    as Td_compra_mx_12m,
                    log10(Td_volumen_mesa_12m+1)    as Td_volumen_mesa_12m,
--/* ***************************************************************************
--**             Riqueza			**
--******************************************************************************
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
--/* ***************************************************************************
--**             Envio de alto valor			**
--******************************************************************************
                    log10(Td_monto_lbtr_12m + Td_monto_odp_emi_12m + Te_monto_chq_cargo_12m + 1)  as Te_monto_emi_hnw,
--/* ***************************************************************************
--**             Principalidad en su utilización del día-día **
--******************************************************************************
                    Td_num_trx_td_12m + Td_num_trx_tc_12m  as Te_num_trj,
                    log10(Td_monto_trx_tc + Td_monto_trx_td + 1)  as Te_monto_trj,
                    log10(Td_monto_lbtr_12m + Td_monto_tef_12m + Td_monto_vvta_emi_12m + Td_monto_odp_emi_12m + Te_monto_chq_cargo_12m + Td_monto_vvta_emi_12m + 1)  as Te_monto_tef,
                    Td_num_tef_12m + Td_num_lbtr_12m + Td_num_vvta_emi_12m + Td_num_odp_emi_12m + Te_num_chq_cargo_12m + Td_num_vvta_emi_12m  as Te_num_tef,
                    Te_num_trnf_div_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_otr_emi_12m + Te_num_trnf_rem_emi_12m  as Te_num_transf,
                    log10(Te_monto_trnf_div_emi_12m + Te_monto_trnf_prv_emi_12m + Te_monto_trnf_pen_emi_12m + Te_monto_trnf_otr_emi_12m + Te_monto_trnf_rem_emi_12m + 1)  as Te_monto_transf,
                    CASE 
                      WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                    ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                    END  as Td_saldo_vista, 
--/* ***************************************************************************
--**             Interacciones con el banco **
--******************************************************************************
                    -- Interacciones
                    Td_n_inter_banquero / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_banquero,
                    Td_n_inter_cabecera / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_cabecera,
                    Td_n_inter_presencial / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_pres
                  from analytics_inversiones.t_pdlb_pca_bpr
                  WHERE tc_segmento is not null
                  """).toPandas()

##--/* ***************************************************************************
##--**             Transformando las variables			**
##--******************************************************************************
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio', 'Target_Interacciones', 'Target_Banquero']
preserved_df = df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = df.drop(columns=target_cols)
pandas_df.dropna(inplace = True)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

##--/* ***************************************************************************
##--**             PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

##--/* ***************************************************************************
##--**             GRAFICANDO EL GRAFICO AGREGADO POR COMPONENTE			**
##--******************************************************************************
from matplotlib import font_manager as fm
import seaborn as sns

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name())
fm.fontManager.ttflist.append(new_font)
fig.patch.set_facecolor('white') # cambiar el color del fondo de la figura

# Suma de los 3 y 6 primeros componentes
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}\nSuma 9 Componentes {2}\nSuma 12 Componentes {3}"
      .format(sum(pca.explained_variance_ratio_[:3]), 
              sum(pca.explained_variance_ratio_[:6]),
              sum(pca.explained_variance_ratio_[:9]),
              sum(pca.explained_variance_ratio_[:12])))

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

colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))

fig, axs = plt.subplots(2, 3, figsize=(23,12))
axs = axs.flatten()
for ax in axs:
    ax.set_facecolor('white')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 
    
for i, component in enumerate(pca.components_[:6]):
    # Se calculan los loadings (pesos) de cada variable en el componente
    loadings = pd.DataFrame(component, index=pandas_df.columns, columns=[f"Componente {i+1}"])
    loadings["Abs_component"] = np.abs(loadings[f"Componente {i+1}"])

    # Se ordenan los loadings de mayor a menor por valor absoluto
    sorted_loadings = loadings.sort_values(by="Abs_component", ascending=False)

    # Se seleccionan las 15 variables más relevantes
    top_15 = sorted_loadings[f"Componente {i+1}"].head(15)
    bars = axs[i].bar(range(15), top_15, color=colors[i])

    axs[i].set_xticks(np.arange(15))
    axs[i].set_xticklabels(list(top_15.index), rotation=90, fontsize=8)
    var_exp = pca.explained_variance_ratio_[i]*100
    axs[i].set_title(f"Componente Principal {i+1} - {var_exp:.2f}%", fontsize=14)
    axs[i].set_ylim(-0.9, 0.9)

    # Añadir porcentaje encima de cada barra
    for bar in bars:
        yval = bar.get_height()
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.8, round(yval*100), ha='center', va='bottom', fontsize=10)
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.9, round(var_exp*yval), ha='center', va='bottom', fontsize=10, color='r')
        
plt.tight_layout()  # Para ajustar automáticamente los parámetros de la subtrama
# Aumentar el espacio entre las filas de subgráficos
fig.subplots_adjust(hspace = 0.65)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Biplot

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import itertools

# Inserciones ya realizadas para el ejemplo a continuación

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data = principal_components[:, :2], columns = ["PC1", "PC2"])
combinations = list(itertools.combinations(range(4), 2))

top_features_per_component = {}

for i in range(pca.n_components_):
    sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending = False)
    top_features_per_component['PC'+str(i+1)] = sorted_loadings[:8]

fig, axs = plt.subplots(2, 2, figsize=(23, 17))  # Cambiar eso para una grilla 2x2

for idx, combo in enumerate(combinations):
    row = idx // 2
    col = idx % 2
    ax = axs[row, col]
    
    relevant_features = top_features_per_component['PC'+str(combo[0]+1)].index.union(top_features_per_component['PC'+str(combo[1]+1)].index)
    
    for feature in relevant_features:
        ax.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*2, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*2, color = 'r', alpha = 0.5)
        ax.text(pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*2, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*2, feature, color = 'b')

    ax.set_xlabel('PC' + str(combo[0]+1))
    ax.set_facecolor('white')
    ax.set_ylabel('PC' + str(combo[1]+1))
    ax.set_ylim(-0.9,0.9)
    ax.set_title(f'Gráfico de Componente Principal {combo[0]+1} vs Componente Principal {combo[1]+1}')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 

plt.tight_layout() # Esto es para garantizar que las gráficas no se superpongan
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #Iteración 2

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
import matplotlib.cm as cm

# Transforma tu DataFrame de Spark a Pandas
df = spark.sql("""select
                    -- Target
                    Td_cabecera                           as Target_Cabecera,
                    Tc_banquero                           as Target_Banquero,
                    CASE 
                    WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                    ELSE -1 * log10(ABS(Td_INR_12m))
                    END                   as Target_INR,
                    log10(Td_aum_bci+1)                     as Target_AUM,
                    Tc_segmento                             as Target_Segmento,
                    log10(Td_deuda_bci_avg3m+1)             as Target_Deuda,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio,
                    Td_n_inter                              as Target_Interacciones,
--/* ***************************************************************************
--**             Estructurales			**
--******************************************************************************
                    Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn,
                    (Te_relacionado_pn + Te_relacionado_pj) / (Td_n_pn + Td_n_pj) as Td_porc_rel, 
                    Td_n_pj,
                    
--/* ***************************************************************************
--**             productos financieros			**
--******************************************************************************
                    -- Transaccionales
                    CASE 
                        WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 
                    END  +
                    CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END  +
                    CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
                    CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
                    CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   +
                    CASE WHEN Td_n_tef > 0 THEN 1 ELSE 0 END   +
                    -- Inversiones
                    CASE WHEN Td_n_dap > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_cdb > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_ffmm > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_inv_derivados > 0 THEN 1 ELSE 0 END +
                    -- Dueda 
                    CASE WHEN Td_deuda_bci_cons_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_hip_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_com_avg3m > 0 THEN 1 ELSE 0 END +
                    -- Saldos 
                    CASE WHEN Td_n_saldo_ccx > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_saldo_vista > 0 THEN 1 ELSE 0 END +
                    -- Tarjetas
                    CASE WHEN Td_num_trx_td_12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_num_trx_tc_12m > 0 THEN 1 ELSE 0 END +
                    -- Internacional
                    CASE WHEN Td_monto_emi_inst_fin_odp > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_volumen_mesa_12m > 0 THEN 1 ELSE 0 END +
                    --Otros
                    CASE WHEN Te_inr_leas_fact > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_seguros > 0 THEN 1 ELSE 0 END
                    AS Td_n_prod_fin,
--/* ***************************************************************************
--**             INR			**
--******************************************************************************
                    CASE WHEN Te_inr_castigos > 0 THEN 1 ELSE 0 END as Te_castigo,
--/* ***************************************************************************
--**             Deuda			**
--******************************************************************************
                    log10(Td_deuda_sf_com_avg3m+1)  as Td_deuda_sf_com_avg3m,
                    log10(Td_deuda_sf_hip_avg3m+1)  as Td_deuda_sf_hip_avg3m,
                    log10(Td_deuda_sf_cons_avg3m+1) as Td_deuda_sf_cons_avg3m,
--/* ***************************************************************************
--**             Inversiones			**
--******************************************************************************
                    log10(Td_inv_cdb_avg12m+1)    as Td_inv_cdb_avg12m,
                    log10(Td_inv_ffmm_avg12m+1)   as Td_inv_ffmm_avg12m,
                    log10(Td_inv_dap_avg12m+1)    as Td_inv_dap_avg12m,
                    log10(Te_inr_inv_derivados+1) as Te_inr_inv_derivados,
--/* ***************************************************************************
--**             Internacional			**
--******************************************************************************
                    log10(COALESCE(Te_inr_miami, 0)+1)    as Te_inr_miami,
                    log10(Td_monto_emi_inst_fin_odp+1)    as Td_monto_emi_inst_fin_odp,
                    log10(Td_compra_mx_12m+1)    as Td_compra_mx_12m,
                    log10(Td_volumen_mesa_12m+1)    as Td_volumen_mesa_12m,
--/* ***************************************************************************
--**             Riqueza			**
--******************************************************************************
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
--/* ***************************************************************************
--**             Envio de alto valor			**
--******************************************************************************
                    log10(Td_monto_lbtr_12m + Td_monto_odp_emi_12m + Te_monto_chq_cargo_12m + 1)  as Te_monto_emi_hnw,
--/* ***************************************************************************
--**             Principalidad en su utilización del día-día **
--******************************************************************************
                     --Td_num_trx_td_12m + Td_num_trx_tc_12m  as Te_num_trj,
                    log10(Td_monto_trx_tc + Td_monto_trx_td + 1)  as Te_monto_trj,
                    log10(Td_monto_lbtr_12m + Td_monto_tef_12m + Td_monto_vvta_emi_12m + Td_monto_odp_emi_12m + Te_monto_chq_cargo_12m + Td_monto_vvta_emi_12m + 1)  as Te_monto_tef,
                    --Td_num_tef_12m + Td_num_lbtr_12m + Td_num_vvta_emi_12m + Td_num_odp_emi_12m + Te_num_chq_cargo_12m + Td_num_vvta_emi_12m  as Te_num_tef,
                    Te_num_trnf_div_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_otr_emi_12m + --Te_num_trnf_rem_emi_12m  as Te_num_transf,
                    log10(Te_monto_trnf_div_emi_12m + Te_monto_trnf_prv_emi_12m + Te_monto_trnf_pen_emi_12m + Te_monto_trnf_otr_emi_12m + Te_monto_trnf_rem_emi_12m + 1)  as Te_monto_transf,
                    CASE 
                      WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                    ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                    END  as Td_saldo_vista, 
--/* ***************************************************************************
--**             Interacciones con el banco **
--******************************************************************************
                    -- Interacciones
                    Td_n_inter_banquero / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_banquero,
                    Td_n_inter_cabecera / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_cabecera,
                    Td_n_inter_presencial / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_pres
                  from analytics_inversiones.t_pdlb_pca_bpr pca
                  WHERE tc_segmento is not null
                  """).toPandas()


##--/* ***************************************************************************
##--**             Transformando las variables			**
##--******************************************************************************
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio', 'Target_Interacciones', 'Target_Banquero']
preserved_df = df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = df.drop(columns=target_cols)
pandas_df.dropna(inplace = True)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC ## a. PCA: Segunda segmentación

# COMMAND ----------

##--/* ***************************************************************************
##--**             PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

##--/* ***************************************************************************
##--**             GRAFICANDO EL GRAFICO AGREGADO POR COMPONENTE			**
##--******************************************************************************
from matplotlib import font_manager as fm
import seaborn as sns

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name())
fm.fontManager.ttflist.append(new_font)
fig.patch.set_facecolor('white') # cambiar el color del fondo de la figura

# Suma de los 3 y 6 primeros componentes
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}\nSuma 9 Componentes {2}\nSuma 12 Componentes {3}"
      .format(sum(pca.explained_variance_ratio_[:3]), 
              sum(pca.explained_variance_ratio_[:6]),
              sum(pca.explained_variance_ratio_[:9]),
              sum(pca.explained_variance_ratio_[:12])))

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

colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))

fig, axs = plt.subplots(2, 3, figsize=(23,12))
axs = axs.flatten()
for ax in axs:
    ax.set_facecolor('white')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 
    
for i, component in enumerate(pca.components_[:6]):
    # Se calculan los loadings (pesos) de cada variable en el componente
    loadings = pd.DataFrame(component, index=pandas_df.columns, columns=[f"Componente {i+1}"])
    loadings["Abs_component"] = np.abs(loadings[f"Componente {i+1}"])

    # Se ordenan los loadings de mayor a menor por valor absoluto
    sorted_loadings = loadings.sort_values(by="Abs_component", ascending=False)

    # Se seleccionan las 15 variables más relevantes
    top_15 = sorted_loadings[f"Componente {i+1}"].head(15)
    bars = axs[i].bar(range(15), top_15, color=colors[i])

    axs[i].set_xticks(np.arange(15))
    axs[i].set_xticklabels(list(top_15.index), rotation=90, fontsize=8)
    var_exp = pca.explained_variance_ratio_[i]*100
    axs[i].set_title(f"Componente Principal {i+1} - {var_exp:.2f}%", fontsize=14)
    axs[i].set_ylim(-0.9, 0.9)

    # Añadir porcentaje encima de cada barra
    for bar in bars:
        yval = bar.get_height()
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.8, round(yval*100), ha='center', va='bottom', fontsize=10)
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.9, round(var_exp*yval), ha='center', va='bottom', fontsize=10, color='r')
        
plt.tight_layout()  # Para ajustar automáticamente los parámetros de la subtrama
# Aumentar el espacio entre las filas de subgráficos
fig.subplots_adjust(hspace = 0.65)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Biplot

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import itertools

# Inserciones ya realizadas para el ejemplo a continuación

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data = principal_components[:, :2], columns = ["PC1", "PC2"])
combinations = list(itertools.combinations(range(4), 2))

top_features_per_component = {}

for i in range(pca.n_components_):
    sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending = False)
    top_features_per_component['PC'+str(i+1)] = sorted_loadings[:8]

fig, axs = plt.subplots(2, 2, figsize=(23, 17))  # Cambiar eso para una grilla 2x2

for idx, combo in enumerate(combinations):
    row = idx // 2
    col = idx % 2
    ax = axs[row, col]
    
    relevant_features = top_features_per_component['PC'+str(combo[0]+1)].index.union(top_features_per_component['PC'+str(combo[1]+1)].index)
    
    for feature in relevant_features:
        ax.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*2, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*2, color = 'r', alpha = 0.5)
        ax.text(pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*2, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*2, feature, color = 'b')

    ax.set_xlabel('PC' + str(combo[0]+1))
    ax.set_facecolor('white')
    ax.set_ylabel('PC' + str(combo[1]+1))
    ax.set_ylim(-0.9,0.9)
    ax.set_title(f'Gráfico de Componente Principal {combo[0]+1} vs Componente Principal {combo[1]+1}')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 

plt.tight_layout() # Esto es para garantizar que las gráficas no se superpongan
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #Iteración 3

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
import matplotlib.cm as cm

# Transforma tu DataFrame de Spark a Pandas
df = spark.sql("""select
                    -- Target
                    Td_cabecera                           as Target_Cabecera,
                    Tc_banquero                           as Target_Banquero,
                    CASE 
                    WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                    ELSE -1 * log10(ABS(Td_INR_12m))
                    END                   as Target_INR,
                    log10(Td_aum_bci+1)                     as Target_AUM,
                    Tc_segmento                             as Target_Segmento,
                    log10(Td_deuda_bci_avg3m+1)             as Target_Deuda,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio,
                    Td_n_inter                              as Target_Interacciones,
--/* ***************************************************************************
--**             Estructurales			**
--******************************************************************************
                    Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn,
                    (Te_relacionado_pn + Te_relacionado_pj) / (Td_n_pn + Td_n_pj) as Td_porc_rel, 
                    --Td_n_pj,
                    
--/* ***************************************************************************
--**             productos financieros			**
--******************************************************************************
                    -- Transaccionales
                    CASE 
                        WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 
                    END  +
                    CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END  +
                    CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
                    CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
                    CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   +
                    CASE WHEN Td_n_tef > 0 THEN 1 ELSE 0 END   +
                    -- Inversiones
                    CASE WHEN Td_n_dap > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_cdb > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_ffmm > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_inv_derivados > 0 THEN 1 ELSE 0 END +
                    -- Dueda 
                    CASE WHEN Td_deuda_bci_cons_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_hip_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_com_avg3m > 0 THEN 1 ELSE 0 END +
                    -- Saldos 
                    CASE WHEN Td_n_saldo_ccx > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_saldo_vista > 0 THEN 1 ELSE 0 END +
                    -- Tarjetas
                    CASE WHEN Td_num_trx_td_12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_num_trx_tc_12m > 0 THEN 1 ELSE 0 END +
                    -- Internacional
                    CASE WHEN Td_monto_emi_inst_fin_odp > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_volumen_mesa_12m > 0 THEN 1 ELSE 0 END +
                    --Otros
                    CASE WHEN Te_inr_leas_fact > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_seguros > 0 THEN 1 ELSE 0 END
                    AS Td_n_prod_fin,
--/* ***************************************************************************
--**             INR			**
--******************************************************************************
                    CASE WHEN Te_inr_castigos > 0 THEN 1 ELSE 0 END as Te_castigo,
--/* ***************************************************************************
--**             Deuda			**
--******************************************************************************
                    --log10(pca.Td_deuda_sf_com_avg3m+1)  as Td_deuda_sf_com_avg3m,
                    log10(pca.Td_deuda_sf_hip_avg3m+1)  as Td_deuda_sf_hip_avg3m,
                    log10(Td_deuda_sf_cons_avg3m+ Td_deuda_sf_com_avg3m+1) as Td_deuda_sf_nochip_avg3m,
--/* ***************************************************************************
--**             Inversiones			**
--******************************************************************************
                    log10(pca.Td_aum_bci+1)    as Td_aum_bci,
                    --log10(pca.Td_inv_ffmm_avg12m+1)   as Td_inv_ffmm_avg12m,
                    --log10(pca.Td_inv_dap_avg12m+1)    as Td_inv_dap_avg12m,
--/* ***************************************************************************
--**             Internacional			**
--******************************************************************************
                    log10(COALESCE(Te_inr_miami, 0)+1)    as Te_inr_miami,
                    log10(Td_monto_emi_inst_fin_odp+1)    as Td_monto_emi_inst_fin_odp,
                    log10(Td_compra_mx_12m+1)    as Td_compra_mx_12m,
                    log10(Td_volumen_mesa_12m+1)    as Td_volumen_mesa_12m,
--/* ***************************************************************************
--**             Riqueza			**
--******************************************************************************
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
--/* ***************************************************************************
--**             Envio de alto valor			**
--******************************************************************************
                    log10(Td_monto_lbtr_12m + Td_monto_odp_emi_12m + Te_monto_chq_cargo_12m + 1)  as Te_monto_emi_hnw,
                    
--/* ***************************************************************************
--**             Principalidad en su utilización del día-día **
--******************************************************************************
                    log10(Td_monto_trx_tc + Td_monto_trx_td + 1)  as Te_monto_trj,
                    log10(Td_monto_lbtr_12m + Td_monto_tef_12m + Td_monto_vvta_emi_12m + Td_monto_odp_emi_12m + Te_monto_chq_cargo_12m + Td_monto_vvta_emi_12m + 1)  as Te_monto_tef,
                    log10(pca.Te_monto_trnf_div_emi_12m + pca.Te_monto_trnf_prv_emi_12m + pca.Te_monto_trnf_pen_emi_12m + pca.Te_monto_trnf_otr_emi_12m + pca.Te_monto_trnf_rem_emi_12m + 1)  as Te_monto_transf,
                    CASE 
                      WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                    ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                    END  as Td_saldo_vista, 
--/* ***************************************************************************
--**             Interacciones con el banco **
--******************************************************************************
                    -- Interacciones
                    --Td_n_inter_banquero / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_banquero,
                    Td_n_inter_cabecera / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_cabecera,
                    Td_n_inter_presencial / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_pres
                  from analytics_inversiones.t_pdlb_pca_bpr pca
                  WHERE tc_segmento is not null
                  """).toPandas()

##--/* ***************************************************************************
##--**             Transformando las variables			**
##--******************************************************************************
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio', 'Target_Interacciones', 'Target_Banquero']
preserved_df = df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = df.drop(columns=target_cols)
pandas_df.dropna(inplace = True)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC ## a. PCA:

# COMMAND ----------

##--/* ***************************************************************************
##--**             PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

##--/* ***************************************************************************
##--**             GRAFICANDO EL GRAFICO AGREGADO POR COMPONENTE			**
##--******************************************************************************
from matplotlib import font_manager as fm
import seaborn as sns

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name())
fm.fontManager.ttflist.append(new_font)
fig.patch.set_facecolor('white') # cambiar el color del fondo de la figura

# Suma de los 3 y 6 primeros componentes
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}\nSuma 9 Componentes {2}\nSuma 12 Componentes {3}"
      .format(sum(pca.explained_variance_ratio_[:3]), 
              sum(pca.explained_variance_ratio_[:6]),
              sum(pca.explained_variance_ratio_[:9]),
              sum(pca.explained_variance_ratio_[:12])))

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

colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))

fig, axs = plt.subplots(2, 3, figsize=(23,12))
axs = axs.flatten()
for ax in axs:
    ax.set_facecolor('white')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 
    
for i, component in enumerate(pca.components_[:6]):
    # Se calculan los loadings (pesos) de cada variable en el componente
    loadings = pd.DataFrame(component, index=pandas_df.columns, columns=[f"Componente {i+1}"])
    loadings["Abs_component"] = np.abs(loadings[f"Componente {i+1}"])

    # Se ordenan los loadings de mayor a menor por valor absoluto
    sorted_loadings = loadings.sort_values(by="Abs_component", ascending=False)

    # Se seleccionan las 15 variables más relevantes
    top_15 = sorted_loadings[f"Componente {i+1}"].head(15)
    bars = axs[i].bar(range(15), top_15, color=colors[i])

    axs[i].set_xticks(np.arange(15))
    axs[i].set_xticklabels(list(top_15.index), rotation=90, fontsize=8)
    var_exp = pca.explained_variance_ratio_[i]*100
    axs[i].set_title(f"Componente Principal {i+1} - {var_exp:.2f}%", fontsize=14)
    axs[i].set_ylim(-0.9, 0.9)

    # Añadir porcentaje encima de cada barra
    for bar in bars:
        yval = bar.get_height()
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.8, round(yval*100), ha='center', va='bottom', fontsize=10)
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.9, round(var_exp*yval), ha='center', va='bottom', fontsize=10, color='r')
        
plt.tight_layout()  # Para ajustar automáticamente los parámetros de la subtrama
# Aumentar el espacio entre las filas de subgráficos
fig.subplots_adjust(hspace = 0.65)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Biplot

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import itertools

# Inserciones ya realizadas para el ejemplo a continuación

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data = principal_components[:, :2], columns = ["PC1", "PC2"])
combinations = list(itertools.combinations(range(4), 2))

top_features_per_component = {}

for i in range(pca.n_components_):
    sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending = False)
    top_features_per_component['PC'+str(i+1)] = sorted_loadings[:8]

fig, axs = plt.subplots(2, 2, figsize=(23, 17))  # Cambiar eso para una grilla 2x2

for idx, combo in enumerate(combinations):
    row = idx // 2
    col = idx % 2
    ax = axs[row, col]
    
    relevant_features = top_features_per_component['PC'+str(combo[0]+1)].index.union(top_features_per_component['PC'+str(combo[1]+1)].index)
    
    for feature in relevant_features:
        ax.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*1, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*1, color = 'r', alpha = 0.5)
        ax.text(pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*1, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*1, feature, color = 'b')

    ax.set_xlabel('PC' + str(combo[0]+1))
    ax.set_facecolor('white')
    ax.set_ylabel('PC' + str(combo[1]+1))
    ax.set_ylim(-0.9,0.9)
    ax.set_title(f'Gráfico de Componente Principal {combo[0]+1} vs Componente Principal {combo[1]+1}')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 

plt.tight_layout() # Esto es para garantizar que las gráficas no se superpongan
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC #Iteración 4

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
import matplotlib.cm as cm

# Transforma tu DataFrame de Spark a Pandas
df = spark.sql("""select
                    -- Target
                    Td_cabecera                           as Target_Cabecera,
                    Tc_banquero                           as Target_Banquero,
                    CASE 
                    WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                    ELSE -1 * log10(ABS(Td_INR_12m))
                    END                   as Target_INR,
                    log10(Td_aum_bci+1)                     as Target_AUM,
                    Tc_segmento                             as Target_Segmento,
                    log10(Td_deuda_bci_avg3m+1)             as Target_Deuda,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio,
                    Td_n_inter                              as Target_Interacciones,
--/* ***************************************************************************
--**             Estructurales			**
--******************************************************************************
                    Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn,
                    (Te_relacionado_pn + Te_relacionado_pj) / (Td_n_pn + Td_n_pj) as Td_porc_rel, 
                    --Td_n_pj,
                    
--/* ***************************************************************************
--**             productos financieros			**
--******************************************************************************
                    -- Transaccionales
                    CASE 
                        WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 
                    END  +
                    CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END  +
                    CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
                    CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
                    CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   +
                    CASE WHEN Td_n_tef > 0 THEN 1 ELSE 0 END   +
                    -- Inversiones
                    CASE WHEN Td_n_dap > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_cdb > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_ffmm > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_inv_derivados > 0 THEN 1 ELSE 0 END +
                    -- Dueda 
                    CASE WHEN Td_deuda_bci_cons_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_hip_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_com_avg3m > 0 THEN 1 ELSE 0 END +
                    -- Saldos 
                    CASE WHEN Td_n_saldo_ccx > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_saldo_vista > 0 THEN 1 ELSE 0 END +
                    -- Tarjetas
                    CASE WHEN Td_num_trx_td_12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_num_trx_tc_12m > 0 THEN 1 ELSE 0 END +
                    -- Internacional
                    CASE WHEN Td_monto_emi_inst_fin_odp > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_volumen_mesa_12m > 0 THEN 1 ELSE 0 END +
                    --Otros
                    CASE WHEN Te_inr_leas_fact > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_seguros > 0 THEN 1 ELSE 0 END
                    AS Td_n_prod_fin,
--/* ***************************************************************************
--**             INR			**
--******************************************************************************
--                    CASE WHEN Te_inr_castigos > 0 THEN 1 ELSE 0 END as Te_castigo,
--/* ***************************************************************************
--**             Deuda			**
--******************************************************************************
                    --log10(pca.Td_deuda_sf_com_avg3m+1)  as Td_deuda_sf_com_avg3m,
                    log10(pca.Td_deuda_sf_hip_avg3m+1)  as Td_deuda_sf_hip_avg3m,
                    log10(Td_deuda_sf_cons_avg3m+ Td_deuda_sf_com_avg3m+1) as Td_deuda_sf_nochip_avg3m,
--/* ***************************************************************************
--**             Inversiones			**
--******************************************************************************
                    log10(pca.Td_aum_bci+1)    as Td_aum_bci,
                    --log10(pca.Td_inv_ffmm_avg12m+1)   as Td_inv_ffmm_avg12m,
                    --log10(pca.Td_inv_dap_avg12m+1)    as Td_inv_dap_avg12m,
--/* ***************************************************************************
--**             Internacional			**
--******************************************************************************
                    --log10(COALESCE(pca.Te_inr_miami, 0)+1)    as Te_inr_miami,
                    --log10(pca.Td_monto_emi_inst_fin_odp+1)    as Td_monto_emi_inst_fin_odp,
                    --log10(pca.Td_compra_mx_12m+1)    as Td_compra_mx_12m,
                    log10(pca.Td_volumen_mesa_12m+1)    as Td_volumen_mesa_12m,
--/* ***************************************************************************
--**             Riqueza **
--******************************************************************************
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
                    
--/* ***************************************************************************
--**             Principalidad en su utilización del día-día **
--******************************************************************************
                    log10((Td_monto_trx_tc + Td_monto_trx_td +1) )  as Te_monto_trj_avg,
                    log10((pca.Td_monto_lbtr_12m + pca.Td_monto_tef_12m + pca.Td_monto_vvta_emi_12m + pca.Td_monto_odp_emi_12m + pca.Te_monto_chq_cargo_12m + pca.Td_monto_vvta_emi_12m +1) ) as Te_monto_tef_avg,
--                    log10(pca.Te_num_trnf_div_emi_12m + pca.Te_num_trnf_prv_emi_12m + pca.Te_num_trnf_pen_emi_12m + pca.Te_num_trnf_otr_emi_12m + pca.Te_num_trnf_rem_emi_12m + 1)  as Te_num_transf,
                    (CASE WHEN pca.Te_monto_trnf_div_emi_12m > 0 THEN 1 ELSE 0 END
                    + CASE WHEN pca.Te_monto_trnf_prv_emi_12m > 0 THEN 1 ELSE 0 END
                    + CASE WHEN pca.Te_monto_trnf_pen_emi_12m > 0 THEN 1 ELSE 0 END
                    + CASE WHEN pca.Te_monto_trnf_otr_emi_12m > 0 THEN 1 ELSE 0 END
                    + CASE WHEN pca.Te_monto_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 END)  as Te_n_transf,
                    CASE 
                      WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                    ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                    END  as Td_saldo_vista, 
--/* ***************************************************************************
--**             Interacciones con el banco **
--******************************************************************************
                    -- Interacciones
                    --Td_n_inter_banquero / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_banquero,
                    Td_n_inter_cabecera / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_cabecera,
                    Td_n_inter_presencial / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_pres
                  from analytics_inversiones.t_pdlb_pca_bpr pca
                  WHERE tc_segmento is not null
                  """).toPandas()

##--/* ***************************************************************************
##--**             Transformando las variables			**
##--******************************************************************************
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio', 'Target_Interacciones', 'Target_Banquero']
preserved_df = df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = df.drop(columns=target_cols)
pandas_df.dropna(inplace = True)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC ## a. PCA

# COMMAND ----------

##--/* ***************************************************************************
##--**             PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

##--/* ***************************************************************************
##--**             GRAFICANDO EL GRAFICO AGREGADO POR COMPONENTE			**
##--******************************************************************************

# Suma de los 3 y 6 primeros componentes
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}\nSuma 9 Componentes {2}\nSuma 12 Componentes {3}"
      .format(sum(pca.explained_variance_ratio_[:3]), 
              sum(pca.explained_variance_ratio_[:6]),
              sum(pca.explained_variance_ratio_[:9]),
              sum(pca.explained_variance_ratio_[:12])))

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
plt.ylim(0, 0.4)
plt.show()

##--/* ***************************************************************************
##--**             GRAFICO POR COMPONENTE			**
##--******************************************************************************

colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))
fig, axs = plt.subplots(2, 3, figsize=(23,12))

# Aplanamos el objeto axs para facilitar su manejo
axs = axs.flatten()
for i, component in enumerate(pca.components_[:6]):
    bars = axs[i].bar(range(len(component)), component, color=colors[i])
    axs[i].set_xticks(np.arange(len(component)))
    axs[i].set_xticklabels(list(pandas_df.columns[:len(component)]), rotation=90, fontsize=8)
    var_exp = pca.explained_variance_ratio_[i]*100
    axs[i].set_title(f"Componente Principal {i+1} - {var_exp:.2f}%", fontsize=10)
    axs[i].set_ylim(-0.9, 0.9)

    # Añadir porcentaje encima de cada barra
    for bar in bars:
        yval = bar.get_height()
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.8, round(yval*100), ha='center', va='bottom', fontsize=8)
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.9, round(var_exp*yval), ha='center', va='bottom', fontsize=8, color='r')

plt.tight_layout() # Para ajustar automáticamente los parámetros de la subtrama
# Aumentar el espacio entre las filas de subgráficos
fig.subplots_adjust(hspace = 0.65)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Biplot

# COMMAND ----------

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

# MAGIC %md
# MAGIC #Iteración 5

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
import matplotlib.cm as cm

# Transforma tu DataFrame de Spark a Pandas
df = spark.sql("""select
                    -- Target
                    Td_cabecera                           as Target_Cabecera,
                    Tc_banquero                           as Target_Banquero,
                    CASE 
                    WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                    ELSE -1 * log10(ABS(Td_INR_12m))
                    END                   as Target_INR,
                    log10(Td_aum_bci+1)                     as Target_AUM,
                    Tc_segmento                             as Target_Segmento,
                    log10(Td_deuda_bci_avg3m+1)             as Target_Deuda,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio,
                    Td_n_inter                              as Target_Interacciones,
--/* ***************************************************************************
--**             Estructurales			**
--******************************************************************************
                    Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn,
                    (Te_relacionado_pn + Te_relacionado_pj) / (Td_n_pn + Td_n_pj) as Td_porc_rel, 
                    Td_n_pj + Td_n_pn,
                    
--/* ***************************************************************************
--**             productos financieros			**
--******************************************************************************
                    -- Transaccionales
                    CASE 
                        WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 
                    END  +
                    CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END  +
                    CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
                    CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
                    CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   +
                    CASE WHEN Td_n_tef > 0 THEN 1 ELSE 0 END   +
                    -- Inversiones
                    CASE WHEN Td_n_dap > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_cdb > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_ffmm > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_inv_derivados > 0 THEN 1 ELSE 0 END +
                    -- Dueda 
                    CASE WHEN Td_deuda_bci_cons_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_hip_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_com_avg3m > 0 THEN 1 ELSE 0 END +
                    -- Saldos 
                    CASE WHEN Td_n_saldo_ccx > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_saldo_vista > 0 THEN 1 ELSE 0 END +
                    -- Tarjetas
                    CASE WHEN Td_num_trx_td_12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_num_trx_tc_12m > 0 THEN 1 ELSE 0 END +
                    -- Internacional
                    CASE WHEN Td_monto_emi_inst_fin_odp > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_volumen_mesa_12m > 0 THEN 1 ELSE 0 END +
                    --Otros
                    CASE WHEN Te_inr_leas_fact > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_seguros > 0 THEN 1 ELSE 0 END
                    AS Td_n_prod_fin,
--/* ***************************************************************************
--**             INR			**
--******************************************************************************
--                    CASE WHEN Te_inr_castigos > 0 THEN 1 ELSE 0 END as Te_castigo,
--/* ***************************************************************************
--**             Deuda			**
--******************************************************************************
                    --log10(pca.Td_deuda_sf_com_avg3m+1)  as Td_deuda_sf_com_avg3m,
                    log10(pca.Td_deuda_sf_hip_avg3m+1)  as Td_deuda_sf_hip_avg3m,
                    log10(Td_deuda_sf_cons_avg3m+ Td_deuda_sf_com_avg3m+1) as Td_deuda_sf_nochip_avg3m,
--/* ***************************************************************************
--**             Inversiones			**
--******************************************************************************
                    --log10(pca.Td_aum_bci+1)    as Td_aum_bci,
                    --log10(pca.Td_inv_ffmm_avg12m+1)   as Td_inv_ffmm_avg12m,
                    --log10(pca.Td_inv_dap_avg12m+1)    as Td_inv_dap_avg12m,
                    /*CASE WHEN pca.Td_inv_dap_avg12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN pca.Td_inv_ffmm_avg12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN pca.Td_inv_cdb_avg12m > 0 THEN 1 ELSE 0 END  as Te_n_inv,*/
--/* ***************************************************************************
--**             Internacional			**
--******************************************************************************
                    --log10(COALESCE(pca.Te_inr_miami, 0)+1)    as Te_inr_miami,
                    --log10(pca.Td_monto_emi_inst_fin_odp+1)    as Td_monto_emi_inst_fin_odp,
                    --log10(pca.Td_compra_mx_12m+1)    as Td_compra_mx_12m,
                    log10(pca.Td_volumen_mesa_12m+1)    as Td_volumen_mesa_12m,
--/* ***************************************************************************
--**             Riqueza **
--******************************************************************************
                    --log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global,
                    log10(Td_bbrr_avg3m + Td_veh_avg_3m + pca.Td_aum_bci+ 1) as Te_patrimonio,
--/* ***************************************************************************
--**             Principalidad en su utilización del día-día **
--******************************************************************************
--                    log10((Td_monto_trx_tc + Td_monto_trx_td +1) )  as Te_monto_trj_avg,
                    log10((pca.Td_monto_lbtr_12m + pca.Td_monto_tef_12m + pca.Td_monto_vvta_emi_12m + pca.Td_monto_odp_emi_12m + pca.Te_monto_chq_cargo_12m + pca.Td_monto_vvta_emi_12m +Td_monto_trx_tc + Td_monto_trx_td +1) ) as Te_monto_tef_tarjeta_avg,
--                    log10(pca.Te_num_trnf_div_emi_12m + pca.Te_num_trnf_prv_emi_12m + pca.Te_num_trnf_pen_emi_12m + pca.Te_num_trnf_otr_emi_12m + pca.Te_num_trnf_rem_emi_12m + 1)  as Te_num_transf,
                    log10(pca.Te_monto_trnf_div_emi_12m + pca.Te_monto_trnf_prv_emi_12m + pca.Te_monto_trnf_pen_emi_12m + pca.Te_monto_trnf_otr_emi_12m + pca.Te_monto_trnf_rem_emi_12m + 1)  as Te_monto_transf,
                    CASE 
                      WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                    ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                    END  as Td_saldo_vista, 
--/* ***************************************************************************
--**             Interacciones con el banco **
--******************************************************************************
                    -- Interacciones
                    --Td_n_inter_banquero / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_banquero,
                    Td_n_inter_cabecera / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_cabecera,
                    Td_n_inter_presencial / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_pres
                    --(pca.Td_n_inter_remotas + pca.Td_n_inter_presencial) as Td_n_inter
                  from analytics_inversiones.t_pdlb_pca_bpr pca
                  WHERE tc_segmento is not null
                  """).toPandas()

##--/* ***************************************************************************
##--**             Transformando las variables			**
##--******************************************************************************
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio', 'Target_Interacciones', 'Target_Banquero']
preserved_df = df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = df.drop(columns=target_cols)
pandas_df.dropna(inplace = True)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC ## a. PCA

# COMMAND ----------

##--/* ***************************************************************************
##--**             PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

##--/* ***************************************************************************
##--**             GRAFICANDO EL GRAFICO AGREGADO POR COMPONENTE			**
##--******************************************************************************

# Suma de los 3 y 6 primeros componentes
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}\nSuma 9 Componentes {2}\nSuma 12 Componentes {3}"
      .format(sum(pca.explained_variance_ratio_[:3]), 
              sum(pca.explained_variance_ratio_[:6]),
              sum(pca.explained_variance_ratio_[:9]),
              sum(pca.explained_variance_ratio_[:12])))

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
plt.ylim(0, 0.4)
plt.show()

##--/* ***************************************************************************
##--**             GRAFICO POR COMPONENTE			**
##--******************************************************************************

colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))
fig, axs = plt.subplots(2, 3, figsize=(23,12))

# Aplanamos el objeto axs para facilitar su manejo
axs = axs.flatten()
for i, component in enumerate(pca.components_[:6]):
    bars = axs[i].bar(range(len(component)), component, color=colors[i])
    axs[i].set_xticks(np.arange(len(component)))
    axs[i].set_xticklabels(list(pandas_df.columns[:len(component)]), rotation=90, fontsize=8)
    var_exp = pca.explained_variance_ratio_[i]*100
    axs[i].set_title(f"Componente Principal {i+1} - {var_exp:.2f}%", fontsize=10)
    axs[i].set_ylim(-0.9, 0.9)

    # Añadir porcentaje encima de cada barra
    for bar in bars:
        yval = bar.get_height()
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.8, round(yval*100), ha='center', va='bottom', fontsize=8)
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.9, round(var_exp*yval), ha='center', va='bottom', fontsize=8, color='r')

plt.tight_layout() # Para ajustar automáticamente los parámetros de la subtrama
# Aumentar el espacio entre las filas de subgráficos
fig.subplots_adjust(hspace = 0.65)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Biplot

# COMMAND ----------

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

# MAGIC %md
# MAGIC #Iteración 6

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
import matplotlib.cm as cm

# Transforma tu DataFrame de Spark a Pandas
df = spark.sql("""select
                    -- Target
                    Td_cabecera                           as Target_Cabecera
                    ,Tc_banquero                           as Target_Banquero
                    ,CASE 
                    WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                    ELSE -1 * log10(ABS(Td_INR_12m))
                    END                   as Target_INR
                    ,log10(Td_aum_bci+1)                     as Target_AUM
                    ,Tc_segmento                             as Target_Segmento
                    ,log10(Td_deuda_bci_avg3m+1)             as Target_Deuda -- en miles
                    ,log10(Td_bbrr_avg3m + Td_veh_avg_3m+1)  as Target_Patrimonio -- en millones
                    ,Td_n_inter                              as Target_Interacciones
--/* ***************************************************************************
--**             Estructurales			**
--******************************************************************************
                    ,Td_n_pn / (Td_n_pn + Td_n_pj) as Td_porc_pn
                    ,(Te_relacionado_pn + Te_relacionado_pj) / (Td_n_pn + Td_n_pj) as Td_porc_rel
                    ,Td_n_pj + Td_n_pn as Te_n_hh
                    
--/* ***************************************************************************
--**             productos financieros			**
--******************************************************************************
                    -- Transaccionales
                    ,CASE 
                        WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 
                    END  +
                    CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END  +
                    CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
                    CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
                    CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   +
                    CASE WHEN Td_n_tef > 0 THEN 1 ELSE 0 END   +
                    -- Inversiones
                    CASE WHEN Td_n_dap > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_cdb > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_ffmm > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_inv_derivados > 0 THEN 1 ELSE 0 END +
                    -- Dueda 
                    CASE WHEN Td_deuda_bci_cons_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_hip_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_deuda_bci_com_avg3m > 0 THEN 1 ELSE 0 END +
                    -- Saldos 
                    CASE WHEN Td_n_saldo_ccx > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_n_saldo_vista > 0 THEN 1 ELSE 0 END +
                    -- Tarjetas
                    CASE WHEN Td_num_trx_td_12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_num_trx_tc_12m > 0 THEN 1 ELSE 0 END +
                    -- Internacional
                    CASE WHEN Td_monto_emi_inst_fin_odp > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Td_volumen_mesa_12m > 0 THEN 1 ELSE 0 END +
                    --Otros
                    CASE WHEN Te_inr_leas_fact > 0 THEN 1 ELSE 0 END +
                    CASE WHEN Te_inr_seguros > 0 THEN 1 ELSE 0 END
                    AS Td_n_prod_fin
--/* ***************************************************************************
--**             INR			**
--******************************************************************************
                    --,CASE WHEN Td_INR_12m > 0 THEN 1 ELSE 0 END as Te_inr_positivo
--/* ***************************************************************************
--**             Deuda			**
--******************************************************************************
                    --,log10(pca.Td_deuda_sf_com_avg3m+1)  as Td_deuda_sf_com_avg3m
                    ,log10(pca.Td_deuda_sf_avg3m*1000+1)  as Td_deuda_sf_avg3m
                    ,pca.Td_deuda_bci_avg3m / (pca.Td_deuda_sf_avg3m + 1) as Td_porc_sow
                    /*,CASE WHEN pca.Td_deuda_sf_com_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN pca.Td_deuda_sf_hip_avg3m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN pca.Td_deuda_sf_cons_avg3m > 0 THEN 1 ELSE 0 END  as Te_n_deuda*/
                    --,log10(Td_deuda_sf_cons_avg3m+ Td_deuda_sf_com_avg3m+1) as Td_deuda_sf_nochip_avg3m
--/* ***************************************************************************
--**             Inversiones			**
--******************************************************************************
                    ,log10(pca.Td_aum_bci*850+1)    as Td_aum_bci
                    --,log10(pca.Td_inv_ffmm_avg12m+1)   as Td_inv_ffmm_avg12m
                    --,log10(pca.Td_inv_dap_avg12m+1)    as Td_inv_dap_avg12m
                    ,CASE WHEN pca.Td_inv_dap_avg12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN pca.Td_inv_ffmm_avg12m > 0 THEN 1 ELSE 0 END +
                    CASE WHEN pca.Td_inv_cdb_avg12m > 0 THEN 1 ELSE 0 END + 
                    case when pca.Te_inr_inv_derivados > 0 THEN 1 ELSE 0 END as Te_n_inv
--/* ***************************************************************************
--**             Internacional			**
--******************************************************************************
                    --,log10(COALESCE(pca.Te_inr_miami, 0)+1)    as Te_inr_miami
                    --,log10(pca.Td_monto_emi_inst_fin_odp+1)    as Td_monto_emi_inst_fin_odp
                    --,log10(pca.Td_compra_mx_12m+1)    as Td_compra_mx_12m
                    ,log10(pca.Td_volumen_mesa_12m+1)    as Td_volumen_mesa_12m
--/* ***************************************************************************
--**             Riqueza **
--******************************************************************************
                    --,log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1)      as Te_patr_global
                    ,log10(Td_bbrr_avg3m + Td_veh_avg_3m+ 1) as Te_patrimonio
--/* ***************************************************************************
--**             Principalidad en su utilización del día-día **
--******************************************************************************
                    ,log10((Td_monto_trx_tc + Td_monto_trx_td+  pca.Td_monto_tef_12m + pca.Td_monto_lbtr_12m + pca.Te_monto_chq_cargo_12m + pca.Td_monto_odp_emi_12m + pca.Te_monto_chq_cargo_12m + pca.Td_monto_vvta_emi_12m + pca.Te_monto_trnf_div_emi_12m + pca.Te_monto_trnf_prv_emi_12m + pca.Te_monto_trnf_pen_emi_12m + pca.Te_monto_trnf_otr_emi_12m + pca.Te_monto_trnf_rem_emi_12m + 
                    1) ) as Te_monto_prod_trx_emi_12m_avg
                    /*,log10((pca.Td_monto_odp_rec_12m + pca.Te_monto_chq_cargo_12m + pca.Td_monto_vvta_rec_12m + 
                    pca.Te_monto_trnf_div_rec_12m + pca.Te_monto_trnf_prv_rec_12m + pca.Te_monto_trnf_pen_rec_12m + pca.Te_monto_trnf_otr_rec_12m + pca.Te_monto_trnf_rem_rec_12m + 
                    1) ) as Te_monto_prod_trx_rec_12m_avg*/
--                    log10(pca.Te_num_trnf_div_emi_12m + pca.Te_num_trnf_prv_emi_12m + pca.Te_num_trnf_pen_emi_12m + pca.Te_num_trnf_otr_emi_12m + pca.Te_num_trnf_rem_emi_12m + 1)  as Te_num_transf,
                    --,case when log10(abs(pca.Te_monto_trnf_div_emi_12m + pca.Te_monto_trnf_prv_emi_12m + pca.Te_monto_trnf_pen_emi_12m + pca.Te_monto_trnf_otr_emi_12m + pca.Te_monto_trnf_rem_emi_12m + 1)) > 0 then 1 else 0 end  as Te_monto_transf
                    ,CASE 
                      WHEN Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1 > 0 THEN log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1))
                    ELSE log10(ABS(Td_saldo_mn_avg3m + 850 * COALESCE(Td_saldo_mx_avg3m, 0) + 1)) * -1 
                    END  as Td_saldo_vista
--/* ***************************************************************************
--**             Interacciones con el banco **
--******************************************************************************
                    -- Interacciones
                    --,Td_n_inter_banquero / (Tdin_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_banquero
                    --,Td_n_inter_cabecera / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_cabecera
                    --,Td_n_inter_presencial / (Td_n_inter_banquero + Td_n_inter_consejero + 1) as Td_porc_int_pres
                    ,(pca.Td_n_inter_remotas + pca.Td_n_inter_presencial) as Td_n_inter
                  from analytics_inversiones.t_pdlb_pca_bpr pca
                  WHERE tc_segmento is not null
                  """).toPandas()

##--/* ***************************************************************************
##--**             Transformando las variables			**
##--******************************************************************************
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio', 'Target_Interacciones', 'Target_Banquero']
preserved_df = df[target_cols]

# Retira `Td_cabecera` y `Td_INR_12m` del DataFrame antes de realizar PCA
pandas_df = df.drop(columns=target_cols)
pandas_df.dropna(inplace = True)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(pandas_df)

# Verificar que no hayan nulos
null_counts = df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. PCA

# COMMAND ----------

##--/* ***************************************************************************
##--**             PCA			**
##--******************************************************************************

# Realiza PCA con n componentes
pca = PCA(n_components=10)
principal_components = pca.fit_transform(pandas_df_scaled)

##--/* ***************************************************************************
##--**             GRAFICANDO EL GRAFICO AGREGADO POR COMPONENTE			**
##--******************************************************************************

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name())
fm.fontManager.ttflist.append(new_font)
fig.patch.set_facecolor('white') # cambiar el color del fondo de la figura

# Suma de los 3 y 6 primeros componentes
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}\nSuma 9 Componentes {2}\nSuma 12 Componentes {3}"
      .format(sum(pca.explained_variance_ratio_[:3]), 
              sum(pca.explained_variance_ratio_[:6]),
              sum(pca.explained_variance_ratio_[:9]),
              sum(pca.explained_variance_ratio_[:12])))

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
plt.ylim(0, 0.4)
plt.show()

##--/* ***************************************************************************
##--**             GRAFICO POR COMPONENTE			**
##--******************************************************************************

colors = cm.rainbow(np.linspace(0, 1, len(pca.components_)))
fig, axs = plt.subplots(2, 3, figsize=(23,12))
axs = axs.flatten()
for ax in axs:
    ax.set_facecolor('white')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 

# Aplanamos el objeto axs para facilitar su manejo
axs = axs.flatten()
for i, component in enumerate(pca.components_[:6]):
    bars = axs[i].bar(range(len(component)), component, color=colors[i])
    axs[i].set_xticks(np.arange(len(component)))
    axs[i].set_xticklabels(list(pandas_df.columns[:len(component)]), rotation=90, fontsize=10)
    var_exp = pca.explained_variance_ratio_[i]*100
    axs[i].set_title(f"Componente Principal {i+1} - {var_exp:.2f}%", fontsize=16)
    axs[i].set_ylim(-0.9, 0.9)

    # Añadir porcentaje encima de cada barra
    for bar in bars:
        yval = bar.get_height()
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.8, round(yval*100), ha='center', va='bottom', fontsize=12)
        axs[i].text(bar.get_x() + bar.get_width()/2, -0.9, round(var_exp*yval), ha='center', va='bottom', fontsize=12, color='r')

plt.tight_layout() # Para ajustar automáticamente los parámetros de la subtrama
# Aumentar el espacio entre las filas de subgráficos
fig.subplots_adjust(hspace = 0.65)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Biplot

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import itertools

# Inserciones ya realizadas para el ejemplo a continuación

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)
principal_df = pd.DataFrame(data = principal_components[:, :2], columns = ["PC1", "PC2"])
combinations = list(itertools.combinations(range(4), 2))

top_features_per_component = {}

for i in range(pca.n_components_):
    sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending = False)
    top_features_per_component['PC'+str(i+1)] = sorted_loadings[:8]

fig, axs = plt.subplots(2, 2, figsize=(23, 17))  # Cambiar eso para una grilla 2x2

for idx, combo in enumerate(combinations):
    row = idx // 2
    col = idx % 2
    ax = axs[row, col]
    
    relevant_features = top_features_per_component['PC'+str(combo[0]+1)].index.union(top_features_per_component['PC'+str(combo[1]+1)].index)
    
    for feature in relevant_features:
        ax.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*1, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*1, color = 'r', alpha = 0.5)
        ax.text(pca_loadings.loc[feature, 'PC'+str(combo[0]+1)]*1, pca_loadings.loc[feature, 'PC'+str(combo[1]+1)]*1, feature, color = 'b')

    ax.set_xlabel('PC' + str(combo[0]+1))
    ax.set_facecolor('white')
    ax.set_ylabel('PC' + str(combo[1]+1))
    ax.set_ylim(-0.9,0.9)
    ax.set_title(f'Gráfico de Componente Principal {combo[0]+1} vs Componente Principal {combo[1]+1}')
    for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
        spine.set_visible(True)
        spine.set_color('black') 

plt.tight_layout() # Esto es para garantizar que las gráficas no se superpongan
plt.show()

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Cambiar el tamaño de letra de todas las gráficas
plt.rcParams.update({'font.size': 20})

pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=pandas_df.columns)

# Extraer las caractrísticas más importantes para PC2 y PC3
sorted_loadings_PC2 = pca_loadings.iloc[:, 1].apply(np.abs).sort_values(ascending = False)
sorted_loadings_PC3 = pca_loadings.iloc[:, 2].apply(np.abs).sort_values(ascending = False)
top_features_PC2 = sorted_loadings_PC2[:8]
top_features_PC3 = sorted_loadings_PC3[:8]
relevant_features = top_features_PC2.index.union(top_features_PC3.index)

fig, ax = plt.subplots(figsize=(12, 9))

for feature in relevant_features:
    ax.arrow(0, 0, pca_loadings.loc[feature, 'PC3']*1, pca_loadings.loc[feature, 'PC2']*1, color = 'r', alpha = 0.5)
    ax.text(pca_loadings.loc[feature, 'PC3']*1, pca_loadings.loc[feature, 'PC2']*1, feature, color = 'b')

ax.set_xlabel('PC3', fontsize = 20)
ax.set_ylabel('PC2', fontsize = 20)
ax.set_facecolor('white')
ax.set_ylim(-0.9,0.9)
ax.set_title('Gráfico de Componente Principal PC3 vs Componente Principal PC2', fontsize = 20)
for spine in ax.spines.values():  # poner un cuadro alrededor de cada subgráfico
    spine.set_visible(True)
    spine.set_color('black') 

plt.tight_layout() # Esto es para garantizar que las gráficas no se superpongan
plt.show()