# Databricks notebook source
# MAGIC %md
# MAGIC #I) Funcion

# COMMAND ----------

from matplotlib import font_manager as fm
import seaborn as sns

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name())
fm.fontManager.ttflist.append(new_font)

# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Todas las Target

# COMMAND ----------

import seaborn as sns
import matplotlib.pyplot as plt
import itertools
import numpy as np
import pandas as pd

def plot_biplot(final_df, pca_loadings, principal_components, pca, millonarios, pobres, extraños, target_cols,
                principal_cols, n_components):
    # Crear diccionarios para almacenar las diez mejores características y sus loadings para cada componente
    top_features_per_component = {
      'PC'+str(i + 1): pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending=False)[:5]
      for i in range(n_components)
    }
    plt.rc('font', size=14)          # Controla el tamaño de letra predeterminado
    plt.rc('axes', titlesize=20)     # Tamaño de letra del título del eje
    plt.rc('axes', labelsize=20)    # Tamaño de letra de las etiquetas del eje
    plt.rc('xtick', labelsize=20)    # Tamaño de letra de las marcas del eje x
    plt.rc('ytick', labelsize=20)    # Tamaño de letra de las marcas del eje y
    plt.rc('figure', titlesize=20)  # Tamaño de letra del título de la figura

    for target in target_cols:
        # Cambiamos el rango del bucle, ahora pasa por todos los componentes principales
        for i, j in itertools.combinations(range(n_components), 2):
            fig = plt.figure(figsize=(10, 10))
            fig.patch.set_facecolor('white') 

            sns.scatterplot(data=final_df, x=principal_cols[i], y=principal_cols[j], hue=target)

            # Resaltar los valores específicos en azul
            mask_millonarios = np.isin(final_df['Target_Cabecera'], millonarios)
            sns.scatterplot(data=final_df[mask_millonarios], x=principal_cols[i], y=principal_cols[j], color='blue')

            # Resaltar los valores específicos en roojos
            mask_pobres = np.isin(final_df['Target_Cabecera'], pobres)
            sns.scatterplot(data=final_df[mask_pobres], x=principal_cols[i], y=principal_cols[j], color='red')

            # Resaltar los valores específicos en verde
            mask_extraños = np.isin(final_df['Target_Cabecera'], extraños)
            sns.scatterplot(data=final_df[mask_extraños], x=principal_cols[i], y=principal_cols[j], color='green')

            # # Agregamos las flechas solo para las características relevantes
            all_relevant_features = top_features_per_component['PC'+str(i+1)].index.union(top_features_per_component['PC'+str(j+1)].index)
            for feature in all_relevant_features:
                plt.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(i+1)]*3, pca_loadings.loc[feature, 'PC'+str(j+1)]*3, color='b', alpha=0.5)
                plt.text(pca_loadings.loc[feature, 'PC'+str(i+1)]*3.15, pca_loadings.loc[feature, 'PC'+str(j+1)]*3.15, feature, color='b')

            # Configura los títulos y límites
            plt.title("Biplot PC{0} vs PC{1} para {2}".format(i+1, j+1, target))
            plt.xlabel("PC{0}".format(i+1))
            plt.ylabel("PC{0}".format(j+1))
            #plt.xlim([-4, 4])  # Ajustar de acuerdo a tus necesidades
            #plt.ylim([-4, 4])  # Ajustar de acuerdo a tus necesidades
            fig.patch.set_facecolor('white') 
            plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Por segmento

# COMMAND ----------

import seaborn as sns
import matplotlib.pyplot as plt
import itertools
import numpy as np
import pandas as pd

def plot_biplot_segmento(final_df, pca_loadings, principal_components, pca, millonarios, extraños, principal_cols, n_components):
    # Crear diccionarios para almacenar las diez mejores características y sus loadings para cada componente
    top_features_per_component = {}
    colores = {'DIRECTO UPPER': 'k', 'DIRECTO CORE': 'y', 'MFO':'r', 'SFO': 'g', 'Sin Segmento': 'c', 'AFLUENTE':'m'}
    for i in range(n_components):
        # Ordenamos los loadings de cada componente en orden descendente por valor absoluto
        sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending=False)

        # Guardamos las diez mejores características y sus loadings
        top_features_per_component['PC' + str(i + 1)] = sorted_loadings[:7]

    for segmento in final_df['Target_Segmento'].unique():
        for i in [0, 2]: # index 0 is PC1, index 2 is PC3
            fig, ax = plt.subplots()  # Crear una figura y un conjunto de ejes
            axs = sns.scatterplot(data=final_df[final_df['Target_Segmento'] == segmento], x=principal_cols[i], y=principal_cols[1], color=colores[segmento])
            ax.set_facecolor('white')
            relevant_features = top_features_per_component['PC'+str(i+1)].index.union(top_features_per_component['PC2'].index)
            for feature in relevant_features:
                plt.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(i+1)]*3, pca_loadings.loc[feature, 'PC2']*3, color='b', alpha=0.5)
                plt.text(pca_loadings.loc[feature, 'PC'+str(i+1)]*3.15, pca_loadings.loc[feature, 'PC2']*3.15, feature, color='b', fontsize=8)

            plt.title("Biplot para {2}".format(i, i+1, segmento))
            plt.xlabel("PC{0}".format(i+1))
            plt.ylabel("PC{0}".format(i+2))
            plt.xlim(-4, 4)  # Limites para el eje x
            plt.ylim(-4, 4)  # Limites para el eje y
            plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##c. Por Banquero

# COMMAND ----------

import seaborn as sns
import matplotlib.pyplot as plt
import itertools
import numpy as np
import pandas as pd

def plot_biplot_banquero(final_df, pca_loadings, principal_components, pca, millonarios, extraños, principal_cols, n_components):
    # Crear diccionarios para almacenar las diez mejores características y sus loadings para cada componente
    top_features_per_component = {}
    colores = {'rleiton': 'k', 'cbeth': 'y', 'csaffie':'r', 'fdeves': 'g'}
    
    for i in range(n_components):
        # Ordenamos los loadings de cada componente en orden descendente por valor absoluto
        sorted_loadings = pca_loadings.iloc[:, i].apply(np.abs).sort_values(ascending=False)

        # Guardamos las diez mejores características y sus loadings
        top_features_per_component['PC' + str(i + 1)] = sorted_loadings[:7]

    for segmento in final_df['Target_Banquero'].unique():
        for i in [0, 2]: # index 0 is PC1, index 2 is PC3
            plt.figure(figsize=(8, 5))
            sns.scatterplot(data=final_df[final_df['Target_Banquero'] == segmento], x=principal_cols[i], y=principal_cols[1], color=colores[segmento])

            # Agregamos las flechas solo para las características relevantes
            relevant_features = top_features_per_component['PC'+str(i+1)].index.union(top_features_per_component['PC2'].index)
            for feature in relevant_features:
                plt.arrow(0, 0, pca_loadings.loc[feature, 'PC'+str(i+1)]*3, pca_loadings.loc[feature, 'PC2']*3, color='b', alpha=0.5)
                plt.text(pca_loadings.loc[feature, 'PC'+str(i+1)]*3.15, pca_loadings.loc[feature, 'PC2']*3.15, feature, color='b')

            # Configura los títulos y límites
            plt.title("Biplot PCA {0} vs PC2 para {1}".format(principal_cols[i], segmento))
            plt.xlabel(principal_cols[i])
            plt.xlim(-4, 4)  # Limites para el eje x
            plt.ylim(-4, 4)  # Limites para el eje y
            plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##d. FunScatter

# COMMAND ----------

def superPlotFun(dfOriginal, principal_cols, xlim, ylim, size=(23, 12), plots = [2,2]):
  df = dfOriginal.copy()
  plt.rc('font', size=20)          # Controla el tamaño de letra predeterminado
  plt.rc('axes', titlesize=20)     # Tamaño de letra del título del eje
  plt.rc('axes', labelsize=20)    # Tamaño de letra de las etiquetas del eje
  plt.rc('xtick', labelsize=20)    # Tamaño de letra de las marcas del eje x
  plt.rc('ytick', labelsize=20)    # Tamaño de letra de las marcas del eje y
  plt.rc('figure', titlesize=20)  # Tamaño de letra del título de la figura

  f, axs = plt.subplots(plots[0], plots[1], figsize=size)
  axs = axs.flatten()

  i = 0
  sns.kdeplot(data=df[df['Target_Segmento'] == 'AFLUENTE'], x=principal_cols[0], y=principal_cols[1], fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == 'AFLUENTE'], x=principal_cols[0], y=principal_cols[1], color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel('PC1')
  axs[i].set_ylabel('PC2')
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)
  axs[i].set_facecolor('white')
  axs[i].set_title("Afluente")

  i = 1
  sns.kdeplot(data=df[df['Target_Segmento'] == 'DIRECTO CORE'], x=principal_cols[0], y=principal_cols[1], fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == 'DIRECTO CORE'], x=principal_cols[0], y=principal_cols[1], color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel('PC1')
  axs[i].set_ylabel('PC2')
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)
  axs[i].set_facecolor('white')
  axs[i].set_title("Directo Core")

  i = 2
  sns.kdeplot(data=df[df['Target_Segmento'] == 'DIRECTO UPPER'], x=principal_cols[0], y=principal_cols[1], fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == 'DIRECTO UPPER'], x=principal_cols[0], y=principal_cols[1], color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel('PC1')
  axs[i].set_ylabel('PC2')
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)
  axs[i].set_facecolor('white')
  axs[i].set_title("Directo Upper")

  i = 3
  sns.kdeplot(data=df[df['Target_Segmento'] == 'SFO'], x=principal_cols[0], y=principal_cols[1], fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == 'SFO'], x=principal_cols[0], y=principal_cols[1], color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel('PC1')
  axs[i].set_ylabel('PC2')
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)
  axs[i].set_facecolor('white')
  axs[i].set_title("SFO")

# COMMAND ----------

def PlotComponents(dfOriginal, principal_cols, xlim, ylim, size=(23, 12), plots = [2,2]):
  df = dfOriginal.copy()

  f, axs = plt.subplots(plots[0], plots[1], figsize=size)
  axs = axs.flatten()

  i = 0
  sns.kdeplot(data=df[df['Target_Segmento'] == 'AFLUENTE'], x=principal_cols[0], y=principal_cols[1], fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == 'AFLUENTE'], x=principal_cols[0], y=principal_cols[1], color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel('PC3', fontsize=20)
  axs[i].set_ylabel('PC2', fontsize=20)
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)
  axs[i].set_facecolor('white')
  axs[i].set_title("Biplot PCA1 vs PC2 para Directo", fontsize = 20)

  i = 1
  sns.kdeplot(data=df[df['Target_Segmento'] == 'DIRECTO CORE'], x=principal_cols[0], y=principal_cols[1], fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == 'DIRECTO CORE'], x=principal_cols[0], y=principal_cols[1], color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel('PC3', fontsize=20)
  axs[i].set_ylabel('PC2', fontsize=20)
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)
  axs[i].set_facecolor('white')
  axs[i].set_title("Biplot PCA1 vs PC2 para Directo Core", fontsize=20)

  i = 2
  sns.kdeplot(data=df[df['Target_Segmento'] == 'MFO'], x=principal_cols[0], y=principal_cols[1], fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == 'MFO'], x=principal_cols[0], y=principal_cols[1], color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel('PC3', fontsize=20)
  axs[i].set_ylabel('PC2', fontsize=20)
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)
  axs[i].set_facecolor('white')
  axs[i].set_title("Biplot PCA1 vs PC2 para Directo Upper", fontsize=20)

  i = 3
  sns.kdeplot(data=df[df['Target_Segmento'] == 'SFO'], x=principal_cols[0], y=principal_cols[1], fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == 'SFO'], x=principal_cols[0], y=principal_cols[1], color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel('PC3', fontsize=20)
  axs[i].set_ylabel('PC2', fontsize=20)
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)
  axs[i].set_title("Biplot PCA3 vs PC2 para SFO", fontsize=20)
  axs[i].set_facecolor('white')

# COMMAND ----------

# MAGIC %md
# MAGIC ##e. FunScatter by metrics

# COMMAND ----------

from sklearn.metrics import r2_score
def superPlotFunbyMetrics(dfOriginal, metrica, segmentos, componente_index, label=[None, None], xlim=None, ylim=None, num_plots=[1, 2], size = (23,12)):
  df = dfOriginal.copy()
  
  # Tus ajustes de tamaño de letra van aquí...

  f, axs = plt.subplots(num_plots[0], num_plots[1], figsize=size)
  axs = axs.flatten()

  for segmento in segmentos:
    i = segmentos.index(segmento)
    df_temp = df[df['Target_Segmento'] == segmento]
    sns.kdeplot(data=df_temp, x=principal_cols[componente_index], y=metrica, fill=True, levels=5, color="#017ed2", ax=axs[i])
    sns.scatterplot(data=df_temp, x=principal_cols[componente_index], y=metrica, color="red", alpha=0.2, ax=axs[i])

    # Calcular los coeficientes para la línea de tendencia
    m, b = np.polyfit(df_temp[principal_cols[componente_index]], df_temp[metrica], 1)
    # Calcular valor de R^2
    r2 = r2_score(df_temp[metrica], m*df_temp[principal_cols[componente_index]] + b)
    

    # Dibujar la línea de tendencia
    axs[i].plot(df_temp[principal_cols[componente_index]], m*df_temp[principal_cols[componente_index]] + b, color='blue')
    axs[i].text(0.05, 0.95, 'y = {:.2f}x + {:.2f}, R^2 = {:.2f}'.format(m, b, r2), transform=axs[i].transAxes, color='blue')

    axs[i].set_xlabel(label[0])
    axs[i].set_ylabel(label[1])
    axs[i].set_title("{0}".format(segmento))
    axs[i].set_xlim(xlim)
    axs[i].set_ylim(ylim)
    axs[i].set_facecolor('white')


# COMMAND ----------

# MAGIC %md
# MAGIC ##f. Comparacion Lineal

# COMMAND ----------

def regLinealComp(dfOriginal, metrica1, metrica2, segmento1, segmento2, ylabel,xlabel, xlim=None, ylim=None, title=None, grid=1):
  df = dfOriginal.copy()
  plt.rc('font', size=20)          # Controla el tamaño de letra predeterminado
  plt.rc('axes', titlesize=20)     # Tamaño de letra del título del eje
  plt.rc('axes', labelsize=20)    # Tamaño de letra de las etiquetas del eje
  plt.rc('xtick', labelsize=20)    # Tamaño de letra de las marcas del eje x
  plt.rc('ytick', labelsize=20)    # Tamaño de letra de las marcas del eje y
  plt.rc('figure', titlesize=20)  # Tamaño de letra del título de la figura

  f, axs = plt.subplots(1, 2, figsize=(23, 12))
  axs = axs.flatten()

  i = 0
  sns.kdeplot(data=df[df['Target_Segmento'] == segmento1], x=metrica1, y=metrica2, fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == segmento1], x=metrica1, y=metrica2, color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel(xlabel)
  axs[i].set_ylabel(ylabel)
  axs[i].set_title("{0} para {1}".format(title, segmento1))
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)
  if grid == 1:
    axs[i].set_facecolor('white')

  i = 1
  sns.kdeplot(data=df[df['Target_Segmento'] == segmento2], x=metrica1, y=metrica2, fill=True, levels=5, color="#017ed2", ax=axs[i])
  sns.scatterplot(data=df[df['Target_Segmento'] == segmento2], x=metrica1, y=metrica2, color="red", alpha=0.2, ax=axs[i])
  axs[i].set_xlabel(xlabel)
  axs[i].set_ylabel(ylabel)
  axs[i].set_title("{0} para {1}".format(title, segmento2))
  axs[i].set_xlim(xlim)
  axs[i].set_ylim(ylim)  
  if grid == 1:
    axs[i].set_facecolor('white')
  

# COMMAND ----------

# MAGIC %md
# MAGIC ##g. Heatmaps

# COMMAND ----------

def plotHeatMaps(df, segment=None, variable=None, metric=None, bins=None, labels=None, axLabs=None, fmt=None):
    wdf = df.copy()

    # Define las categorías en función del segmento y la variable definida
    wdf['segment'] = df['Target_Segmento']
    wdf['bin'] = pd.cut(df[variable], bins=bins, labels=labels)
  
    # Agrupa por segmento y bin y calcula la métrica definida para la variable
    wdf = wdf.groupby(['segment', 'bin']).agg({variable: metric}) \
            .reset_index() \
            .pivot(index='segment', columns='bin', values=variable)\
            .sort_values(by='segment', ascending=False)

   # Crea el gráfico de mapa de calor
    ax = sns.heatmap(wdf, annot=True, cmap="crest", fmt=".0f")
    ax.set(xlabel=axLabs[0], ylabel=axLabs[1])

# COMMAND ----------

# MAGIC %md
# MAGIC #II) PCA

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
pandas_df = spark.sql("""select
                    -- Target
                    Td_cabecera                           as Target_Cabecera
                    ,Tc_banquero                           as Target_Banquero
                    ,CASE 
                    WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                    ELSE -1 * log10(ABS(Td_INR_12m))
                    END                   as Target_INR
                    ,log10(Td_aum_bci*850+1)                     as Target_AUM
                    ,Tc_segmento                             as Target_Segmento
                    ,log10(Td_deuda_bci_avg3m*1000+1)             as Target_Deuda -- en miles
                    ,log10(Td_bbrr_avg3m*1000000 + Td_veh_avg_3m*1000000+1)  as Target_Patrimonio -- en millones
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
                    ,log10(Td_bbrr_avg3m + Td_veh_avg_3m + 1) as Te_patrimonio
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

######################## TRANSFORMAR DATOS ########################
target_cols = ['Target_Cabecera','Target_INR','Target_AUM','Target_Segmento','Target_Deuda','Target_Patrimonio','Target_Interacciones', 'Target_Banquero']
preserved_df = pandas_df[target_cols]

# Retira las columnas target del PCA
df = pandas_df.drop(columns=target_cols)

# Estandariza las características para centrarlas en 0
scaler = StandardScaler()
pandas_df_scaled = scaler.fit_transform(df)

# Verificar que no hayan nulos
null_counts = pandas_df.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# COMMAND ----------

ruts = [6283846, 5021873, 6062786, 15364459, 4660537, 10495674]

pandas_df[pandas_df['Target_Cabecera'].isin(ruts)].display()

# COMMAND ----------

##--/* ***************************************************************************
##--**           PCA
##--******************************************************************************
pca = PCA(n_components=6)
principal_components = pca.fit_transform(pandas_df_scaled)

# Graficando la varianza explicada por cada componente
print("Suma 3 Componentes {0}\nSuma 6 componentes {1}".format(sum(pca.explained_variance_ratio_[:3]), 
                                                                sum(pca.explained_variance_ratio_[:6])))
n = principal_components.shape[1] # Asume que principal_components tiene n columnas
principal_cols = ["componente_{}".format(i+1) for i in range(n)] # Genera nombres para las columnas de tus PC

# Crea el DataFrame principal_df con todas las componentes
pca_loadings = pd.DataFrame(pca.components_.T, columns=[f"PC{i+1}" for i in range(pca.n_components_)], index=df.columns)
principal_df = pd.DataFrame(data=principal_components, columns=principal_cols)

# Ahora tienes que combinar `preserved_df` con `principal_df`
final_df = pd.concat([preserved_df, principal_df], axis=1)


# COMMAND ----------

# MAGIC %md
# MAGIC ##a. Biplot

# COMMAND ----------


##--/* ***************************************************************************
##--**            GRAFICAR
##--******************************************************************************
# Clientes a buscar
pobres = [4660537, 10495674] #margarita briones, fernando
millonarios = [6062786, 5021873] # luksic
nazar = [15364459] # AUM

sns.set(style="white")
plot_biplot(final_df, pca_loadings, principal_components, pca, millonarios, pobres, nazar, ['Target_AUM', 'Target_INR', 'Target_Deuda'], principal_cols, 4)

# COMMAND ----------

# MAGIC %md
# MAGIC ##b. Clientes

# COMMAND ----------

for col in principal_cols[:3]:  
    max_value = final_df[col].max()
    min_value = final_df[col].min()
    
    
    max_id = final_df['Target_Cabecera'][final_df[col] == max_value].values[0]
    min_id = final_df['Target_Cabecera'][final_df[col] == min_value].values[0]
    
    print("Para la componente principal {}:".format(col))
    print("----------------------")
    print("La fila con el máximo valor es:")
    pandas_df[pandas_df['Target_Cabecera'] == max_id].display()
    pandas_df[pandas_df['Target_Cabecera'] == min_id].display()


# COMMAND ----------

# MAGIC %md
# MAGIC ##c. Por segmento

# COMMAND ----------

plot_biplot_segmento(final_df, pca_loadings, principal_components, pca, millonarios, pobres, principal_cols, 3)

# COMMAND ----------

# MAGIC %md
# MAGIC ##d. FunScatter

# COMMAND ----------

path = "/Workspace/Repos/hschlec@bci.cl/analytics_inversiones/Espacios_Personales/hschlec/00_toolkit/Questrial-Regular.ttf"
prop = fm.FontProperties(fname=path)
new_font = fm.FontEntry(fname=path, name=prop.get_name())
sns.set(font=prop.get_name())
fm.fontManager.ttflist.append(new_font)
superPlotFun(final_df, principal_cols, [-6,6], [-6,6], size=(23, 18), plots = [2,2])

# COMMAND ----------

# MAGIC %md
# MAGIC ##e. SuperFunScatter

# COMMAND ----------

superPlotFunbyMetrics(final_df[final_df['Target_INR']>0], 'Target_AUM', ['AFLUENTE', 'DIRECTO UPPER', 'DIRECTO CORE', 'MFO', 'SFO'], 0,['PC1', 'AUM'], [-7,7], [-2, 16], [2, 3], (23,18) )

# COMMAND ----------

superPlotFunbyMetrics(final_df, 'Target_INR', ['AFLUENTE', 'DIRECTO UPPER', 'DIRECTO CORE', 'MFO', 'SFO'], 0,['PC1', 'INR'], [-10,10], [-12, 16], [2, 3], (23,18) )

# COMMAND ----------

superPlotFunbyMetrics(final_df, 'Target_AUM', ['AFLUENTE', 'DIRECTO UPPER', 'DIRECTO CORE', 'MFO', 'SFO'], 1,['PC2', 'AUM'], [-7,7], [-2, 16], [2, 3], (23,18) )

# COMMAND ----------

# MAGIC %md
# MAGIC ##h. Heatmaps

# COMMAND ----------


plotHeatMaps(final_df, variable='Target_INR', metric='count', bins=[-12, -9, -6, 0, 6, 9, 12], labels=['Muy muy negativo', 'Muy Negativo', 'Negativo', 'Positivo', 'Muy positivo', 'Muy muy positivo'], axLabs=["Segmento", "INR"])

# COMMAND ----------

plotHeatMaps(final_df, variable='Target_INR', metric='count', bins=[-12, -9, -6, 0, 6, 9, 12], labels=['Muy muy negativo', 'Muy Negativo', 'Negativo', 'Positivo', 'Muy positivo', 'Muy muy positivo'], axLabs=["Segmento", "INR"])

# COMMAND ----------

select 

# COMMAND ----------

# Ahora, contamos los valores menores que 0 en B agrupados por A
counts = final_df.groupby('Target_Segmento').apply(lambda x: (x['Target_INR'] < 0).mean())
counts2 = final_df.groupby('Target_Segmento').count()
print(counts)


# COMMAND ----------

# MAGIC %md
# MAGIC ##i. Rango variables

# COMMAND ----------

10**3.80784

# COMMAND ----------

pandas_df.describe()

# COMMAND ----------

PlotComponents(final_df, principal_cols, [-6,6], [-6,6], size=(23, 18), plots = [2,2])

# COMMAND ----------

# MAGIC %md
# MAGIC ##g. filtrar cliente en componentes

# COMMAND ----------

final_df.display()

# COMMAND ----------

clientes_filtrados = final_df.query('componente_1 >= 3.7 and componente_1 <= 4.3 and componente_2 <= 0 and componente_2 >= -2')
clientes_filtrados.display()

# COMMAND ----------

ruts = [4609215, 6060511]
ruts = final_df.query('Target_Cabecera in (4609215, 6060511)')
ruts2 = pandas_df.query('Target_Cabecera in (4609215, 6060511)')
ruts.display()
ruts2.display()

# COMMAND ----------

# MAGIC %md
# MAGIC #VI) Clientes por Banquero 