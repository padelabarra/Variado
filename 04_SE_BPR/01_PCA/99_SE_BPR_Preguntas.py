# Databricks notebook source
# MAGIC %md
# MAGIC #Preguntas

# COMMAND ----------

# MAGIC %md
# MAGIC ####a. Bienes Patrimoniales
# MAGIC 1. ¿Existe relación entre los bienes patrimoniales y la deuda?
# MAGIC 2. ¿Será que los créditos con el banco son principalmente de algún tipo? Consumo/Hipotecario/Vehículos?
# MAGIC 3. 

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
df_1 = spark.sql("""select
                          -- Productos Financieros: Deuda
                          log10(	Td_deuda_bci_hip_avg3m*1000+1 	) 	AS 	Deuda_BCI_Hip,
                          log10(	Td_deuda_bci_com_avg3m*1000+1	)	AS	Deuda_BCI_Com		,
                          log10(	Td_deuda_bci_cons_avg3m*1000+1	)	AS	Deuda_BCI_Cons		,
                          log10(	Td_deuda_bci_avg3m*1000+1	)	AS	Deuda_BCI		,
                          log10(	Td_deuda_sf_hip_avg3m*1000+1	)	AS	Deuda_SF_Hip		,
                          log10(	Td_deuda_sf_com_avg3m*1000+1	)	AS	Deuda_SF_Com		,
                          log10(	Td_deuda_sf_cons_avg3m*1000+1	)	AS	Deuda_SF_Cons		,
                          log10(	Td_deuda_sf_avg3m*1000+1	)	AS	Deuda_SF		,
                          log10(	Td_bbrr_part_avg3m*1000000+1	)	AS	BBRR_part		,
                          log10(	Td_bbrr_com_avg3m*1000000+1	)	AS	BBRR_com		,
                          log10(	Td_bbrr_otr_avg3m*1000000+1	)	AS	BBRR_otros		,
                          log10(	Td_veh_part_avg_3m*1000000+1	)	AS	VEH_part		,
                          log10(	Td_veh_com_avg_3m*1000000+1	)	AS	VEH_com		,
                          log10(	Td_veh_otros_avg_3m*1000000+1	)	AS	VEH_com		,
                          --log10(	Td_veh_otros_avg_3m	)	AS	VEH_otros,
                          log10(Td_bbrr_avg3m*1000000+1 ) as Patrimonio,
                          log10(Td_veh_avg_3m*1000000+1 ) as Vehiculos,
                          log10(Td_aum_bci+1 ) as AuM,
                          log10(Td_monto_trx_td + Td_monto_trx_tc) as Monto_Tarjetas
                        from analytics_inversiones.t_pdlb_pca_bpr
                                              where Tc_segmento is not null
                                              """).toPandas()

# ######################## GRAFICANDO ########################
# Calcula la matriz de correlación
corr = df_1.corr()

# Genera el heatmap de las correlaciones
plt.figure(figsize=(15, 15))
sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC ##### Respuestas
# MAGIC 1. **¿Existe relación entre los bienes patrimoniales y la deuda?**<br>
# MAGIC Pareciera ser que no, a mayor deuda no necesariamente suben los bienes patrimoniales. En consumo si se observa algo de la tendencia en términos de gastos personales.
# MAGIC 2. **¿Será que los créditos con el banco son principalmente de algún tipo? Consumo/Hipotecario/Vehículos?**<br>
# MAGIC Pareciera ser que no, la distribucion de los créditos es similar a la del sistema, lo que implica que se tiene que o la información del SF está reflejando solo lo del banco (70%) o que la distribución de toma de créditos no tiene preferencia
# MAGIC 3. **¿A mayor deuda de consumo existe un mayor uso de tarjetas en montos?**<br>
# MAGIC Sí

# COMMAND ----------

# MAGIC %md
# MAGIC ####b. Estructura
# MAGIC 1. ¿A mayor N de personas relacionadas, el número de PJ sube?
# MAGIC 2. ¿A mayor N de personas asociadas al núcleo del cabecera, hay mas personas con relacion de 2do orden?
# MAGIC 3. ¿A mayor N de hijos del cabecera, mayor N en Household?
# MAGIC 4. ¿A mayor N de empresas relacionadas al cabecera, mayor N de PJ?
# MAGIC 5. ¿A mayor edad, más familia?

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
df_1 = spark.sql("""select
                      Td_n_pn,
                      Td_n_pj,
                      Td_familia_origen_cab,
                      Td_familia_2do_orden_cab,
                      Td_n_emp_rel_cab,
                      Td_n_emp_rel_hh,
                      Td_hijos_cab,
                      FLOOR(DATEDIFF(CURRENT_DATE, `Tf_cumpleaños_cab`) / 365) AS Edad
                    from analytics_inversiones.t_pdlb_pca_bpr
                                          where Tc_segmento is not null""").toPandas()


# ######################## GRAFICANDO ########################
# Calcula la matriz de correlación
corr = df_1.corr()

# Genera el heatmap de las correlaciones
plt.figure(figsize=(15, 15))
sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC ##### Respuestas
# MAGIC 1. ¿A mayor N de personas relacionadas, el número de PJ sube? <br>
# MAGIC No tiene relación, el N de personas no se condice más de un 50% con el N de PJ, pero si la cantidad de PJ asociada. **¿Que tipo de sociedades serán?**<br>
# MAGIC 2. ¿A mayor N de personas asociadas al núcleo del cabecera, hay mas personas con relacion de 2do orden? <br>
# MAGIC Sí, a mayor N de personas en la familia del cabecera, mayor presencia de la familia ampliada.
# MAGIC 3. ¿A mayor N de hijos del cabecera, mayor N en Household? <br> 
# MAGIC No necesariamente
# MAGIC 4. ¿A mayor N de empresas relacionadas al cabecera, mayor N de PJ? <br>
# MAGIC No necesariamente
# MAGIC 5. ¿A mayor edad, más familia?<br>
# MAGIC No

# COMMAND ----------

# MAGIC %md
# MAGIC ####c. Interacciones
# MAGIC 1. ¿A mayor N, mas interacciones? -> iteracion 1
# MAGIC 2. ¿A mayor AUM, mas interacciones?
# MAGIC 3. ¿A mayor INR, mas interacciones?
# MAGIC 4. ¿A mayor % de Hombres, mas interacciones?
# MAGIC 5. Existen cabeceras que prefieren las interacciones remotas? ¿O juntarse con el consejero en vez del banquero?
# MAGIC 6. ¿A mayor Patrimonio, se juntan más?
# MAGIC 7. Se juntan más si tienen más productos financieros?
# MAGIC 8. Si el cabecera es mas viejo, mas interacciones?
# MAGIC 9. N de interacciones sube con mayor cantidad de creditos?

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
df_1 = spark.sql("""select
                      Td_cabecera,
                      Td_n_inter,
                      Td_n_pn + Td_n_pj as Td_N_HH,
                      log10(Td_deuda_sf_avg3m +1) as Te_deuda,
                      log10(Td_veh_avg_3m + Td_bbrr_avg3m +1) as Te_patrimonio_real,
                      log10(Td_aum_bci+1) as Td_aum_bci,
                          CASE 
                            WHEN COALESCE(Td_INR_12m, 0) >= 0 THEN log10(COALESCE(Td_INR_12m, 0)+1)
                            ELSE -1 * log10(ABS(Td_INR_12m))
                          END                   as Target_INR,
                      Td_n_pn+Td_n_pj   as Te_n_hh,
                      Td_n_pn / (Td_n_pn+Td_n_pj) as Td_porc_pn,
                      Td_n_mujeres / (Td_n_pn+Td_n_pj) as Td_porc_mujeres,
                      (Td_familia_origen_cab + Td_familia_2do_orden_cab +Td_n_emp_rel_hh + Td_n_emp_rel_cab) / (Td_n_pn+Td_n_pj) as Td_,
                      FLOOR(DATEDIFF(CURRENT_DATE, `Tf_cumpleaños_cab`) / 365) AS Edad,

                      -- INteracciones
Td_n_inter_banquero	N_interacciones_Banquero,
Td_n_inter_consejero	N_interacciones_Banquero,
Td_n_inter_cabecera	,
Td_n_inter_relacionado	,
Td_n_inter_presencial	,
Td_n_inter_remotas	,
                      
                      -- Productos Financieros: N de productos distintos
                          CASE WHEN Te_num_trnf_otr_emi_12m + Te_num_trnf_pen_emi_12m + Te_num_trnf_prv_emi_12m + Te_num_trnf_div_emi_12m + Te_num_trnf_rem_emi_12m > 0 THEN 1 ELSE 0 END  +
                          CASE WHEN Te_num_chq_cargo_12m > 0 THEN 1 ELSE 0 END +
                          CASE WHEN Td_num_lbtr_12m > 0 THEN 1 ELSE 0 END       +
                          CASE WHEN Td_num_odp_emi_12m > 0 THEN 1 ELSE 0 END    +
                          CASE WHEN Td_num_vvta_emi_12m > 0 THEN 1 ELSE 0 END   AS Td_n_prod_fin
                    from analytics_inversiones.t_pdlb_pca_bpr
                    where Tc_segmento is not null
                    """).toPandas()

# ######################## NULOS? ########################
# Verificar que no hayan nulos
null_counts = df_1.isna().sum()
null_columns = null_counts[null_counts > 0]
print("----------------------")
print(null_columns)
print("----------------------")

# ######################## GRAFICANDO ########################
# Calcula la matriz de correlación
df_2 = df_1.copy()
df_2.drop(columns=['Td_cabecera'], inplace=True)
corr = df_2.corr()

# Genera el heatmap de las correlaciones
plt.figure(figsize=(15, 15))
sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
plt.show()



# COMMAND ----------

# MAGIC %md
# MAGIC #####Respuesta
# MAGIC En general, la cantidad de veces que se juntan no tiene estricta relación con AUM ni INR, sino que más bien con la cantidad de personas en el HH. A mayor cantidad de PN y PJ, mayor la demanda de asesoramiento... pero no un HH con más AUM necesariamente es visitado una mayor cantidad de veces.

# COMMAND ----------

# MAGIC %md
# MAGIC ####d. INR
# MAGIC 1. ¿A mayor N, mayor INR?
# MAGIC 2. ¿A mayor inversiones, mayor INR?
# MAGIC 3. Saldos vista, creditos, como correlacionan con INR?

# COMMAND ----------

# MAGIC %md
# MAGIC ####e. Inversiones
# MAGIC 1. ¿Existe relación entre los creditos del sistema y las inversiones?

# COMMAND ----------

# MAGIC %md
# MAGIC ####a. Productos Financieros
# MAGIC 1. A mayor cantidad de PJ, existe mayor Saldo vista? 
# MAGIC 2. Como se relacionan las PJ con el margen?
# MAGIC 3. Como se relacionan los PN relacionados con los productos financieros?
# MAGIC 4. Quiénes toman productos complejos? CMX, SPOT, Leasing y otros?

# COMMAND ----------

# MAGIC %md
# MAGIC ####a. Deuda
# MAGIC 1. A mayor deuda, mayor bienes raices o vehiculos? -> iteracion 1
# MAGIC 2. Mayor deuda, menor patrimonio liquido invertible? -> iteracion 1
# MAGIC 3. Mayor deuda, menor saldo vista? -> iteracion 1

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC ####a. Iteracion 2
# MAGIC 1. A mayor deuda, menor inversiones?
# MAGIC 2. A mayor deuda, menor saldo vista? Menor volumne de mesa invertido?
# MAGIC 3. A mayor DAP, menor CDB?
# MAGIC 4. A + relacionados, + hipotecarios?
# MAGIC 5. A mayor numero de empresas, mayor el saldo vista?

# COMMAND ----------

# MAGIC %md
# MAGIC #iteración 1:
# MAGIC 1. A mayor deuda mayor patrimonio? PC1
# MAGIC 2. A mayor N, mayor numero de interacciones... pero porque menor uso de tarjeta de credito?

# COMMAND ----------

# MAGIC %md
# MAGIC iteracion 3:
# MAGIC 1. a mayor monto tarjeta, mayor uso de tef? viceversa' 

# COMMAND ----------

# MAGIC %md
# MAGIC 1. a mayor cantidad de tef o tarjetas, como se ve con PN, como se ve con PJ?

# COMMAND ----------

# MAGIC %md 
# MAGIC #Preguntas Presentacion v2
# MAGIC 1. ¿Cómo se vinculan los saldos corrientes con la presencia de las empresas?
# MAGIC 2. ¿Qué segmentos o clientes son los que toman productos complejos? -> biplot por segmento final
# MAGIC 3. ¿Cómo se vincula la deuda con la cantidad de patrimonio invertible?
# MAGIC 4. ¿Existe alguna relación entre el monto usado en tarjetas y el número de transferencias?
# MAGIC 5. ¿Cómo se vincula el uso de tarjetas y TEF con el número de PJ?
# MAGIC 6. ¿Cómo se vincula el número de clientes con el uso de TEF y tarjetas?

# COMMAND ----------

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Transforma tu DataFrame de Spark a Pandas
df_1 = spark.sql("""select
                          -- Productos Financieros: Deuda
                          Td_n_pn N_PN,
                          Td_n_pj N_PJ,
                          log10(Td_aum_bci+1) as AuM,
                          log10(Td_deuda_sf_avg3m+1)  as Deuda_SF,
                          log10(	Td_saldo_mn_avg3m + 850 * Td_saldo_mx_avg3m + 1	) 	AS 	Saldo_Vista		,
                          log10(Td_monto_trx_td + Td_monto_trx_tc) as Monto_Tarjetas,
                          Td_n_tef  as N_TEF
                        from analytics_inversiones.t_pdlb_pca_bpr
                        where Tc_segmento is not null
                        
                        """).toPandas()


# ######################## GRAFICANDO ########################
# Calcula la matriz de correlación
corr = df_1.corr()

# Genera el heatmap de las correlaciones
plt.figure(figsize=(15, 15))
sns.heatmap(corr, annot=True, cmap='coolwarm', square=True)
plt.show()