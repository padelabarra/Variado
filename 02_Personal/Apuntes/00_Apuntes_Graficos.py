# Databricks notebook source
# MAGIC %md
# MAGIC ####1. Crear multiples graficos en R

# COMMAND ----------

df_pers %>% filter(!is.na(segmento)) %>%
  ggplot(aes(x = anomes, y = aumbci)) + 
    geom_line() +
    facet_wrap(~segmfc,  nrow=1) +
    theme(aspect.ratio = 1)

# COMMAND ----------

# MAGIC %md
# MAGIC ####2. Usando lo que ya existe en BCI

# COMMAND ----------

# MAGIC %run "./funciones_python"

# COMMAND ----------

# MAGIC %run "./funciones_plotly"

# COMMAND ----------

# MAGIC %md
# MAGIC #####2.1 Lineplot

# COMMAND ----------

col = 'PE_ANOMES_REF'
count_col = 'PD_RUT'
color_col = 'PC_NOM_BANCA'
plot_line(df, col, color_col, count_col)

# COMMAND ----------

# MAGIC %md
# MAGIC #####2.2 Pie Plot

# COMMAND ----------

col = 'PE_IS_PROD'
count_col = 'PD_RUT'
plot_pie(df_factoring_pyme, col, count_col, title=col)

# COMMAND ----------

# MAGIC %md
# MAGIC #####2.3 Barplot

# COMMAND ----------

col = 'PE_IS_PROD'
count_col = 'PD_RUT'
plot_bar(df_factoring_pyme, col, count_col, title=col)

# COMMAND ----------

# MAGIC %md
# MAGIC Stacked

# COMMAND ----------

col = 'PE_IS_PROD'
count_col = 'PD_RUT'
color_col = 'PC_TIPO_OPERACION'
size=(750, 500)
bar_stack_plot(df_factoring_pyme, col, count_col, color_col, title=col, order_dict={}, col_map_dict={}, size=size)

# COMMAND ----------

# MAGIC %md
# MAGIC #####2.4 Venn Diagram

# COMMAND ----------

# preproceso
# se graficara columna 0/1 df_factoring_pyme['PE_IS_PROD'] y 0/1 df_factoring_pyme['PE_IS_DATAMART']
# solo se muestra como cruzan ambas por lo que se deja afuera los ruts que no tienen ningun producto
df_factoring_pyme['TIPO'] = df_factoring_pyme['PE_IS_PROD'] + df_factoring_pyme['PE_IS_DATAMART']
col = 'TIPO'
count_col = 'PD_RUT'

# nombre en los graficos
col_map_dict = {'00':'Sin Marca', '10':'Solo A', '01':'Solo B', '11':'HIBRIDO'}
count_col = 'PD_RUT'

# colores de los circulos
set_colors=('b','g')

mask = df_factoring_pyme[col] == '00'
mask = ~mask

df_aux = df_factoring_pyme[mask]

# COMMAND ----------

plot_venn(df_aux, col, count_col, col_map_dict=col_map_dict, set_colors=('b','g'), mode='perc')