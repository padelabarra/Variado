# Databricks notebook source
# MAGIC %md
# MAGIC Envio de los resultados a teradata para continuar con el analisis y entregar potenciales para todos (incluyendo los sin segmento)

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from analytics_inversiones.t_pdlb_se_aum_potencial;

# COMMAND ----------

def upDataFromDatabricksv2(dataframe, table, user, password):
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

# COMMAND ----------

sdf = spark.sql("""
                select * from analytics_inversiones.t_pdlb_se_aum_potencial
                """)
table = 'DL_BP_BPriv.T_AI_SE_AUM_Potencial'
upDataFromDatabricksv2(sdf, table, 'pdelabo', 'Bancobci')