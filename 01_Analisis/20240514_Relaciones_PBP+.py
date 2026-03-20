# Databricks notebook source
def upDataFromDatabricksv2(dataframe, table, user, password):
  """
  Data desde Databricks a teradata
  """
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

import pandas as pd

rel_pbp = pd.read_csv("/Workspace/Users/pdelabo@bci.cl/SQL/RelacionesPBP.csv", delimiter = ",")
sdf_pbp = spark.createDataFrame(rel_pbp)
upDataFromDatabricksv2(sdf_pbp, "DL_BP_BPriv.T_AI_RELACIONES_PBPMAS", "pdelabo", "teradata")