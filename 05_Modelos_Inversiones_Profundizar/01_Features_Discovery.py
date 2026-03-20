# Databricks notebook source
# MAGIC %md
# MAGIC #I. Inicializacion

# COMMAND ----------

# MAGIC %md
# MAGIC ##A. Instalar librerias

# COMMAND ----------

!pip install yfinance

# COMMAND ----------

import yfinance as yf

# COMMAND ----------

# MAGIC %md
# MAGIC ##B. Variables

# COMMAND ----------

# MAGIC %md
# MAGIC ###i. De mercado

# COMMAND ----------

# MAGIC %md
# MAGIC ####1. ETF y acciones

# COMMAND ----------

# indice del ECH US
ech_data = yf.Ticker('ECH') 
ech_df = ech_data.history(period='1m', start='2023-1-1', end='2024-4-30').reset_index()

# indice del ACWI
acwi_data = yf.Ticker('ACWI') 
acwi_df = acwi_data.history(period='1d', start='2023-1-1', end='2024-4-30').reset_index()

# indice del SPY
spy_data = yf.Ticker('SPY') 
spy_df = spy_data.history(period='1d', start='2023-1-1', end='2024-4-30').reset_index()

# indice de tasas emergentes, corporativas y en moneda local
emb_data = yf.Ticker('EMB')
cemb_data = yf.Ticker('CEMB')
lemb_data = yf.Ticker('LEMB') 
emb_df = emb_data.history(period='1d', start='2023-1-1', end='2024-4-30').reset_index()
cemb_df = cemb_data.history(period='1d', start='2023-1-1', end='2024-4-30').reset_index()
lemb_df = lemb_data.history(period='1d', start='2023-1-1', end='2024-4-30').reset_index()

# COMMAND ----------

# indice del ECH US
clf_data = yf.Ticker('CLFCLP=X') 
clf_df = clf_data.history(period='1d', start='2019-1-1', end='2024-5-31').reset_index()

usd_data = yf.Ticker('USDCLP=X') 
usd_df = usd_data.history(period='1d', start='2019-1-1', end='2024-5-31').reset_index()


# COMMAND ----------

usd_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ####2. Tasas

# COMMAND ----------

# Tasas
# FED FUND RATE
fed_data = yf.Ticker('FED') 
fed_df = fed_data.history(period='1y', start='2000-1-1', end='2024-4-30').reset_index()
fed_df = fed_df.sort_values(by="Date", ascending=False)
print(fed_df.head())
print(fed_df['Date'].min(), fed_df['Date'].max())

# US-Treasury 10-Y
us10y_data = yf.Ticker('^TNX') 
us10y_df = us10y_data.history(period='1y', start='2000-1-1', end='2024-4-30').reset_index()
us10y_df = us10y_df.sort_values(by="Date", ascending=False)
print(us10y_df.head())

# COMMAND ----------

# MAGIC %md
# MAGIC ####3. Indicadores e índices

# COMMAND ----------

# USD-CLP
usd_data = yf.Ticker('CLP=X') 
usd_df = usd_data.history(period='1d', start='2023-1-1', end='2024-4-30').reset_index()
usd_df = usd_df.sort_values(by="Date", ascending=False)
print(usd_df.head())

# VIX
vix_data = yf.Ticker('^VIX') 
vix_df = vix_data.history(period='1y', start='2000-1-1', end='2024-4-30').reset_index()
vix_df = vix_df.sort_values(by="Date", ascending=False)
print(vix_df.head())

# indice del Cobre
copper_data = yf.Ticker('HG=F') 
copper_df = copper_data.history(period='1d', start='2023-1-1', end='2024-4-30').reset_index()
copper_df = copper_df.sort_values(by="Date", ascending=False)
print(copper_df.head())

# indice del Bitcoin
btc_data = yf.Ticker('BTC-USD') 
btc_df = btc_data.history(period='1d', start='2023-1-1', end='2024-4-30').reset_index()
btc_df = btc_df.sort_values(by="Date", ascending=False)
print(btc_df.head())
