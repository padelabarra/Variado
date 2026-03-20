# Databricks notebook source
# MAGIC %md
# MAGIC # Goal of the Study:
# MAGIC **Revising the structure of the homepage will increase the number of people
# MAGIC that download the software and, ultimately, the number of people that purchase
# MAGIC a license.**
# MAGIC
# MAGIC The company's website has five main sections:
# MAGIC - the homepage;
# MAGIC - a section with additional information, gallery, and examples;
# MAGIC - a page for users to download the software;
# MAGIC - a page for users to purchase a license; and
# MAGIC - a support sub-site with documentation and FAQs for the software.
# MAGIC
# MAGIC For the software itself, the website requires that users create an account in order to download the software program. The program is usable freely for seven days after download. When the trial period is hit, the program will bring up a dialog box that takes the user to the license page. After purchasing a license, the user will receive a unique code associated with their site account. This code can then be used with the program to register it with that user, and the program can be used thereafter without issue.

# COMMAND ----------

# MAGIC %md
# MAGIC ## A. Funnel
# MAGIC **Flow expected**:
# MAGIC 1. Visit homepage
# MAGIC 2. Visit download page
# MAGIC 3. Sign up for an account
# MAGIC 4. Download software
# MAGIC 5. After the 7-day trial, the software takes the user to a license-purchase page
# MAGIC 6. Purchase license
# MAGIC
# MAGIC **Just to track whether or not a user gets to the download page at some point**
# MAGIC
# MAGIC **Atypical Events**:
# MAGIC There are a few events in the expected flow that might not correspond with the visitors we want to target. For example, there might be users on the homepage who aren't new users. Users who already have a license might just be visiting the homepage as a way to access the support sub-site. A user who wants to buy a license might also come into the license page through the homepage, rather than directly from the software.

# COMMAND ----------

# MAGIC %md
# MAGIC ## B. Unit of Division
# MAGIC 1. Event Based: same visitor get different expierences
# MAGIC 2. **Cookie Based**: OK, but problems with incognito mode
# MAGIC 3. User ID: the account is created after the user downloads the software
# MAGIC
# MAGIC **Key Metrics**:
# MAGIC - Nº of Cookies in each part of the website
# MAGIC - Nº of Purchases
# MAGIC - Nº of Downloads
# MAGIC - % of Dowloads
# MAGIC - % of Purchases

# COMMAND ----------

# MAGIC %md
# MAGIC ## C. Experiment Size

# COMMAND ----------

# import packages
import numpy as np
import scipy.stats as stats

import matplotlib.pyplot as plt

def experiment_size(p_null, p_alt, alpha = .05, beta = .20):
    """
    Compute the minimum number of samples needed to achieve a desired power
    level for a given effect size.
    
    Input parameters:
        p_null: base success rate under null hypothesis
        p_alt : desired success rate to be detected
        alpha : Type-I error rate
        beta  : Type-II error rate
    
    Output value:
        n : Number of samples required for each group to obtain desired power
    """
    
    # Get necessary z-scores and standard deviations (@ 1 obs per group)
    z_null = stats.norm.ppf(1 - alpha)
    z_alt  = stats.norm.ppf(beta)
    sd_null = np.sqrt(p_null * (1-p_null) + p_null * (1-p_null))
    sd_alt  = np.sqrt(p_null * (1-p_null) + p_alt  * (1-p_alt) )
    
    # Compute and return minimum sample size
    p_diff = p_alt - p_null
    n = ((z_null*sd_null - z_alt*sd_alt) / p_diff) ** 2
    return np.ceil(n)

# COMMAND ----------

# MAGIC %md
# MAGIC Quiz Question
# MAGIC
# MAGIC Consider that we want to preserve a maximum 5% Type I error rate for falsely deploying the homepage without any actual effect. Should we apply the Bonferroni correction in this case?

# COMMAND ----------

experiment_size(.16, .175, 0.05/2)

# COMMAND ----------

# MAGIC %md
# MAGIC Detecting change in licenses
# MAGIC What if we wanted to detect an increase of 10 license purchases per day (up to 75 per day, or a .023 rate). How many days of data would we need to collect in order to get enough visitors to detect this new rate at an overall 5% Type I error rate and at 80% power?

# COMMAND ----------

experiment_size(.02, .023, 0.05/2)/3250*2

# COMMAND ----------

# MAGIC %md ##D. Analyze Data

# COMMAND ----------

import pandas as pd

data = pd.read_csv("/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/homepage-experiment-data.csv")
data.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ###Checking the Invariant Metric
# MAGIC What is the p-value for the test on the number of cookies assigned to each group?

# COMMAND ----------

# Compute a z-score and p-value
# get number of trials and overall 'success' rate under null
n_control = data['Control Cookies'].sum()
n_observations = data['Control Cookies'].sum() + data['Experiment Cookies'].sum()

p_null = 0.5 # H0 es 50% dado que debiesen ser iguales en terminos de cantidad
sd = np.sqrt(p_null * (1-p_null) * n_observations)

z_score = ((n_control + 0.5) - p * n_observations) / sd
p_value = 2*stats.norm.cdf(z_score)

print(f"z-score: {z_score}")
print(f"p-value from z-score: {p_value}")
print(f"Se acepta la H0 dado que {p_value} < 0.5")

# COMMAND ----------

# MAGIC %md
# MAGIC ###Checking the Evaluation Metric
# MAGIC What is the p-value for the test on the download rate between groups?
# MAGIC
# MAGIC What is the p-value for the test on the license purchasing rate between groups?

# COMMAND ----------

# Download rates
data['licenses'] = data['Control Downloads'] + data['Experiment Downloads']
download_avg = data['download'].mean()
download_avg_control = data['Control Downloads'].sum() / data['Control Cookies'].sum()
download_avg_experiment = data['Experiment Downloads'].sum() / data['Experiment Cookies'].sum()
print(download_avg_control-download_avg_experiment)

# compute standard error, z-score, and p-value
# get number of trials and overall 'success' rate under null
n_control = data['Control Cookies'].sum()
n_experiment = data['Experiment Cookies'].sum()

# p(x) of downloading data
p_download = (data['Control Downloads'].sum() + data['Experiment Downloads'].sum()) / (n_control + n_experiment)
se_p = np.sqrt(p_download * (1-p_download) * (1/n_control + 1/n_experiment))

z_score = (download_avg_experiment - download_avg_control) / se_p
p_val = 1-stats.norm.cdf(z_score)

print("z-score: {z}".format(z=z_score))
print("p-value from z-score: {p}".format(p=p_val))

# COMMAND ----------

# Download rates
data['download'] = data['Control Licenses'] + data['Experiment Licenses']
download_avg = data['download'].mean()
download_avg_control = data['Control Licenses'].sum() / data['Control Licenses'].sum()
download_avg_experiment = data['Experiment Licenses'].sum() / data['Experiment Licenses'].sum()
print(download_avg_control-download_avg_experiment)

# compute standard error, z-score, and p-value
# get number of trials and overall 'success' rate under null
n_control = data['Control Cookies'].sum()
n_experiment = data['Experiment Cookies'].sum()

# p(x) of downloading data
p_download = (data['Control Downloads'].sum() + data['Experiment Downloads'].sum()) / (n_control + n_experiment)
se_p = np.sqrt(p_download * (1-p_download) * (1/n_control + 1/n_experiment))

z_score = (download_avg_experiment - download_avg_control) / se_p
p_val = 1-stats.norm.cdf(z_score)

print("z-score: {z}".format(z=z_score))
print("p-value from z-score: {p}".format(p=p_val))