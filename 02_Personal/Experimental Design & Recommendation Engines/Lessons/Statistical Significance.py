# Databricks notebook source
# MAGIC %md
# MAGIC # Practice: Statistical Significance
# MAGIC
# MAGIC Let's say that we've collected data for a web-based experiment. In the experiment, we're testing the change in layout of a product information page to see if this affects the proportion of people who click on a button to go to the download page. This experiment has been designed to have a cookie-based diversion, and we record two things from each user: which page version they received, and whether or not they accessed the download page during the data recording period. (We aren't keeping track of any other factors in this example, such as number of pageviews, or time between accessing the page and making the download, that might be of further interest.)
# MAGIC
# MAGIC Your objective in this notebook is to perform a statistical test on both recorded metrics to see if there is a statistical difference between the two groups.

# COMMAND ----------

# import packages

import numpy as np
import pandas as pd
import scipy.stats as stats
from statsmodels.stats import proportion as proptests

import matplotlib.pyplot as plt

# COMMAND ----------

data = pd.read_csv("/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/statistical_significance_data.csv")
n_obs = data.shape[0]
n_control = data.groupby('condition').size()[0]

# COMMAND ----------

# MAGIC %md
# MAGIC In the dataset, the 'condition' column takes a 0 for the control group, and 1 for the experimental group. The 'click' column takes a values of 0 for no click, and 1 for a click.
# MAGIC
# MAGIC ## Checking the Invariant Metric
# MAGIC
# MAGIC First of all, we should check that the number of visitors assigned to each group is similar. It's important to check the invariant metrics as a prerequisite so that our inferences on the evaluation metrics are founded on solid ground. If we find that the two groups are imbalanced on the invariant metric, then this will require us to look carefully at how the visitors were split so that any sources of bias are accounted for. It's possible that a statistically significant difference in an invariant metric will require us to revise random assignment procedures and re-do data collection.
# MAGIC
# MAGIC In this case, we want to do a two-sided hypothesis test on the proportion of visitors assigned to one of our conditions. Choosing the control or the experimental condition doesn't matter: you'll get the same result either way. Feel free to use whatever method you'd like: we'll highlight two main avenues below.
# MAGIC
# MAGIC If you want to take a simulation-based approach, you can simulate the number of visitors that would be assigned to each group for the number of total observations, assuming that we have an expected 50/50 split. Do this many times (200 000 repetitions should provide a good speed-variability balance in this case) and then see in how many simulated cases we get as extreme or more extreme a deviation from 50/50 that we actually observed. Don't forget that, since we have a two-sided test, an extreme case also includes values on the opposite side of 50/50. (e.g. Since simulated outcomes of .48 and lower are considered as being more extreme than an actual observation of 0.48, so too will simulated outcomes of .52 and higher.) The proportion of flagged simulation outcomes gives us a p-value on which to assess our observed proportion. We hope to see a larger p-value, insufficient evidence to reject the null hypothesis.
# MAGIC
# MAGIC If you want to take an analytic approach, you could use the exact binomial distribution to compute a p-value for the test. The more usual approach, however, is to use the normal distribution approximation. Recall that this is possible thanks to our large sample size and the central limit theorem. To get a precise p-value, you should also perform a 
# MAGIC continuity correction, either adding or subtracting 0.5 to the total count before computing the area underneath the curve. (e.g. If we had 415 / 850 assigned to the control group, then the normal approximation would take the area to the left of $$(415 + 0.5) / 850 = 0.489$$ and to the right of $(435 - 0.5) / 850 = 0.511$.)
# MAGIC
# MAGIC You can check your results by completing the quiz and watching the video following the workspace. You could also try using multiple approaches and seeing if they come up with similar outcomes!

# COMMAND ----------

data.display()

# COMMAND ----------

# get number of trials and number of 'successes'
n_obs = data.shape[0]
n_control = data.groupby('condition').size()[0]

# COMMAND ----------

print(n_obs, n_control)

# COMMAND ----------

p = 0.5
sd = np.sqrt(p * (1-p) * n_obs)
print(p, sd)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Analytic Approach

# COMMAND ----------

# Compute a z-score and p-value
p = 0.5
sd = np.sqrt(p * (1-p) * n_obs)

z_score = ((n_control + 0.5) - p * n_obs) / sd
p_value = 2*stats.norm.cdf(z_score)

print("z-score: {z}".format(z=z_score))
print("p-value from z-score: {p}".format(p=p_value))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Simulation Approach

# COMMAND ----------

# # simulate outcomes under null, compare to observed outcome
p = 0.5
n_trials = 200_000

samples = np.random.binomial(n_obs, p, n_trials)
p_value = np.logical_or(samples <= n_control, samples >= (n_obs - n_control)).mean()

print("p-value from the observed outcome: {p}".format(p=p_value))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Checking the Evaluation Metric
# MAGIC
# MAGIC After performing our checks on the invariant metric, we can move on to performing a hypothesis test on the evaluation metric: the click-through rate. In this case, we want to see that the experimental group has a significantly larger click-through rate than the control group, a one-tailed test.
# MAGIC
# MAGIC The simulation approach for this metric isn't too different from the approach for the invariant metric. You'll need the overall click-through rate as the common proportion to draw simulated values from for each group. You may also want to perform more simulations since there's higher variance for this test.
# MAGIC
# MAGIC There's a few analytic approaches possible here, but you'll probably make use of the normal approximation again in these cases. In addition to the pooled click-through rate, you'll need a pooled standard deviation in order to compute a z-score. While there is a continuity correction possible in this case as well, it's much more conservative than the p-value that a simulation will usually imply. Computing the z-score and resulting p-value without a continuity correction should be closer to the simulation's outcomes, though slightly more optimistic about there being a statistical difference between groups.
# MAGIC
# MAGIC As with the previous question, you'll find a quiz and video following the workspace for you to check your results.

# COMMAND ----------

p_click = data.groupby('condition').mean()['click']
p_click

# COMMAND ----------

p_click[1] - p_click[0]

# COMMAND ----------

# MAGIC %md
# MAGIC ### Analytic Approach

# COMMAND ----------

# get number of trials and overall 'success' rate under null
n_control = data.groupby('condition').size()[0]
n_exper = data.groupby('condition').size()[1]
p_null = data['click'].mean()

# COMMAND ----------

# MAGIC %md
# MAGIC $$
# MAGIC p_(null) * (1-p_(null)) * (1/n_(control) + 1/n_(exper))
# MAGIC $$

# COMMAND ----------

# compute standard error, z-score, and p-value
se_p = np.sqrt(p_null * (1-p_null) * (1/n_control + 1/n_exper))

z_score = (p_click[1] - p_click[0]) / se_p
p_val = 1-stats.norm.cdf(z_score)

print("z-score: {z}".format(z=z_score))
print("p-value from z-score: {p}".format(p=p_val))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Simulation Approach

# COMMAND ----------

# get number of trials and overall 'success' rate under null
n_control = data.groupby('condition').size()[0]
n_exper = data.groupby('condition').size()[1]
p_null = data['click'].mean()

# COMMAND ----------

# simulate outcomes under null, compare to observed outcome
n_trials = 200_000

ctrl_clicks = np.random.binomial(n_control, p_null, n_trials)
exp_clicks = np.random.binomial(n_exper, p_null, n_trials)
samples = exp_clicks / n_exper - ctrl_clicks / n_control

print((samples >= (p_click[1] - p_click[0])).mean())