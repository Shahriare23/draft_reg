# We import packages
from pathlib import Path
import requests
from bs4 import BeautifulSoup  
import nltk
import matplotlib.pyplot as plt
from wordcloud import WordCloud  
import scipy
import sklearn  
import statsmodels.api as sm
import openpyxl
import xgboost as xgb
import patsy
import lightgbm as lgb
from functools import reduce
import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt
import os

# Output folder 

if not os.path.exists("outputs"):
    os.makedirs("outputs")

# We load the final dataset
df = pd.read_csv("./economic-uncertainty-google-trends/data/Final_Dataset.csv")
print(df.head())
print(df.info())

# We chanhe the date column

df['Month'] = pd.to_datetime(df['Month'])
df = df.set_index('Month')

print(df.head())
print(df.info())

# We select variables

data = df[['Germany_News_Index', 'Search_Index', 'DAX_Volatility']]

# Stationarity check
for col in data.columns:
    print(col)
    print(adfuller(data[col].dropna())[1])

# Difference 
data = data.diff().dropna()
# Difference
data = data.diff().dropna()

# Fit VAR
model = VAR(data)
lag_results = model.select_order(10)
print(lag_results.summary())

var_model = model.fit(lag_results.aic)
print(var_model.summary())

# Granger causality
print(var_model.test_causality('Search_Index', ['Germany_News_Index'], kind='f'))
print(var_model.test_causality('DAX_Volatility', ['Search_Index'], kind='f'))

# IRF
irf = var_model.irf(10)
irf.plot(orth=True)
fig = irf.plot(orth=True)
plt.show()
# Plot
fig = irf.plot(orth=True)

# Save as image
plt.savefig("outputs/irf_plot.png", dpi=300, bbox_inches='tight')

plt.show()

# FEVD
fevd = var_model.fevd(10)
fevd.plot()
plt.show()

import matplotlib.pyplot as plt

summary_text = lag_results.summary().as_text()

fig, ax = plt.subplots(figsize=(12, 8))
ax.axis('off')

ax.text(
    0, 1,
    summary_text,
    fontsize=8,
    family='monospace',
    va='top'
)

plt.savefig("outputs/var_table.png", dpi=300, bbox_inches='tight')
plt.show()

granger1 = lag_results.test_causality('Search_Index', ['Germany_News_Index'], kind='f')
granger2 = lag_results.test_causality('DAX_Volatility', ['Search_Index'], kind='f')

fig, ax = plt.subplots(figsize=(8, 4))
ax.axis('off')

text = f"""
Granger Causality Results:

EPU → Search_Index:
{granger1}

Search_Index → Volatility:
{granger2}
"""

ax.text(0, 1, text, fontsize=9, family='monospace', va='top')

plt.savefig("outputs/granger_results.png", dpi=300, bbox_inches='tight')
plt.show()

import pandas as pd

df_params = pd.DataFrame(lag_results.params)
df_params.to_csv("outputs/var_coefficients.csv")


from statsmodels.tsa.api import VAR

# 1. Fit VAR model
model = VAR(data)

# 2. Select optimal lag
lag_order = model.select_order(10)
print(lag_order.summary())

# 3. IMPORTANT: create VAR results object
results = model.fit(lag_order.aic)

# 4. Now you can use IRF
irf = results.irf(10)