# %%
from scipy.stats import chisquare
from statsmodels.stats.multitest import fdrcorrection
from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

# %%
DEST = Path("/data/project/mb_arousal/results")
file = DEST / "behavioral" / "dataframes" / "all_behavioral.csv"

bins = 5

df = pd.read_csv(file)
df.head()

# %%
mb = {"base": [], "ex": [], "sd": []}
sens = {"base": [], "ex": [], "sd": []}
mw = {"base": [], "ex": [], "sd": []}

for sub in df["subID"].unique():
    for cond in df["condition"].unique():
        tmp = df.loc[(df["subID"] == sub) & (df["condition"] == cond)]

        for ii, response in enumerate(tmp.response):
            
            if response == "MW":
                mw[cond].append(ii)
            elif response == "SENS":
                sens[cond].append(ii)
            else:
                mb[cond].append(ii)
# %%

chisquare(np.histogram(mb["ex"], bins=2)[0])
chisquare(np.histogram(mb["base"], bins=2)[0])
chisquare(np.histogram(mb["sd"], bins=2)[0])

# %%
chisquare([(np.array(mb["ex"])<=10).sum(),(np.array(mb["ex"])>=30).sum()])
chisquare([(np.array(mb["sd"])<=10).sum(),(np.array(mb["sd"])>=30).sum()])
chisquare([(np.array(mb["base"])<=10).sum(),(np.array(mb["base"])>=30).sum()])

# %%
