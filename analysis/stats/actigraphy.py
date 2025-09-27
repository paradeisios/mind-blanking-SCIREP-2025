# %%
import pyActigraphy as pact
from pyActigraphy.io import BaseRaw

import plotly.graph_objects as go

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as md
import numpy as np
from datetime import datetime, timedelta


from pathlib import Path

# %%
files = list(Path("/home/boulakispar/Downloads/actiwatch/").glob("*"))

# %%
onsets = {
    "sub-001": "00:00",
    "sub-002": "00:30",
    "sub-003": "00:30",
    "sub-005": "23:30",
    "sub-006": "00:30",
    "sub-007": "00:00",
    "sub-008": "23:00",
    "sub-009": "23:00",
    "sub-012": "23:30",
    "sub-013": "00:00",
    "sub-014": "23:00",
    "sub-015": "23:00",
    "sub-016": "00:00",
    "sub-017": "00:00",
    "sub-018": "00:00",
    "sub-019": "23:00",
    "sub-020": "23:30",
    "sub-021": "23:00",
    "sub-022": "00:30",
    "sub-023": "23:00",
    "sub-024": "01:00",
    "sub-025": "00:00",
    "sub-026": "22:00",
    "sub-027": "23:00",
}
# %%
nrows = int(len(files) / 6)
ncols = int(len(files) / 4)

f, a = plt.subplots(nrows, ncols, figsize=(14, 12))


for ii, file in enumerate(sorted(files)):

    row = ii // 6
    col = ii % 6

    # load data

    basic = pact.io.read_raw_mtn(file)

    df = pd.DataFrame(basic.data, columns=["value"])
    df["day"] = df.index.day
    df["time"] = [x.strftime("%H:%M") for x in df.index.time]

    if df.index.hour[-1] < 15:
        days = df.index.day.unique()[:-2]
    else:
        days = df.index.day.unique()[:-1]
    if len(days) > 5:
        days = days[len(days) - 6 :]

    vals = []
    for jj, day in enumerate(days):

        month = df.loc[df["day"] == day].index.month[0]
        year = df.loc[df["day"] == day].index.year[0]

        start = pd.to_datetime(f"{year}-{month}-{day} 20:00:00.000")

        if (jj != len(days) - 1) and (days[jj] > days[jj + 1]):
            end = pd.to_datetime(f"{year}-{month+1}-{1} 10:00:00.000")
        else:
            end = pd.to_datetime(f"{year}-{month}-{day+1} 10:00:00.000")

        start = df.index.get_loc(start, method="nearest")
        end = df.index.get_loc(end, method="nearest")

        vals.append(df.iloc[start:end].value.values)

    x = [x.strftime("%H:%M") for x in df.iloc[start:end].index]
    a[row, col].plot(x, np.array(vals).mean(axis=0), alpha=0.8)
    a[row, col].set_xticks(["20:00", "03:00", "10:00"])

    time_s = pd.to_datetime(onsets[file.name.split("_")[0]]).strftime("%H:%M")
    time_e = (
        pd.to_datetime(onsets[file.name.split("_")[0]]) + timedelta(hours=8)
    ).strftime("%H:%M")

    a[row, col].set_yticks([])

    if col == 0:
        a[row, col].set_ylabel("Raw actigraphy", size=12)

    if onsets[file.name.split("_")[0]] != 11:
        a[row, col].axvline(x=time_s, color="black", linewidth=4)
        a[row, col].axvline(x=time_e, color="black", linewidth=4)

    a[row, col].set_title(
        f"{file.name.split('_')[0]} - Available nights:{len(days)}", size=11
    )
    a[row, col].tick_params(axis="x", which="major", labelsize=12)

f.tight_layout()

# %%
