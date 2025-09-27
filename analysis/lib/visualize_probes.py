# %%
from pathlib import Path
import neurokit2 as nk
import mne

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

raw_path = Path("/data/project/mb_arousal/raw/")

# %%
subject = "sub-021"
session = "ex"

eeg_file = list(raw_path.glob(f"{subject}/{session}/eeg/*.vhdr"))
acq_file = list(raw_path.glob(f"{subject}/{session}/physio/*.acq"))
pup_file = list(raw_path.glob(f"{subject}/{session}/pupil/*.csv"))
log_file = list(raw_path.glob(f"{subject}/{session}/*.log"))

eeg_file = eeg_file[0] if len(eeg_file) < 2 else sorted(eeg_file)
acq_file = acq_file[0] if len(acq_file) < 2 else sorted(acq_file)
pup_file = pup_file[0] if len(pup_file) < 2 else sorted(pup_file)
log_file = log_file[0] if len(log_file) < 2 else sorted(log_file)
# %%
if isinstance(eeg_file, list):
    raws = []
    events = []
    for file in eeg_file:
        temp_raw = mne.io.read_raw_brainvision(file)
        temp_ev, _ = mne.events_from_annotations(temp_raw)

        raws.append(temp_raw)
        events.append(temp_ev)
    raw, events = mne.concatenate_raws(raws=raws, events_list=events)
else:
    raw = mne.io.read_raw_brainvision(eeg_file)
    events, event_dict = mne.events_from_annotations(raw)

if subject == "sub-026" and session == "ex":
    events = np.delete(events, (104, 105), axis=0)
mne.viz.plot_events(events, sfreq=raw.info["sfreq"], event_id=event_dict)
# %%
acq_df, acq_sfreq = nk.read_acqknowledge(str(acq_file))

dig_chns = acq_df.iloc[:, acq_df.columns.str.contains("Digital")]

d1 = (np.diff(dig_chns.iloc[:, 0]) > 0).astype(dtype=int)
d2 = (np.diff(dig_chns.iloc[:, 1]) > 0).astype(dtype=int)
d3 = (np.diff(dig_chns.iloc[:, 2]) > 0).astype(dtype=int)
d4 = (np.diff(dig_chns.iloc[:, 3]) > 0).astype(dtype=int)

rest_start = np.nonzero((d1 == 1) & (d2 == 0) & (d3 == 0) & (d4 == 0))[0]
rest_end = np.nonzero((d1 == 0) & (d2 == 1) & (d3 == 0) & (d4 == 0))[0]
block_start = np.nonzero((d1 == 1) & (d2 == 1) & (d3 == 0) & (d4 == 0))[0]
probe = np.nonzero((d1 == 0) & (d2 == 0) & (d3 == 1) & (d4 == 0))[0]

s = 5
plt.scatter(
    rest_start,
    np.ones_like(rest_start),
    color="red",
    label=f"rest_s ({len(rest_start)})",
    s=s,
)
plt.scatter(
    rest_end,
    np.ones_like(rest_end) * 2,
    color="blue",
    label=f"rest_e ({len(rest_end)})",
    s=s,
)

plt.scatter(
    block_start,
    np.ones_like(block_start) * 3,
    color="green",
    label=f"irr_s ({len(block_start)})",
    s=s,
)
plt.scatter(
    probe, np.ones_like(probe) * 4, color="pink", label=f"irr_e ({len(probe)})", s=s
)

plt.xlim([0, max(probe) + 1000000])
plt.legend(loc="lower right")


# %%

# eeg
eeg_onset = events[np.isin(events[:, -1], [3])][:, 0]
eeg_resp = events[np.isin(events[:, -1], [5, 6, 7, 8])][:, 0]
eeg_diff = eeg_resp - eeg_onset

binary = dig_chns[(dig_chns != 0).any(axis=1)].astype(int).astype(str).sum(axis=1)
acq_start = binary[binary == "5500"].index
acq_end = binary[np.isin(binary, ["5050", "0550", "5550", "0005"])].index
acq_diff = acq_end - acq_start

for eeg, acq in zip(eeg_diff, acq_diff):
    print(eeg, acq)


onset = []
probe = []
trial_len = []
respT = []
resp = []

# loop over trials and find when events happen in log
with open(log_file, "r") as log:
    for line in log:
        if "Trial" in line and "Practice" not in line:
            onset.append(line.split(" - ")[0])
            trial_len.append(int(line.split("-")[-1].split(" ")[-2]))

        if "Probe" in line:
            probe.append(line.split(" - ")[0])

        if " -- Response" in line and "Practice" not in line:
            respT.append(line.split(" - ")[0])
            resp.append(line.split("--")[-1].split(" ")[-1].replace("\n", ""))

# remove practice probe
if cond == "base":
    probe = probe[1:]

    df = pd.DataFrame(
        {
            "onset": onset,
            "probe": probe,
            "trial_len": trial_len,
            "respT": respT,
            "resp": resp,
        }
    )

df["onset"] = pd.to_datetime(df["onset"], format="%Y-%m-%d %H:%M:%S,%f")
df["probe"] = pd.to_datetime(df["probe"], format="%Y-%m-%d %H:%M:%S,%f")
df["respT"] = pd.to_datetime(df["respT"], format="%Y-%m-%d %H:%M:%S,%f")

res = (df["respT"] - df["onset"]).dt.total_seconds()

for ii, (eeg_s, eeg_e, lens) in enumerate(zip(eeg_onset, eeg_resp, res)):
    eeg_t = (eeg_e - eeg_s)[0] / 500
    print(ii + 1, eeg_t, lens)
# %%
