# %%
from pathlib import Path
import neurokit2 as nk
import mne

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

raw_path = Path("/data/project/mb_arousal/raw/")
subject = "sub-021"
session = "sd"
# %%

eeg_file = list(raw_path.glob(f"{subject}/{session}/eeg/*.vhdr"))
acq_file = list(raw_path.glob(f"{subject}/{session}/physio/*.acq"))
pup_file = list(raw_path.glob(f"{subject}/{session}/pupil/*.csv"))
log_file = list(raw_path.glob(f"{subject}/{session}/*.log"))

eeg_file = eeg_file[0] if len(eeg_file) < 2 else sorted(eeg_file)
acq_file = acq_file[0] if len(acq_file) < 2 else sorted(acq_file)
pup_file = pup_file[0] if len(pup_file) < 2 else sorted(pup_file)
log_file = log_file[0] if len(log_file) < 2 else sorted(log_file)

# %%
mapper = {"q": 5, "w": 6, "e": 7, "r": 8}
resp1 = []
respT = []

# loop over trials and find when events happen in log
with open(log_file, "r") as log:
    for line in log:
        if " -- Response" in line and "Practice" not in line:
            resp1.append(line.split("--")[-1].split(" ")[-1].replace("\n", ""))
resp1 = [mapper[x] for x in resp1]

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
resp2 = events[np.isin(events[:, -1], [5, 6, 7, 8])][:, -1]
if subject == "sub-022" and session == "base":
    resp2 = events[np.isin(events[:, -1], [5, 6, 7, 14])][:, -1]
    resp2 = np.delete(resp2,np.argwhere(resp2==14)[0][0])
    resp2 = np.where(resp2==14,6,resp2)
if subject == "sub-021" and session == "base":
    events[events==11] = 3
    events[events==12] = 4
    events[events==13] = 5
    events[events==14] = 6
    events[events==15] = 7
    events = events[events[:, -1] != 8]
    resp2 = events[np.isin(events[:, -1], [5, 6, 7, 8])][:, -1]




for ii, jj in zip(resp1, resp2):
    print(ii == jj, ii, jj)

# %%

acq_df, acq_sfreq = nk.read_acqknowledge(str(acq_file))

dig_chns = acq_df.iloc[:, acq_df.columns.str.contains("Digital")]
dig_chns = dig_chns.diff(axis=0).fillna(0).astype(int)
binary = dig_chns[(dig_chns != 0).any(axis=1)].astype(str).sum(axis=1)


remap = {"5050": 5, "0550": 6, "5550": 7, "0005": 8}
true = binary[np.isin(binary, ["5050", "0550", "5550", "0005"])]
true = [remap[x] for x in true]
if subject == "sub-026" and session == "base":
    true = np.insert(true, 13, 1)
for ii, (x, y) in enumerate(zip(true, resp2)):
    print(ii, x == y, x, y)
# %%
acq_start = binary[binary == "5500"].index
acq_end = binary[np.isin(binary, ["5050", "0550", "5550", "0005"])].index

if subject == "sub-015":
    acq_start = np.insert(acq_start, 7, 1)

acq_diff = acq_end - acq_start

eeg_onset = events[np.isin(events[:, -1], [3])][:, 0]
eeg_resp = events[np.isin(events[:, -1], [5, 6, 7, 8])][:, 0]


if sub == "sub-022" and cond == "base":
    eeg_onset = events[np.isin(events[:, -1], [3,11])][:, 0]
    eeg_resp = events[np.isin(events[:, -1], [5, 6, 7, 14])][:, 0]
    eeg_resp = np.delete(eeg_resp,7)
    
if subject == "sub-023":
    eeg_resp = eeg_resp[1:]

eeg_diff = eeg_resp - eeg_onset


for place, (eeg, acq) in enumerate(zip(eeg_diff, acq_diff)):
    print(place, int(eeg / 500) == int(acq / 2000), int(eeg / 500), int(acq / 2000))
# %%

eeg_onset_reset = eeg_onset - eeg_onset[0]
#eeg_onset_reset[13:] = eeg_onset_reset[13:] + 157889
acq_onset_rest = acq_start - acq_start[0]

for place, (eeg, acq) in enumerate(zip(eeg_onset_reset, acq_onset_rest)):
    print(place, eeg / 500, acq / 2000)
# %%
