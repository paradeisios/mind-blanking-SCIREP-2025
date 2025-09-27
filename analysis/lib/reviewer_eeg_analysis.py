# %%
%gui qt
# %%
%matplotlib widget

# %%
from constants import *

from pathlib import Path

import numpy as np
import mne

# %%
sub  = "sub-028"
ses  = "PostEx"

state = 2023

fif  = str(list((SRC / sub / f"ses-{ses}" / "eeg").glob("*.fif.gz"))[0])

raw = mne.io.read_raw_fif(fif,preload=True)
raw_eeg = raw.copy().pick(["eeg"])


bads_dir = SRC / "utils" / "eeg" / sub / ses 
bads_dir.mkdir(parents=True,exist_ok=True)

bads_epochs_file = bads_dir/f"{sub}_{ses}_bad_epochs.txt"
bads_file = bads_dir/f"{sub}_{ses}_bad_channels.txt"
bad_comps_file = bads_dir/f"{sub}_{ses}_bad_comps_.1Hz.txt"

load_from_bads=True

raw_filt = raw_eeg.copy().filter(l_freq=.1, h_freq=45).notch_filter(50)

events,events_id = mne.events_from_annotations(raw)

fixed_events = []
for i_event, t_event in enumerate(events):
    if t_event[2] == events_id["Probe"]:  # Probe
        if events[i_event + 1, 2] == events_id["SENS"]:
            t_event[2] = 13
        elif events[i_event + 1, 2] == events_id["MW"]:
            t_event[2] = 23
        # elif events[i_event + 1, 2] == events_id["MB"]:
        #     t_event[2] = 33
        elif events[i_event + 1, 2] == events_id["SLEEP"]:
            t_event[2] = 43
    fixed_events.append(t_event)
fixed_events = np.array(fixed_events)

new_id = {"ExpSamp": 1}

for response in events_id.keys():
    if response == "SENS":
        new_id["Probe/SENS"] = 13
        new_id["Resp/SENS"] = events_id["SENS"]

    elif response == "MW":
        new_id["Probe/MW"] = 23
        new_id["Resp/MW"] = events_id["MW"]

    # elif response == "MB":
    #     new_id["Probe/MB"] = 33
    #     new_id["Resp/MB"] = events_id["MB"]

    elif response == "SLEEP":
        new_id["Probe/SLEEP"] = 43
        new_id["Resp/SLEEP"] = events_id["SLEEP"]

events = fixed_events

new_events = []
rev_ids = {v: k for k, v in new_id.items()}
new_event_ids = {}
t_trial = 0
for t_event in events:
    t_end = t_event[0]
    t_code = t_event[2]
    if t_code == 1:
        t_trial += 1
    elif t_code in [13, 23, 33, 43]:  ## Probe
        t_splits = np.arange(t_end, t_end - 110 * 500, -5 * 500)[::-1]
        t_new_code = t_code + t_trial * 100
        t_split_codes = np.ones_like(t_splits) * t_new_code
        new_event_ids[f"{rev_ids[t_code]}/t{t_trial}"] = t_new_code
        t_split_events = np.c_[
            t_splits,
            np.zeros_like(t_splits),
            t_split_codes,
        ]

        new_events.append(t_split_events)
split_events = np.concatenate(new_events)


epochs = mne.Epochs(
    raw_filt,
    split_events,
    event_id=new_event_ids,
    tmin=-5,
    tmax=0,
    preload=True,
    baseline=None,
)

if not load_from_bads:
    epochs.plot(n_epochs=5,n_channels = 63, block=True)
    bad_epochs = [ii for ii,pos in enumerate(epochs.drop_log) if len(pos)]

if load_from_bads:
        bad_epochs = []
        with open(bads_epochs_file,"r") as file:
            for bad in file:
                bad_epochs.append(int(bad.replace("\n","")))
        epochs.drop(bad_epochs)
else:
    with open(bads_epochs_file,"w") as file:
        for bad in bad_epochs:
            file.write(str(bad)+"\n")

if load_from_bads:
    bad_channels = []
    if bads_file.exists():
        with open(bads_file,"r") as file:
            for bad in file:
                bad_channels.append(bad.replace("\n",""))
        epochs.info["bads"] = bad_channels
else:
    with open(bads_file,"w") as file:
        for bad in epochs.info["bads"]:
            file.write(bad+"\n")

# if bads_file.exists():
#     with open(bads_file,"r") as file:
#         for bad in file:
#             epochs.info["bads"].append(bad.replace("\n",""))

epochs.info["bads"]

#%%
ica = mne.preprocessing.ICA(n_components=.99,random_state=state)
ica.fit(epochs)

#%%
ica.plot_components()

#%%
ica.plot_sources(epochs)

#%%
ica.apply(epochs.load_data())

with open(bad_comps_file,"w") as file:
    for bad in ica.exclude:
        file.write(str(bad)+"\n")

print(ica.exclude)

reref = True if epochs.info["bads"] else False
mne.set_eeg_reference(epochs,ref_channels='average')
preproc_epochs = epochs.interpolate_bads()
if reref:
    mne.set_eeg_reference(preproc_epochs,ref_channels='average')


out_name = DEST / "eeg" / "preprocess" / sub / ses / "reviewer_0.1"
out_name.mkdir(parents=True,exist_ok=True)

preproc_epochs.save(out_name/f"{sub}_ses-{ses}_.1Hz_preprocessed-epo.fif.gz",overwrite=True)
print(f"Saved at {sub}_ses-{ses}_.1Hz_preprocessed-epo.fif.gz")
# %%
