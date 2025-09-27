# %%
from constants import SRC, COND

from pathlib import Path
import pandas as pd

import mne

# %%

subjects = [item.name for item in SRC.glob("*") if str(item.name).startswith("sub")]
subjects = ["sub-023"]

for sub in subjects:
    for cond in ["base", "ex", "sd"]:
        print(sub, cond)
        log_name = Path("/data/project/mb_arousal/raw") / sub / cond
        log_file = list(log_name.glob("*.log"))[0]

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

        # individual corrections for trigger errors
        if sub == "sub-001" and cond == "base":
            onset = onset[:-1]
            probe = probe[:-1]
            trial_len = trial_len[:-1]
            respT = respT[:-1]
            resp = resp[:-1]

        if sub == "sub-002" and cond == "ex":
            onset = onset[1:]
            trial_len = trial_len[1:]

        if sub == "sub-005" and cond == "base":
            onset = onset[1:]
            trial_len = trial_len[1:]
            probe = probe[2:]

        if sub == "sub-006" and cond == "ex":
            onset = onset[:-10]
            probe = probe[:-10]
            trial_len = trial_len[:-10]
            respT = respT[:-10]
            resp = resp[:-10]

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
        df["respT"] = pd.to_datetime(df["respT"], format="%Y-%m-%d %H:%M:%S,%f")

        secs = (df["respT"] - df["onset"]).dt.total_seconds()

        eeg_file = list(SRC.glob(f"{sub}/ses-{COND[cond]}/eeg/*.fif.gz"))[0]

        raw = mne.io.read_raw_fif(eeg_file, verbose=False)

        events, event_id = mne.events_from_annotations(raw)

        start = events[events[:, -1] == event_id["ExpSamp"]][:, 0]

        dur = (events[2::3][:, 0] - events[0::3][:, 0]) / 500

        for ii, (s, d) in enumerate(zip(secs, dur)):
            print(sub, cond, ii, s, d)
# %%
