from .constants import SRC, TASK, COND, SFREQ, RAW, SUB_019_EX, SUB_023_EX, SUB_025_BASE
from pathlib import Path
import pandas as pd
import numpy as np

import json

import mne
import neurokit2 as nk

from scipy import signal, interpolate
from datetime import datetime, timedelta


def create_behavioral_df(log_file, eeg_file, sub, cond):
    """Create the behavioral dataframe per subject and condition

    Args:
        log_file (path): Path to log file.
        sub (str): Subject ID.
        cond (str): Experimental condition (base,ex,sd).

    Returns:
        df (pd.DataFrame): Dataframe of experimental events.
        behavioral_t (float) : Total time of experiment in seconds.
    """

    onset = []
    probe = []
    trial_len = []
    respT = []

    if isinstance(log_file, list):
        for file in log_file:
            with open(file, "r") as log:
                for line in log:
                    if "Trial" in line and "Practice" not in line:
                        onset.append(line.split(" - ")[0])
                        trial_len.append(int(line.split("-")[-1].split(" ")[-2]))

                    if "Probe" in line:
                        probe.append(line.split(" - ")[0])

                    if " -- Response" in line and "Practice" not in line:
                        respT.append(line.split(" - ")[0])

    else:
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

    # since logs are not accurate for responses, use the triggers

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
        events, _ = mne.events_from_annotations(raw)
    resp = events[np.isin(events[:, -1], [5, 6, 7, 8])][:, -1]

    if sub == "sub-019" and cond == "ex":
        resp = SUB_019_EX
    if sub == "sub-023" and cond == "ex":
        resp = SUB_023_EX
    if sub == "sub-025" and cond == "base":
        resp = SUB_025_BASE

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
        resp = resp[:30]

    if sub == "sub-023" and cond == "sd":
        resp = resp[1:]

    if sub == "sub-026" and cond == "ex":
        onset = np.delete(onset, 33)
        probe = np.delete(probe, 33)
        trial_len = np.delete(trial_len, 33)
    if sub == "sub-022" and cond=="sd":
        resp = resp[2:]

    if sub == "sub-022" and cond =="base":
        resp = events[np.isin(events[:, -1], [5, 6, 7, 14])][:, -1]
        resp = np.delete(resp,7)
        resp = np.where(resp==14,6,resp)
    
    if sub == "sub-021" and cond =="base":
        events[events==11] = 3
        events[events==12] = 4
        events[events==13] = 5
        events[events==14] = 6
        events[events==15] = 7
        events = events[events[:, -1] != 8]
        resp = events[np.isin(events[:, -1], [5, 6, 7, 8])][:, -1]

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

    if sub == "sub-019" and cond == "sd":
        df["onset"][23:] = df["onset"][23:] + timedelta(seconds=25.49)
        df["probe"][23:] = df["probe"][23:] + timedelta(seconds=25.49)
        df["respT"][23:] = df["respT"][23:] + timedelta(seconds=25.49)

    to_save = df.copy()

    to_save["rt"] = (df["respT"] - df["probe"]).dt.total_seconds()
    # remap response to conditions
    to_save["resp"] = to_save["resp"].replace({5: "SENS", 6: "MW", 7: "MB", 8: "SLEEP"})

    # extract total time to compare with othe recordings
    behavioral_t = (
        to_save["respT"].iloc[-1] - to_save["onset"].iloc[0]
    ).total_seconds()

    # extract only usefull
    to_save = to_save.assign(**{"sub": sub, "cond": cond})
    to_save = to_save[["sub", "cond", "resp", "rt"]]

    return to_save, behavioral_t, [df["onset"][0], df["respT"].iloc[-1]]


def create_eeg(eeg_file, sub, cond):
    """Create the EEG raw object

    Args:
        eeg_file (path): Path to eeg file.
        sub (str): Subject ID.
        cond (str): Experimental condition (base,ex,sd).

    Returns:
        new_raw (mne.Raw object): Raw file with correct information and triggers.
    """

    # load data and events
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
        events, _ = mne.events_from_annotations(raw)

    # fix events
    new_events, start, end = fix_eeg_events(events, sub, cond)
    # create new raw
    new_raw = create_new_raw(raw, new_events, start, end, sub, cond)

    return new_raw


def fix_eeg_events(events, sub, cond):
    """Fix eeg events by removing false/extra triggers

    Args:
        events (np.array): Array from mne.events_from_annotations.
        sub (str): Subject ID.
        cond (str): Experimental condition (base,ex,sd).

    Returns:
        new_events (np.array): Array with correct triggers and reset time.
        start (int) : Start of first trial.
        end (int): Final response trigger.

    """
    # start of data is the first trigger of trial onset
    if sub == "sub-023" and cond == "ex":
        start = events[events[:, -1] == 11][0][0]
    elif sub == "sub-025" and cond == "base":
        start = events[events[:, -1] == 11][0][0]
    elif sub == "sub-028" and cond == "sd":
        start = events[events[:, -1] == 3][1][0]
    else:
        start = events[events[:, -1] == 3][0][0]

    # subject specific fixes
    if sub == "sub-001" and cond == "base":
        events = events[:-3,]

    if sub == "sub-002" and cond == "ex":
        start = events[events[:, -1] == 3][1][0]

    if sub == "sub-008" and cond == "base":
        start = events[events[:, -1] == 3][1][0]

    if sub == "sub-015" and cond == "base":
        events[103:, 0] = events[103:, 0] + 181249

    if sub == "sub-023" and cond == "base":
        events[40:, 0] = events[40:, 0] + 242594

    if sub == "sub-023" and cond == "sd":
        events[41:, 0] = events[41:, 0] + 157889

    if sub == "sub-026" and cond == "ex":
        events = np.delete(events, (104, 105), axis=0)
    
    if sub == "sub-021" and cond =="base":
        events[events==11] = 3
        events[events==12] = 4
        events[events==13] = 5
        events[events==14] = 6
        events[events==15] = 7
        events = events[events[:, -1] != 8]

    # grab response trigger of final trial as end of data segment
    assert events[-1, -1] in [5, 6, 7, 8]
    end = events[-1][0] + 1

    if sub == "sub-006" and cond == "ex":
        end = events[np.isin(events[:, -1], [5, 6, 7, 8])][-18][0]
    if sub == "sub-023" and cond == "ex":
        end = events[-2][0] + 1
    if sub == "sub-025" and cond == "base":
        end = events[-2][0] + 1

    if sub == "sub-022" and cond == "base":
       events[:,-1] = np.where(events[:,-1] == 11,3,events[:,-1])
       events = np.delete(events,[40,42],axis=0)
       events[:,-1] = np.where(events[:,-1] == 12,4,events[:,-1])
       events[:,-1] = np.where(events[:,-1] == 14,6,events[:,-1])

    # slice new events and reset time
    new_events = events[np.argwhere(events == start)[0][0] :].copy()

    if sub == "sub-023" and cond == "ex":
        new_events = new_events[new_events[:, -1] != 8]
        remap = {11: 3, 12: 4, 13: 5, 14: 6, 15: 7, 16: 8}
        new_events[:, -1] = [remap[x] for x in new_events[:, -1]]
    if sub == "sub-025" and cond == "base":
        temp = []
        for ii, event in enumerate(new_events):
            if event[-1] != 8:
                temp.append(event)
            elif ii == new_events.shape[0] - 1:
                pass
            else:
                if (
                    (event[-1] == 8)
                    and (new_events[ii + 1][-1] == 11)
                    and (new_events[ii - 1][-1] == 12)
                ):
                    temp.append(event)
        new_events = np.array(temp)
        remap = {11: 3, 12: 4, 13: 5, 14: 6, 8: 8}
        new_events[:, -1] = [remap[x] for x in new_events[:, -1]]
    

    new_events = new_events[np.isin(new_events[:, -1], [3, 4, 5, 6, 7, 8])]
    new_events[:, 0] = new_events[:, 0] - start

    return new_events, start, end


def create_annotations(new_events):
    """Loop over fixed events and create an mne annotations object
    with event onset,duration and description in seconds.

    Args:
        new_events (np.array): Array from fix_eeg_events.
        srate (float): Sampling frequency of raw, standard 500.

    Returns:
        annot (Annotation object): Annotations for experience sampling events.
    """
    # convert to seconds because annotation require time in secs
    tmp_array = new_events.astype(float).copy()
    tmp_array[:, 0] = tmp_array[:, 0] / SFREQ
    tmp_array = np.round(tmp_array, 3)

    onset = []
    duration = []
    description = []

    mapper = {5: "SENS", 6: "MW", 7: "MB", 8: "SLEEP"}
    # loop over matrix and extract features (vectorize by argwhere but reads like shit )
    for ii, line in enumerate(tmp_array):
        if line[-1] == 3:
            onset.append(line[0])
            duration.append(tmp_array[ii + 1, 0] - tmp_array[ii, 0])
            description.append("ExpSamp")
        elif line[-1] == 4:
            onset.append(line[0])
            duration.append(0)
            description.append("Probe")
        else:
            onset.append(line[0])
            duration.append(0)
            description.append(mapper[line[-1]])

    annot = mne.Annotations(
        onset=onset,
        duration=duration,
        description=description,
    )

    return annot


def create_new_raw(raw, new_events, start, end, sub, cond):
    """Create a mne.Raw object with all correct info / times

    Args:
        raw (mne.Raw): Original EEG file.
        new_events (np.array): Matrix with corrected triggers
        start (int): Index of first trial onset.
        end(int): Indwx of final response.

    Returns:
        new_raw (mne.Raw): Corrected raw object.
    """
    # extract new params
    mon = raw.get_montage()
    ch_names = raw.ch_names
    ch_types = raw.get_channel_types()

    if sub == "sub-019" and cond == "ex":
        annot = create_annot_from_log(sub, cond)
    elif sub == "sub-023" and cond == "ex":
        annot = create_annot_from_log(sub, cond)
    else:
        annot = create_annotations(new_events)

    # # snip snap the correct data segment
    if sub == "sub-015" and cond == "base":
        data = raw.get_data().copy()
        data = np.c_[data[:, :2203295], np.zeros((63, 181249)), data[:, 2203295:]]
        new_eeg_data = data[:, start:end]
    elif sub == "sub-023" and cond == "base":
        data = raw.get_data().copy()
        data = np.c_[data[:, :655678], np.zeros((63, 242594)), data[:, 655678:]]
        new_eeg_data = data[:, start:end]
    elif sub == "sub-023" and cond == "sd":
        data = raw.get_data().copy()
        data = np.c_[data[:, :997086], np.zeros((63, 157889)), data[:, 997086:]]
        new_eeg_data = data[:, start:end]
    else:
        new_eeg_data = raw[:, start:end][0]

    # create fif
    info = mne.create_info(ch_names=ch_names, ch_types=ch_types, sfreq=SFREQ)
    new_raw = mne.io.RawArray(new_eeg_data, info, verbose=False)
    new_raw.info["line_freq"] = 50
    new_raw.set_montage(mon)
    new_raw.set_annotations(annot)

    return new_raw


def create_physio(acq_file, raw, sub, cond):
    """Pipeline function that loads physiological data, fixes triggers,
    resamples into EEG time and creates a physiological MNE object.

    Args:
        acq_file (path): Path to acq file.
        raw (mne.Object): Raw EEG object.
        sub (str): Subject ID.
        cond (str): Experimental condition (base,ex,sd).

    Returns:
        new_physio (mne.Raw): Raw file with physiological signals.
    """

    # load physio data
    df_physio, _ = nk.read_acqknowledge(str(acq_file))

    # find start and end of experiment
    start, end = find_physio_indexes(df_physio, sub, cond)

    # resample to EEG sampling frequency
    df_physio = resample_physio_to_eeg(df_physio, raw, start, end)

    # create mne object
    new_physio = create_eeg_object(df_physio)

    # create physio time
    physio_t = (end - start) / 2000

    return new_physio, physio_t


def find_physio_indexes(df_physio, sub, cond):
    """Extract start and end indexes of events from .acq file,
    while correcting for extra triggers.

    Args:
        df_physio (pd.DataFrame): Dataframe containing physiological and digital channels.
        sub (str): Subject ID.
        cond (str): Experimental condition (base,ex,sd).

    Returns:
        start (int) : Index of start of first trial.
        end (int): Index of final response trigger.
    """
    # slice digital channels
    dig_chns = df_physio.iloc[:, df_physio.columns.str.contains("Digital")]
    dig_chns = dig_chns.diff(axis=0).fillna(0).astype(int)
    binary = dig_chns[(dig_chns != 0).any(axis=1)].astype(str).sum(axis=1)

    # find where alteration happen for 0->5 to extract event onsets
    start = binary[binary == "5500"].index[0]
    end = binary[np.isin(binary, ["5050", "0550", "5550", "0005"])].index[-1] + 1

    if sub == "sub-001" and cond == "base":
        end = binary[np.isin(binary, ["5050", "0550", "5550", "0005"])].index[-2] + 1

    if sub == "sub-002" and cond == "ex":
        start = binary[binary == "5500"].index[1]

    if sub == "sub-008" and cond == "base":
        start = binary[binary == "5500"].index[1]

    if sub == "sub-006" and cond == "ex":
        end = binary[np.isin(binary, ["5050", "0550", "5550", "0005"])].index[-18]

    return start, end


def resample_physio_to_eeg(df_physio, raw, start, end):
    """Return a resampled dataframe at the length of the eeg array

    Args:
        df_physio (pd.DataFrame): Dataframe containing physiological and digital channels.
        raw (mne.Raw): mne object containing the times.
        start (int) : Index of start of first trial.
        end (int): Index of final response trigger.

    Returns:
        pd.DataFrame : Dataframe of resampled physiological signals.
    """

    df_physio = df_physio.iloc[start:end, ~df_physio.columns.str.contains("Digital")]
    signals = signal.resample(df_physio.values, num=raw.times.shape[0], axis=0)
    return pd.DataFrame(signals, columns=["ecg", "gsr", "resp"])


def create_eeg_object(df_physio):
    """Return a resampled dataframe at the length of the eeg array

    Args:
        df_physio (pd.DataFrame): Dataframe containing physiological and digital channels.

    Returns:
        new_physio (mne.Raw) : Raw object containing ecg, gsr and respiration.
    """

    ch_names = df_physio.columns.str.upper().to_list()
    ch_types = df_physio.columns.to_list()

    info = mne.create_info(ch_names=ch_names, ch_types=ch_types, sfreq=SFREQ)
    new_physio = mne.io.RawArray(df_physio.values.T, info, verbose=False)
    new_physio.info["line_freq"] = 50

    return new_physio


def create_pupil(pup_file, log_file, raw, sub, cond, eeg_file):
    """Pipeline function that loads pupil data, find when triggers happened based on logs,
    resamples into EEG time and creates a pupil MNE object.

    Args:
        pup_file (Path): Path to pupil.csv file.
        log_file (Path): Path to log file.
        raw (mne.Object): Raw EEG object.
        sub (str): Subject ID.
        cond (str): Experimental condition (base,ex,sd).

    Returns:
        new_pupil (mne.Raw): Raw file with pupil signal.
    """
    # load pupil data
    df_eye = load_pupil(pup_file, log_file, sub, cond)
    # find pupil indexes
    df_eye_sliced = find_pupil_indexes(df_eye, log_file, sub, cond, eeg_file)
    # fix eye time
    df = fix_eye(df_eye, raw)
    # create pupil object
    new_pupil = create_pupil_object(df)

    return new_pupil


def load_pupil(pup_file, log_file, sub, cond):
    """Load pupil csv and do some cleaning

    Args:
        pup_file (Path): Path to pupil data.

    Returns:
        df_eye (pd.DataFrame) : Pupillometry dataframe.
    """
    # load data
    if isinstance(pup_file, list):
        df_eye = pd.concat(
            [pd.read_csv(file, sep=";", skiprows=1) for file in pup_file]
        )
    else:
        df_eye = pd.read_csv(pup_file, sep=";", skiprows=1)
    # clean names
    df_eye.columns = df_eye.columns.str.replace(" ", "")
    # drop duplicated columns
    df_eye = df_eye[~df_eye["timestamp"].duplicated(keep="first")]
    # reset index
    df_eye.reset_index(inplace=True)

    df_eye["timestamp"] = pd.to_datetime(
        df_eye["timestamp"], format="%d-%m-%Y %H:%M:%S.%f"
    )
    df_eye = df_eye[["timestamp", "pupildiameter", "eyelidsgap"]]
    return df_eye


def find_pupil_indexes(df_eye, log_file, sub, cond, eeg_file):
    """Extract segement of interest

    Args:
        df_eye (pd.DataFrame): Pupil dataframe
        log_file (Path): Path to log data
        sub (str): sub ID.
        cond (str) : Experimental condition (base,sd,ex).

    Returns:
        df_eye_sliced (pd.DataFrame) : Pupil dataframe.
    """

    _, _, pup_indx = create_behavioral_df(log_file, eeg_file, sub, cond)

    start_indx = np.argmin((abs(df_eye["timestamp"] - pup_indx[0])))
    end_indx = np.argmin((abs(df_eye["timestamp"] - pup_indx[1])))
    df_eye_sliced = df_eye.copy().iloc[start_indx:end_indx]
    df_eye_sliced.reset_index(inplace=True)

    return df_eye_sliced


def fix_eye(df_eye, raw):
    """Pupil was not acquired with equal gaps, fix that
    and resample at correct times.

    Args:
        df_eye (pd.DataFrame): Pupil dataframe


    Returns:
        df_eye_sliced (pd.DataFrame) : Pupil dataframe.
    """

    # create a time array of how data were sampled
    df_eye["time"] = (df_eye["timestamp"] - df_eye["timestamp"][0]).astype(int) / 1e9

    # create an array of how data SHOULD have been sampled
    new_time = np.linspace(
        df_eye["time"].iloc[0], df_eye["time"].iloc[-1], raw.times.shape[0]
    )

    # interpolate data into desired frequency and spacing
    flinear_eye = interpolate.interp1d(
        x=df_eye["time"], y=df_eye["pupildiameter"], kind="linear"
    )
    flinear_open = interpolate.interp1d(
        x=df_eye["time"], y=df_eye["eyelidsgap"], kind="linear"
    )

    correct_eye = flinear_eye(new_time)
    correct_open = flinear_open(new_time)

    df = pd.DataFrame({"eye": correct_eye, "open": correct_open})

    return df


def create_pupil_object(df):
    """Return an mne pupil object

    Args:
        correct_eye (np.array): Pupil timeseries.

    Returns:
        new_pupil (mne.Raw) : Raw object containing a pupil channel.
    """

    ch_names = ["pupil", "pupil_open"]
    ch_types = ["misc", "misc"]

    info = mne.create_info(ch_names=ch_names, ch_types=ch_types, sfreq=SFREQ)
    new_pupil = mne.io.RawArray(df.values.T, info, verbose=False)

    new_pupil.info["line_freq"] = 50

    return new_pupil


def make_eeg_events_tsv(raw, sub, cond):
    """Create BIDS events.tsv

    Args:
        raw (mne.Object): Raw object.
        sub (str): sub ID
        cond (str): Experimental condition (base,sd,ex).
    """
    df = raw.annotations.to_data_frame()
    df["onset"] = df["onset"].dt.time
    out_name = (
        SRC
        / sub
        / f"ses-{COND[cond]}"
        / "eeg"
        / f"{sub}_ses-{COND[cond]}_task-{TASK}_run_01_events.tsv"
    )

    df.to_csv(out_name, sep="\t", index=False)


def make_eeg_sidecar_json(raw, sub, cond):
    """Create BIDS eeg.json

    Args:
        raw (mne.Object): Raw object.
        sub (str): sub ID
        cond (str): Experimental condition (base,sd,ex).

    """
    out = {
        "TaskName": "Experience Sampling",
        "TaskDescription": "2 minutes of experience sample for 40 trials",
        "Instructions": "",
        "InstitutionName": "University of Liege",
        "SamplingFrequency": 500,
        "Manufacturer": "Brain Products",
        "ManufacturersModelName": "actiCHamp",
        "CapManufacturer": "EasyCap",
        "CapManufacturersModelName": "actiCAP 64 Ch Standard",
        "EEGChannelCount": 63,
        "EOGChannelCount": 0,
        "ECGChannelCount": 1,
        "EMGChannelCount": 0,
        "MiscChannelCount": 3,
        "TriggerChannelCount": 1,
        "PowerLineFrequency": 50,
        "EEGPlacementScheme": raw.ch_names,
        "EEGReference": "single electrode placed on Cz",
        "EEGGround": "single electrode placed  on AFz",
        "RecordingType": "continuous",
    }

    out_name = (
        SRC
        / sub
        / f"ses-{COND[cond]}"
        / "eeg"
        / f"{sub}_ses-{COND[cond]}_task-{TASK}_run_01_eeg.json"
    )

    with open(out_name, "w") as outfile:
        json_object = json.dumps(out, indent=2)
        outfile.write(json_object)


def make_eeg_channel_tsv(raw, sub, cond):
    """Create BIDS channels.tsv

    Args:
        raw (mne.Object): Raw object.
        sub (str): sub ID
        cond (str): Experimental condition (base,sd,ex).

    """
    df = pd.DataFrame(
        {
            "name": raw.ch_names,
            "type": raw.get_channel_types(),
            "units": "mV",
            "reference": np.r_[np.repeat("Cz", 63), ["V+", "na", "na", "na", "na"]],
        }
    )

    out_name = (
        SRC
        / sub
        / f"ses-{COND[cond]}"
        / "eeg"
        / f"{sub}_ses-{COND[cond]}_task-{TASK}_run_01_channels.tsv"
    )

    df.to_csv(out_name, sep="\t", index=False)


def make_eeg_electrode_tsv(raw, sub, cond):
    """Create BIDS electrodes.tsv

    Args:
        raw (mne.Object): Raw object.
        sub (str): sub ID
        cond (str): Experimental condition (base,sd,ex).

    """
    montage = raw.info.get_montage()
    channels = pd.DataFrame(
        montage.get_positions()["ch_pos"],
        columns=montage.get_positions()["ch_pos"].keys(),
    ).T
    channels.reset_index(inplace=True)
    channels.columns = ["name", "x", "y", "z"]
    new_row = {
        "name": ["ECG", "RSP", "GSR"],
        "x": ["NA", "NA", "NA"],
        "y": ["NA", "NA", "NA"],
        "z": ["NA", "NA", "NA"],
    }
    channels = pd.concat([channels, pd.DataFrame(new_row)], ignore_index=True)

    out_name = (
        SRC
        / sub
        / f"ses-{COND[cond]}"
        / "eeg"
        / f"{sub}_ses-{COND[cond]}_task-{TASK}_run_01_electrodes.tsv"
    )

    channels.to_csv(out_name, sep="\t", index=False)


def make_eeg_coods_json(raw, sub, cond):
    """Create BIDS coodinates.json

    Args:
        raw (mne.Object): Raw object.
        sub (str): sub ID
        cond (str): Experimental condition (base,sd,ex).

    """
    coords = {
        "IntendedFor": f"All .fif.gz files in {SRC}",
        "EEGCoordinateSystem": "CapTrak",
        "EEGCoordinateUnits": "mm",
        "EEGCoordinateSystemDescription": 'The X-axis goes from the left preauricular point (LPA) through the right preauricular point (RPA). The Y-axis goes orthogonally to the X-axis through the nasion (NAS). The Z-axis goes orthogonally to the XY-plane through the vertex of the head. This corresponds to a "RAS',
        "AnatomicalLandmarkCoordinates": {
            "NAS": [0.0, 0.09499999999999997, 0.0],
            "LPA": [-0.09499999999999997, 0.0, 0.0],
            "RPA": [0.09499999999999997, 0.0, 0.0],
        },
        "AnatomicalLandmarkCoordinateSystem": "CapTrak",
        "AnatomicalLandmarkCoordinateUnits": "mm",
    }

    out_name = (
        SRC
        / sub
        / f"ses-{COND[cond]}"
        / "eeg"
        / f"{sub}_ses-{COND[cond]}_task-{TASK}_run_01_coordsystem.json"
    )

    with open(out_name, "w") as outfile:
        json_object = json.dumps(coords, indent=2)
        outfile.write(json_object)


def make_sidecar(raw, sub, cond):
    """Pipeline for BIDS sidecar files

    Args:
        raw (mne.Object): Raw object.
        sub (str): sub ID
        cond (str): Experimental condition (base,sd,ex).

    """
    make_eeg_coods_json(raw, sub, cond)
    make_eeg_electrode_tsv(raw, sub, cond)
    make_eeg_channel_tsv(raw, sub, cond)
    make_eeg_sidecar_json(raw, sub, cond)


def create_annot_from_log(sub, cond):
    log_file = list(RAW.glob(f"{sub}/{cond}/*.log"))[0]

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

    if sub == "sub-019" and cond == "ex":
        resp = SUB_019_EX
        remap = {5: "q", 6: "w", 7: "e", 8: "r"}
        resp = [remap[x] for x in resp]
    if sub == "sub-023" and cond == "ex":
        resp = SUB_023_EX
        remap = {5: "q", 6: "w", 7: "e", 8: "r"}
        resp = [remap[x] for x in resp]

    # remove practice probe
    if cond == "base":
        probe = probe[1:]

    assert any(
        [
            x == 40
            for x in (len(onset), len(probe), len(trial_len), len(respT), len(resp))
        ]
    )
    df = pd.DataFrame(
        {
            "onset": onset,
            "probe": probe,
            "trial_len": trial_len,
            "respT": respT,
            "resp": resp,
        }
    )

    mapper = {"q": "SENS", "w": "MW", "e": "MB", "r": "SLEEP"}

    df["onset"] = pd.to_datetime(df["onset"], format="%Y-%m-%d %H:%M:%S,%f").astype(
        np.int64
    )
    df["probe"] = pd.to_datetime(df["probe"], format="%Y-%m-%d %H:%M:%S,%f").astype(
        np.int64
    )
    df["respT"] = pd.to_datetime(df["respT"], format="%Y-%m-%d %H:%M:%S,%f").astype(
        np.int64
    )
    initial_t = df["onset"][0]
    df["onset"] = (df["onset"] - initial_t) / 1e9
    df["probe"] = (df["probe"] - initial_t) / 1e9
    df["respT"] = (df["respT"] - initial_t) / 1e9
    onset = np.r_[
        df["onset"].astype(float).values,
        df["probe"].astype(float).values,
        df["respT"].astype(float).values,
    ]
    duration = np.r_[
        df["trial_len"].astype(float).values,
        [0 for x in range(df.shape[0])],
        [0 for x in range(df.shape[0])],
    ]
    description = np.r_[
        np.repeat("ExpSamp", 40),
        np.repeat("Probe", 40),
        df["resp"].replace(mapper).values,
    ]

    annot = mne.Annotations(
        onset=onset,  # in seconds
        duration=duration,  # in seconds, too
        description=description,
    )

    return annot
