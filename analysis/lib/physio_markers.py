from .constants import *

import pandas as pd
import numpy as np

from scipy import signal

import neurokit2 as nk

from neurokit2.rsp.rsp_rrv import _rsp_rrv_formatinput, _rsp_rrv_time
from neurokit2.hrv.hrv_utils import _hrv_format_input
import mne

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def load_physio_series(raw, signal):
    """Generic IO for importing the requested timeseries

    Args:
        raw (mne.Raw): Raw object with physiological timeseries.
        signal (str): Requested signal.

    Returns:
        timeseries (np.array): Raw physiological timeseries.
    """

    return raw.copy().pick([signal]).get_data().reshape(-1)


def preprocess_ecg(ecg, sfreq=SFREQ):
    """Clean ECG (filter and smooth)

    Args:
        ecg (np.array): ECG timeseries.
        sfreq (float): Sampling frequency.

    Returns:
        clean_ecg (np.array): Cleaned ECG timeseries.
    """

    # apply notch filter at 0.05
    b, a = signal.iirnotch(w0=50.0, Q=0.005, fs=sfreq)
    ecg_filt = signal.filtfilt(b, a, ecg)

    # smooth
    clean_ecg = signal.savgol_filter(
        ecg_filt, window_length=51, polyorder=3, mode="nearest"
    )

    return clean_ecg


def gen_cardiac_markers(raw, sub, cond, html_report, reduce=False):
    """Pipeline function to create the ECG marker dataframe

    Args:
        raw (mne.Raw): Raw object with physiological timeseries.
        sub (str) : Sub ID.
        cond (str) : Experimental condition (base,ex,sd).
        html_report (bool) : Whether to create html report

    Returns:
        markers (pd.DataFrame): ECG marker dataframe.
    """
    # load cardiac
    ecg = load_physio_series(raw, "ECG")

    # clean cardiac
    clean_ecg = preprocess_ecg(ecg)

    # extract peaks
    signals, info = nk.ecg_peaks(clean_ecg, sampling_rate=SFREQ)

    # extract onsets
    onset_indx, end_indx = parse_events(raw)

    if reduce:
        onset_indx = (end_indx - (reduce * SFREQ)).astype(int)

    dfs = []
    # loop over trial and create dataframe
    for start, end in zip(onset_indx, end_indx):
        signal_segment = signals.iloc[start:end]
        ecg_markers = gather_ecg_markers(signal_segment)
        dfs.append(ecg_markers)

    df = pd.concat(dfs)
    # get markers of interest
    if reduce == 110:
        df = df[HEART_MARKERS]
    else:
        df = df[REDUCED_HEART_MARKERS]

    # make names prettier
    df = df.rename(columns={old: "_".join(["ECG", old]) for old in df.columns})
    # add info
    df = df.assign(**{"sub": sub, "cond": cond})

    if html_report:
        make_cardiac_report(raw, sub, cond)

    return df


def gather_ecg_markers(signals):
    """Create ecg markers

    Args:
        signals (pd.DataFrame): Dataframe with ECG_R_Peaks binary column.

    Returns:
        markers (pd.DataFrame): ECG marker dataframe.
    """

    markers = nk.hrv(signals, sampling_rate=SFREQ)
    markers["HR"] = nk.signal_rate(signals, sampling_rate=SFREQ).mean()

    return markers


def parse_events(raw):
    """Create indices of event onset and end

    Args:
        raw (mne.Raw): Raw MNE file.

    Returns:
        onset_indx (np.array): Indices of exp samp trial onset.
        end_indx (np.array): Indices of exp samp probe.
    """
    # load events
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    # find which numbers relate to keys of interest
    key_s, key_e = event_id["ExpSamp"], event_id["Probe"]
    # extract event indx
    onset_indx = events[events[:, -1] == key_s][:, 0]
    end_indx = events[events[:, -1] == key_e][:, 0]

    return onset_indx, end_indx


def make_cardiac_report(raw, sub, cond):
    """Create an html file containing raw and cleaned ECG, with peaks

    Args:
        raw (mne.Raw): Raw MNE file.
        sub (str) : Sub ID.
        cond (str) : Experimental condition (base,ex,sd).
    """
    ecg = load_physio_series(raw, "ECG")
    onset_indx, end_indx = parse_events(raw)

    time = np.arange(ecg.shape[0]) / 500
    clean_ecg = preprocess_ecg(ecg)
    signals, info = nk.ecg_peaks(ecg, sampling_rate=SFREQ)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=time, y=ecg, name="Raw ECG", line=dict(color="grey", width=2))
    )
    fig.add_trace(
        go.Scatter(
            x=time, y=clean_ecg, name="Clean ECG", line=dict(color="red", width=3)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=time[signals["ECG_R_Peaks"].astype(bool)],
            y=clean_ecg[signals["ECG_R_Peaks"].astype(bool)],
            name="R peaks",
            mode="markers",
        )
    )

    for ii, (start, ending) in enumerate(zip(onset_indx, end_indx)):
        fig.add_vrect(
            x0=time[start],
            x1=time[ending],
            annotation_text=f"Block {ii}",
            annotation_position="top left",
            fillcolor="yellow",
            opacity=0.25,
            line_width=0,
        )

    fig.update_layout(title="ECG")

    out_dir = DEST / "physio" / "report" / sub / f"ses-{COND[cond]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"{sub}_ses-{COND[cond]}_ecg_report.html", "a") as f:
        f.write(fig.to_html(full_html=False, include_plotlyjs="cdn"))


def gen_respiration_markers(raw, sub, cond, html_report, reduce=False):
    """Pipeline function to create the RSP marker dataframe

    Args:
        raw (mne.Raw): Raw object with physiological timeseries.
        sub (str) : Sub ID.
        cond (str) : Experimental condition (base,ex,sd).
        html_report (bool) : Whether to create html report
        reduce (bool) : Whether to reduce to final seconds

    Returns:
        markers (pd.DataFrame): RSP marker dataframe.
    """
    # load data
    rsp = load_physio_series(raw, "RESP")

    # load block indices
    onset_indx, end_indx = parse_events(raw)
    if reduce:
        onset_indx = (end_indx - (reduce * SFREQ)).astype(int)

    # clean rsp data
    clean_rsp = nk.rsp_clean(rsp, sampling_rate=SFREQ)

    # extract inhalation / exhalation
    signals, info = nk.rsp_peaks(clean_rsp, sampling_rate=SFREQ)

    # extract respiration rate
    resp_rate = nk.rsp_rate(clean_rsp, troughs=info, sampling_rate=SFREQ)

    # loop through indices and extract info
    dfs = []
    for start, end in zip(onset_indx, end_indx):
        rr_rate_segment = resp_rate[start:end]
        signals_segment = signals.iloc[start:end]
        clean_rsp_segment = clean_rsp[start:end]
        rsp_markers = gather_rsp_markers(
            rr_rate_segment, signals_segment, clean_rsp_segment, reduce=reduce
        )
        dfs.append(rsp_markers)

    df = pd.concat(dfs)
    # get markers of interest
    if reduce == 110 :
        df = df[RESPIRATION_METRICS]
    # make names prettier
    df = df.rename(columns={old: "_".join(["RSP", old]) for old in df.columns})
    # add info
    df = df.assign(**{"sub": sub, "cond": cond})

    if html_report:
        make_respiration_report(raw, sub, cond)

    return df


def gather_rsp_markers(resp_rate, signals, clean_rsp, reduce=False):
    """Create resp markers

    Args:
        resp_rate (np.array): Respiration rate.
        signals (pd.DataFrame): The samples at which the inhalation onsets occur. Dict returned by rsp_peaks()

    Returns:
        markers (pd.DataFrame): RESP marker dataframe.
    """
    if reduce == 110:
        markers = nk.rsp_rrv(resp_rate, troughs=signals, sampling_rate=SFREQ)
        markers["RR"] = resp_rate.mean()
    else:
        rr = resp_rate.mean()
        rr_std = resp_rate.std()
        rvt = nk.rsp_rvt(resp_rate, sampling_rate=SFREQ, method="harrison2021").mean()
        markers = pd.DataFrame([{"RR": rr, "RR_SD": rr_std, "RVT": rvt}])

    return markers


def make_respiration_report(raw, sub, cond):
    """Create an html file containing raw and cleaned RSP, with inhalation

    Args:
        raw (mne.Raw): Raw MNE file.
        sub (str) : Sub ID.
        cond (str) : Experimental condition (base,ex,sd).
    """
    rsp = load_physio_series(raw, "RESP")
    onset_indx, end_indx = parse_events(raw)

    time = np.arange(rsp.shape[0]) / 500
    clean_rsp = nk.rsp_clean(rsp, sampling_rate=SFREQ)
    signals, info = nk.rsp_peaks(clean_rsp, sampling_rate=SFREQ)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True)
    fig.add_trace(
        go.Scatter(
            x=time,
            y=rsp,
            name="Raw RSP",
            line=dict(color="grey", width=2),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=time,
            y=clean_rsp,
            name="Clean RSP",
            line=dict(color="grey", width=2),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time[signals["RSP_Troughs"].astype(bool)],
            y=clean_rsp[signals["RSP_Troughs"].astype(bool)],
            name="Peaks",
            mode="markers",
        ),
        row=2,
        col=1,
    )

    for ii, (start, ending) in enumerate(zip(onset_indx, end_indx)):
        fig.add_vrect(
            x0=time[start],
            x1=time[ending],
            annotation_text=f"Block {ii}",
            annotation_position="top left",
            fillcolor="yellow",
            opacity=0.25,
            line_width=0,
        )

    fig.update_layout(title="RSP")

    out_dir = DEST / "physio" / "report" / sub / f"ses-{COND[cond]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"{sub}_ses-{COND[cond]}_rsp_report.html", "a") as f:
        f.write(fig.to_html(full_html=False, include_plotlyjs="cdn"))


def gen_gsr_markers(raw, sub, cond, html_report, reduce=False):
    """Pipeline function to create the GSR marker dataframe

    Args:
        raw (mne.Raw): Raw object with physiological timeseries.
        sub (str) : Sub ID.
        cond (str) : Experimental condition (base,ex,sd).
        html_report (bool) : Whether to create QA html report
        reduce (bool) : Whether to reduce to final seconds
    Returns:
        markers (pd.DataFrame): GSR marker dataframe.
    """
    # load EDA
    gsr = load_physio_series(raw, "GSR")

    # pars events
    onset_indx, end_indx = parse_events(raw)
    if reduce:
        onset_indx = (end_indx - (reduce * SFREQ)).astype(int)
    # load bad gsr segments
    bads = load_bad_gsr_segments(sub, cond)

    # preprocess gsr
    clean_gsr = preprocess_gsr(gsr, bads)

    # create markers for whole timeseries
    components = nk.eda_phasic(clean_gsr, sampling_rate=SFREQ)
    signals, info = nk.eda_peaks(
        components["EDA_Tonic"], sampling_rate=SFREQ, amplitude_min=0.0001
    )

    dfs = []
    # loop over trial and create dataframe
    for start, end in zip(onset_indx, end_indx):
        gsr_segment = clean_gsr[start:end]
        components_segment = components.iloc[start:end]
        signals_segment = signals.iloc[start:end]
        gsr_markers = gather_gsr_markers(
            gsr_segment, components_segment, signals_segment
        )
        dfs.append(gsr_markers)

    df = pd.concat(dfs)

    if reduce != 110:
        df = df[REDUCED_GSR_MARKERS]
    # make names prettier
    df = df.rename(columns={old: "_".join(["GSR", old]) for old in df.columns})
    # add info
    df = df.assign(**{"sub": sub, "cond": cond})

    if html_report:
        make_gsr_report(raw, sub, cond)

    return df


def load_bad_gsr_segments(sub, cond):
    """Helper IO function to load bad GSR segments.

    Args:
        sub (str): Subject ID
        cond (str): Experimental condition

    Returns:
        df (pd.DataFrame):Dataframe with bad segments
    """
    # load file
    file = list((SRC / "utils" / "gsr").glob(f"{sub}_ses-{COND[cond]}*"))[0]
    df = pd.read_csv(file, skiprows=1)

    # clean names
    df.rename(columns={"# onset": "onset"}, inplace=True)
    df.columns = df.columns.str.replace(" ", "")

    df["onset"] = (df["onset"] * 500).astype(int)
    df["duration"] = (df["duration"] * 500).astype(int)

    return df


def nan_helper(arr):
    """Helper to handle indices and logical indices of NaNs.

    Args:

    Returns:
        nans (np.array):Logical indices of NaNs
        index (func): a function, with signature indices= index(logical_indices),
          to convert logical indices of NaNs to 'equivalent' indices
    """
    return np.isnan(arr), lambda z: z.nonzero()[0]

    return df


def preprocess_gsr(gsr, bads):
    """Preprocess pipeline function that removes bad segments, interpolates, low pass filters and smooths.

    Args:
        gsr (np.array) : Raw GSR signal
        bads (pd.DataFrame) : Dataframe with bad segment onset and duration

    Returns:
        gsr_interp_filt_smooth (np.array): Cleaned GSR signal
    """

    # interpolate bad segments
    gsr_interp = gsr.copy()
    for row in bads.iterrows():
        gsr_interp[row[1].onset : row[1].onset + row[1].duration] = np.nan
    nans, x = nan_helper(gsr_interp)
    gsr_interp[nans] = np.interp(x(nans), x(~nans), gsr_interp[~nans])

    # filter
    gsr_interp_filt = mne.filter.filter_data(
        gsr_interp, sfreq=SFREQ, l_freq=None, h_freq=0.1, verbose=False
    )

    # median smooth
    gsr_interp_filt_smooth = signal.medfilt(gsr_interp_filt, kernel_size=int(SFREQ) + 1)

    return gsr_interp_filt_smooth


def gather_gsr_markers(gsr, components, signals):
    """Create gsr markers

    Args:
        gsr (np.array): GSR signal.
        components (pd.DataFrame): Dataframe with decomposed phasic and tonic components.
        signals (pd.DataFrame): Dataframe with SCR events.

    Returns:
        markers (pd.DataFrame): GSR marker dataframe.
    """
    markers = nk.eda_sympathetic(gsr, sampling_rate=SFREQ, method="posada")
    markers.update(
        {
            "GSR": gsr.mean(),
            "CompTonic": components["EDA_Tonic"].mean(),
            "CompPhasic": components["EDA_Phasic"].mean(),
            "SCR_Peaks": signals["SCR_Peaks"].sum(),
        }
    )

    return pd.DataFrame([markers])


def make_gsr_report(raw, sub, cond):
    """Create an html file containing raw and cleaned GSR, with SCR peaks

    Args:
        raw (mne.Raw): Raw MNE file.
        sub (str) : Sub ID.
        cond (str) : Experimental condition (base,ex,sd).
    """
    gsr = load_physio_series(raw, "GSR")
    onset_indx, end_indx = parse_events(raw)

    time = np.arange(gsr.shape[0]) / 500
    # load bad gsr segments
    bads = load_bad_gsr_segments(sub, cond)

    # preprocess gsr
    clean_gsr = preprocess_gsr(gsr, bads)

    # create markers for whole timeseries
    components = nk.eda_phasic(clean_gsr, sampling_rate=SFREQ)
    signals, info = nk.eda_peaks(
        components["EDA_Tonic"], sampling_rate=SFREQ, amplitude_min=0.0001
    )

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True)

    fig.add_trace(
        go.Scatter(x=time, y=gsr, name="Raw EDA", line=dict(color="grey", width=2)),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=time,
            y=clean_gsr,
            name="Clean RSP",
            line=dict(color="grey", width=2),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time[[signals["SCR_Peaks"].astype(bool)]],
            y=clean_gsr[[signals["SCR_Peaks"].astype(bool)]],
            name="SCR peaks",
            mode="markers",
        ),
        row=2,
        col=1,
    )

    for ii, (start, ending) in enumerate(zip(onset_indx, end_indx)):
        fig.add_vrect(
            x0=time[start],
            x1=time[ending],
            annotation_text=f"Block {ii}",
            annotation_position="top left",
            fillcolor="yellow",
            opacity=0.25,
            line_width=0,
        )
    fig.update_layout(title="GSR")

    out_dir = DEST / "physio" / "report" / sub / f"ses-{COND[cond]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"{sub}_ses-{COND[cond]}_gsr_report.html", "a") as f:
        f.write(fig.to_html(full_html=False, include_plotlyjs="cdn"))


def gen_pupil_markers(raw, sub, cond, html_report, reduce=False):
    """Pipeline function to create the EYE marker dataframe

    Args:
        raw (mne.Raw): Raw object with physiological timeseries.
        sub (str) : Sub ID.
        cond (str) : Experimental condition (base,ex,sd).
        html_report (bool) : Whether to create html report

    Returns:
        markers (pd.DataFrame): EYE marker dataframe.
    """
    # load data
    # eye = load_physio_series(raw, "pupil")

    # # load block indices
    # onset_indx, end_indx = parse_events(raw)
    # if reduce:
    #     onset_indx = (end_indx - (reduce * SFREQ)).astype(int)

    # # preprocess eye data
    # _, blinks = preprocess_eye(eye)

    # # loop over trial and create dataframe
    # dfs = []
    # for start, end in zip(onset_indx, end_indx):
    #     try:
    #         s_ind = np.argwhere(blinks >= start)[0][0]
    #         e_ind = np.argwhere(blinks <= end)[-1][0]

    #         blink_segment = blinks[s_ind:e_ind]
    #         eye_markers = create_pupil_markers(blink_segment)
    #         dfs.append(eye_markers)
    #     except IndexError:
    #         dfs.append(
    #             pd.DataFrame(
    #                 [
    #                     {
    #                         "BlinkRate": 0,
    #                         "BlinkDuration": 0,
    #                         "BlinkVariability": 0,
    #                     }
    #                 ]
    #             )
    #         )

    # df = pd.concat(dfs)
    # # make names prettier
    # df = df.rename(columns={old: "_".join(["EYE", old]) for old in df.columns})
    # # add info
    # df = df.assign(**{"sub": sub, "cond": cond})

    # if html_report:
    #     make_eye_report(raw, sub, cond)

    # load data
    eye = load_physio_series(raw, "pupil_open")
    
    # find blinks
    blinks = find_blinks(eye)
    blinks = np.array(blinks)

    # # load block indices
    onset_indx, end_indx = parse_events(raw)
    if reduce:
        onset_indx = (end_indx - (reduce * SFREQ)).astype(int)

    dfs = []
    for start, end in zip(onset_indx, end_indx):

        eye_segment = eye[start:end]

        try:
            blink_s = np.where((blinks > start))[0][0]
            blink_e = np.where((blinks < end))[0][-1]
            blink_segment = blinks[blink_s:blink_e]
        except IndexError:
            blink_segment = []

        eye_markers = create_pupil_markers(blink_segment,eye_segment)
        
        dfs.append(eye_markers)
    
    df = pd.concat(dfs)
    # make names prettier
    df = df.rename(columns={old: "_".join(["EYE", old]) for old in df.columns})
    # add info
    df = df.assign(**{"sub": sub, "cond": cond})

    if html_report:
        make_eye_report(raw, sub, cond)
        
        


    return df



def preprocess_eye(eye):
    """Pipeline preprocessing for pupil timeseries
    1. Find blinks
    2. Correct blinks
    3. Interpolate
    4. Smooth
    5. Remove MAD values

    Args:
        eye (np.array) : Raw pupil

    Returns:
        interp_smooth_mad_eye (np.array):  Clean pupil
        corrected_blinks (2d np.array):  Corrected blinks
    """

    # find blinks
    blinks = find_blinks(eye)

    # extended blinks
    corrected_blinks = extend_blinks(blinks)

    # interpolate eye
    interp_eye = interpolate_eye(eye, corrected_blinks)

    # smooth eye
    interp_smooth_eye = smooth_eye(interp_eye, window_size=500)

    # remove MAD values
    interp_smooth_mad_eye = filter_MAD_values(interp_smooth_eye)

    return interp_smooth_mad_eye, corrected_blinks


def find_blinks(eye,tol=20):
    """Find start and end index of all pupils by examinig non-zero point of differences
    between current and next / previous value.

    Args:
        eye (np.array) : Raw pupil

    Returns:
        blinks (2d np.array):  Two column array with onsets and ends
    """

    # find when blinks start and end
    blinks_dur = np.argwhere(eye < tol).reshape(-1)
    onset_blink = np.argwhere(np.diff(np.r_[0, blinks_dur]) != 1).reshape(-1)
    end_blink = np.argwhere(np.diff(np.r_[blinks_dur, 0]) != 1).reshape(-1)

    # fix if start trial with closed eyes
    if onset_blink.shape[0] < end_blink.shape[0]:
        onset_blink = np.r_[0, onset_blink]

    # fix if eyes closed at end of trial
    elif onset_blink.shape[0] > end_blink.shape[0]:
        end_blink = np.r_[end_blink, eye.shape[0]]

    # aggregate onsets and end
    blinks = np.array([blinks_dur[onset_blink], blinks_dur[end_blink]]).T

    return blinks


def extend_blinks(blinks, extend_time=0.05):
    """Find where blinks last less than the required time and extend them.

    Args:
        blinks (2d np.array) : 2d array of blink onset and end
        extend_time (float) : how much time to extend blinks

    Returns:
        new_blinks (2d np.array):  Two column array with onsets and ends
    """
    # find by how many datapoints to extend data
    extend_time = int(SFREQ * extend_time)

    # new extended data
    blinks[:, 0] = blinks[:, 0] - extend_time
    blinks[:, 1] = blinks[:, 1] + extend_time

    # fix first indx
    if blinks[0, 0] < 0:
        blinks[0, 0] = 0

    mark_start = True
    mark_end = False
    new_blinks = []

    for ii, blink in enumerate(blinks):
        if ii == blinks.shape[0] - 1:
            end = blink[-1]
            new_blinks.append([start, end])

        else:
            if mark_start:
                start = blink[0]
                mark_start = False
                mark_end = True

            if ((blinks[ii + 1, 0] - blink[1]) > extend_time) and mark_end:
                end = blink[1]
                new_blinks.append([start, end])
                mark_start = True
                mark_end = False

    return new_blinks


def interpolate_eye(eye, corrected_blinks, method="linear"):
    """Interpolate blinks.

    Args:
        eye (np.array) : Pupil timeseries
        corrected_blinks (2d np.array) : 2d array of blink onset and end
        method (str) : How to interpolate

    Returns:
        interp_eye (np.array) : Linearly interpolated pupil timeseries
    """

    eye_copy = eye.copy()

    for blink in corrected_blinks:
        eye_copy[blink[0] : blink[1]] = np.nan

    if np.isnan(eye_copy[0]):
        eye_copy[0] = np.nanmean(eye_copy)

    return pd.Series(eye_copy).interpolate(method=method).values


def smooth_eye(eye, window_size=500):
    """Smooth.

    Args:
        eye (np.array) : Pupil timeseries
        window_size (int) : Size of filter

    Returns:
        smooth_eye (np.array) : Smoothed pupil timeseries
    """
    return np.convolve(eye, np.ones(window_size), "valid") / window_size


def filter_MAD_values(eye, n=16):
    """Find dilation speed outliers.

    Args
        pupil (np.array) : Pupil timeseries
        n (int) : constant of threshold scaling based on Kret et al, 2018

    Returns
        mad_removed_pupil (np.array) : mad removed pupil array
    """

    # add time
    time = np.arange(eye.shape[0])

    # calculate dilations speed at each sample point
    dilf = (eye[1:] - eye[:-1]) / (time[1:] - time[:-1])
    dilb = (eye[:-1] - eye[1:]) / (time[:-1] - time[1:])
    dil = np.array([np.r_[np.nan, dilf], np.r_[dilb, np.nan]]).T

    dilation_speed = np.nanmax(np.abs(dil), axis=1)

    # calculate maximun absolute deviation
    mad = np.median(np.abs(dilation_speed - np.median(dilation_speed)))

    # calculate threshold
    thresh = np.median(dilation_speed) + (n * mad)

    # find bad timepoint

    eye[dilation_speed > thresh] = np.nan

    if np.isnan(eye[0]):
        eye[0] = np.mean(eye)

    return pd.Series(eye).interpolate(method="linear").values


def create_pupil_markers(blinks,eye):
    """Create eye dataframe.

    Args
        corrected_blinks (2d np.array) : 2d array of blink onset and end

    Returns
        df (pd.DataFrame) : Dataframe with eye markers
    """

    if len(blinks)>=2:

        markers = {
            "BlinkRate": len(blinks) / eye.shape[0] ,
            "BlinkDuration": np.diff(blinks, axis=1).mean(),
            "BlinkVariability": np.diff(blinks, axis=1).std(),
        }

    elif len(blinks)==1:
        
        markers = {
            "BlinkRate": len(blinks) / eye.shape[0] ,
            "BlinkDuration": np.diff(blinks, axis=1).mean(),
            "BlinkVariability": 0,
        }

    else:

        markers = {
            "BlinkRate":0,
            "BlinkDuration": 0,
            "BlinkVariability": 0,
        }

    markers.update({"EyeOpeness": eye.mean(),
            "EyeOpenessVar" : eye.std(),
            "PERCLOS70" : (eye.max()*.3 > eye).mean(),
            "PERCLOS80" : (eye.max()*.2 > eye).mean()})

    return pd.DataFrame([markers])


def make_eye_report(raw, sub, cond):
    """Create an html file containing raw and cleaned EYE, with blocks of blinks

    Args:
        raw (mne.Raw): Raw MNE file.
        sub (str) : Sub ID.
        cond (str) : Experimental condition (base,ex,sd).
    """
    # load data
    eye = load_physio_series(raw, "pupil")

    # load block indices
    onset_indx, end_indx = parse_events(raw)

    # preprocess eye data
    clean_eye, blinks = preprocess_eye(eye)

    time = np.arange(eye.shape[0]) / 500

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True)

    fig.add_trace(
        go.Scatter(x=time, y=eye, name="Raw EYE", line=dict(color="grey", width=2)),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=time,
            y=clean_eye,
            name="Clean EYE",
            line=dict(color="grey", width=2),
        ),
        row=2,
        col=1,
    )

    for ii, (start, ending) in enumerate(zip(onset_indx, end_indx)):
        fig.add_vrect(
            x0=time[start],
            x1=time[ending],
            annotation_text=f"Block {ii}",
            annotation_position="top left",
            fillcolor="yellow",
            opacity=0.25,
            line_width=0,
        )

    # for blink in blinks:
    #     fig.add_vrect(
    #         x0=time[blink[0]],
    #         x1=time[blink[1]],
    #         fillcolor="blue",
    #         opacity=0.7,
    #         line_width=0,
    #     )
    fig.update_layout(title="EYE")

    out_dir = DEST / "physio" / "report" / sub / f"ses-{COND[cond]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"{sub}_ses-{COND[cond]}_eye_report.html", "a") as f:
        f.write(fig.to_html(full_html=False, include_plotlyjs="cdn"))
