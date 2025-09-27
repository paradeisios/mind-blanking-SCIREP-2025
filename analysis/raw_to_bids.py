# %%
from lib.utils import *
from lib.constants import *
from lib.bids_converter import *

import time
import mne

from argparse import ArgumentParser
from pathlib import Path

import warnings

warnings.filterwarnings("ignore")

# %%
start_time = time.time()

default_raw_path = "/data/project/mb_arousal/raw/"
default_bids_path = "/data/project/mb_arousal/dataset/"

# %%
parser = ArgumentParser(description="Convert raw to BIDS")

parser.add_argument(
    "--subject", metavar="sub", nargs=1, type=str, help="Subject to convert."
)

parser.add_argument(
    "--session", metavar="ses", nargs=1, type=str, help="Session to convert."
)
parser.add_argument(
    "--raw_path",
    metavar="path",
    nargs=1,
    type=str,
    help="Path with the raw data.",
    default=default_raw_path,
)

parser.add_argument(
    "--bids_path",
    metavar="path",
    nargs=1,
    type=str,
    help="Path with the bids data.",
    default=default_bids_path,
)

args = parser.parse_args()
raw_path = args.raw_path
bids_path = args.bids_path
subject = args.subject
session = args.session

if isinstance(raw_path, list):
    raw_path = raw_path[0]

if isinstance(bids_path, list):
    bids_path = bids_path[0]

if isinstance(subject, list):
    subject = subject[0]

if isinstance(session, list):
    session = session[0]

# %%
raw_path = Path(raw_path)
bids_path = Path(bids_path)

now = time.strftime("%Y_%m_%d_%H_%M_%S")
log_fname = bids_path / "logs" / f"{now}_{subject}_{session}_raw_to_bids.log"

mne.utils.set_log_file(log_fname)
configure_logging()
log_versions()
# %%

logger.info(f"Running {subject}, condition {COND[session]}")
logger.info(f"Loading data from {raw_path / subject / session}")

# load data
eeg_file = list(raw_path.glob(f"{subject}/{session}/eeg/*.vhdr"))
acq_file = list(raw_path.glob(f"{subject}/{session}/physio/*.acq"))
pup_file = list(raw_path.glob(f"{subject}/{session}/pupil/*.csv"))
log_file = list(raw_path.glob(f"{subject}/{session}/*.log"))

eeg_file = eeg_file[0] if len(eeg_file) < 2 else sorted(eeg_file)
acq_file = acq_file[0] if len(acq_file) < 2 else sorted(acq_file)
pup_file = pup_file[0] if len(pup_file) < 2 else sorted(pup_file)
log_file = log_file[0] if len(log_file) < 2 else sorted(log_file)

# create output folder
sub_out_dir = bids_path / subject / f"ses-{COND[session]}" / "eeg"
if not sub_out_dir.exists():
    sub_out_dir.mkdir(parents=True, exist_ok=True)

# convert log data
logger.info(f"Working on log data from  {log_file}")

df, behavioral_t, _ = create_behavioral_df(log_file, eeg_file, subject, session)
behavioral_path = (
    sub_out_dir / f"{subject}_ses-{COND[session]}_task-{TASK}_run_01_behavioral.tsv"
)
df.to_csv(
    path_or_buf=behavioral_path,
    sep="\t",
    index=False,
)
logger.info(f"Saving behavioral dataframe at {behavioral_path}")

# convert eeg data
logger.info(f"Working on EEG data from  {eeg_file}")
eeg_raw = create_eeg(eeg_file, subject, session)

# convert physio data
logger.info(f"Working on PHYSIOLOGY data from  {acq_file}")
physio_raw, physio_t = create_physio(acq_file, eeg_raw, subject, session)

# convert pupil data
logger.info(f"Working on PUPILLOMETRY data from  {pup_file}")
pupil_raw = create_pupil(pup_file, log_file, eeg_raw, subject, session, eeg_file)
# %%
eeg_raw.add_channels([physio_raw, pupil_raw])

out_name = sub_out_dir / f"{subject}_{COND[session]}_task-{TASK}_run_01_eeg.fif.gz"
logger.info(f"Saving new .fif.gz file at {out_name}")
eeg_raw.save(fname=out_name, overwrite=True)

logger.info(f"Saving BIDS sidecar files ...")
make_sidecar(eeg_raw, subject, session)

logger.info(f"Behavioral time (s): {behavioral_t}")
logger.info(f"EEG time (s): {eeg_raw.times[-1]}")
logger.info(f"Physio time (s): {physio_t}")

elapsed_time = time.time() - start_time
fmt_time = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))
logger.info(f"Elapsed time {fmt_time}")
logger.info("Running raw to BIDS pipeline done")
remove_file_logging()
