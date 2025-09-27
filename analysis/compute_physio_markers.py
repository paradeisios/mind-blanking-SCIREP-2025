# %%
from lib.utils import *
from lib.constants import *
from lib.physio_markers import *

import time
import mne

from argparse import ArgumentParser
from pathlib import Path

import warnings

warnings.filterwarnings("ignore")

# %%
start_time = time.time()

bids_path = SRC
out_path = DEST
# %%
parser = ArgumentParser(description="Convert raw to BIDS")

parser.add_argument(
    "--subject", metavar="sub", nargs=1, type=str, help="Subject to convert."
)

parser.add_argument(
    "--session", metavar="cond", nargs=1, type=str, help="Session to convert."
)

parser.add_argument(
    "--bids_path",
    metavar="path",
    nargs=1,
    type=str,
    help="Path with the raw data.",
    default=SRC,
)


parser.add_argument(
    "--out_path",
    metavar="path",
    nargs=1,
    type=str,
    help="Path with the raw data.",
    default=DEST,
)

parser.add_argument(
    "--report",
    metavar="report",
    nargs=1,
    type=bool,
    help="QA of preproccesing.",
    default=True,
)

parser.add_argument(
    "--reduce",
    metavar="reduce",
    nargs=1,
    type=int,
    help="Whether to reduce",
    default=0,
)

args = parser.parse_args()
subject = args.subject
cond = args.session
bids_path = args.bids_path
out_path = args.out_path
report = args.report
reduce = args.reduce

if isinstance(subject, list):
    subject = subject[0]

if isinstance(cond, list):
    cond = cond[0]

if isinstance(bids_path, list):
    bids_path = bids_path[0]

if isinstance(out_path, list):
    out_path = out_path[0]

if isinstance(report, list):
    report = report[0]

if isinstance(reduce, list):
    reduce = reduce[0]

# %%
bids_path = Path(bids_path)
out_path = Path(out_path)

reduce = 110 if reduce == 0 else reduce

out_dir = out_path / "physio" / "markers" / subject / f"ses-{COND[cond]}"
out_dir.mkdir(parents=True, exist_ok=True)

now = time.strftime("%Y_%m_%d_%H_%M_%S")
log_fname = out_dir / f"{now}_{subject}_{COND[cond]}_compute_physio_markers.log"

mne.utils.set_log_file(log_fname)
configure_logging()
log_versions()
# %%

logger.info(f"Running {subject}, condition {COND[cond]}")
logger.info(f"Loading data from {bids_path / subject / cond / 'eeg'}")

eeg_file = list(bids_path.glob(f"{subject}/ses-{COND[cond]}/eeg/*.fif.gz"))[0]

raw = mne.io.read_raw_fif(eeg_file, preload=True)

# %%
# create sub and cond cardiac features
logger.info(f"Extracting cardiac markers ...")
curr = time.time()

cardiac_markers = gen_cardiac_markers(
    raw, subject, cond, html_report=report, reduce=reduce
)

cardiac_markers.to_csv(
    path_or_buf=out_dir / f"{subject}_ses-{COND[cond]}_ecg_markers_reduce_{reduce}.csv",
    index=False,
)
elapsed_time = time.time() - curr
fmt_time = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))

logger.info("CARDIAC pipeline done!")
logger.info(f"Total time {fmt_time}.")
# %%
# create sub and cond respiratory features
logger.info(f"Extracting respiratory markers ...")
curr = time.time()

respiration_markers = gen_respiration_markers(
    raw, subject, cond, html_report=report, reduce=reduce
)

respiration_markers.to_csv(
    path_or_buf=out_dir / f"{subject}_ses-{COND[cond]}_rsp_markers_reduce_{reduce}.csv",
    index=False,
)
elapsed_time = time.time() - curr
fmt_time = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))

logger.info("RESPIRATION pipeline done!")
logger.info(f"Total time {fmt_time}.")

# %%
# create sub and cond eda features
logger.info(f"Extracting GSR markers ...")
curr = time.time()

gsr_markers = gen_gsr_markers(raw, subject, cond, html_report=report, reduce=reduce)

gsr_markers.to_csv(
    path_or_buf=out_dir / f"{subject}_ses-{COND[cond]}_gsr_markers_reduce_{reduce}.csv",
    index=False,
)

elapsed_time = time.time() - curr
fmt_time = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))

logger.info("GSR pipeline done!")
logger.info(f"Total time {fmt_time}.")
# %%
# create sub and cond pupil
logger.info(f"Extracting EYE markers ...")
curr = time.time()
eye_markers = gen_pupil_markers(raw, subject, cond, html_report=report, reduce=reduce)

eye_markers.to_csv(
    path_or_buf=out_dir / f"{subject}_ses-{COND[cond]}_eye_markers_reduce_{reduce}.csv",
    index=False,
)
elapsed_time = time.time() - curr
fmt_time = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))

logger.info("EYE pipeline done!")
logger.info(f"Total time {fmt_time}.")

elapsed_time = time.time() - start_time
fmt_time = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))
logger.info(f"Full PHYSIOLOGICAL pipeline time {fmt_time}")
logger.info("Running PHYSIOLOGICAL MARKER pipeline done")
remove_file_logging()
