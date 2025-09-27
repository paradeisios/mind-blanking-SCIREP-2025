# %%
from lib.utils import *
from lib.constants import *
from lib.eeg_markers import *

import time
import mne
import pandas as pd
import nice
from argparse import ArgumentParser
from pathlib import Path

import warnings

warnings.filterwarnings("ignore")

# %%
start_time = time.time()
# %%
parser = ArgumentParser(description="Conver raw to BIDS")

parser.add_argument(
    "--subject", metavar="sub", nargs=1, type=str, help="Subject to convert."
)

parser.add_argument(
    "--session", metavar="cond", nargs=1, type=str, help="Session to convert."
)

parser.add_argument(
    "--res_path",
    metavar="path",
    nargs=1,
    type=str,
    help="Path with the epoched data.",
    default=DEST,
)

parser.add_argument(
    "--reduce",
    metavar="int",
    nargs=1,
    type=int,
    help="How much to reduce data.",
    default=0,
)


args = parser.parse_args()
subject = args.subject
cond = args.session
res_path = args.res_path
reduce = args.reduce


if isinstance(subject, list):
    subject = subject[0]

if isinstance(cond, list):
    cond = cond[0]

if isinstance(res_path, list):
    res_path = res_path[0]

if isinstance(reduce, list):
    reduce = reduce[0]

# %%
res_path = Path(res_path)
reduce = False if reduce == 0 else reduce

now = time.strftime("%Y_%m_%d_%H_%M_%S")
log_fname = res_path / f"{now}_{subject}_compute_physio_markers.log"

mne.utils.set_log_file(log_fname)
configure_logging()
log_versions()


# %%
logger.info(f"Running {subject}, condition {COND[cond]}")
logger.info(f"Loading data from {res_path / subject / cond / 'eeg'}")

epoched_file = list(
    res_path.glob(
        f"eeg/preprocess/{subject}/{COND[cond]}/reviewer_0.1/*_preprocessed-epo.fif.gz"
    )
)[0]

epochs = mne.read_epochs(epoched_file, preload=True)
# %%
dfs = []
for trial in range(len(epochs.event_id)):
    logger.info(f"Running trial {trial+1}")
    mc = get_markers()

    try:
        if reduce == 0:
            mc.fit(epochs[f"t{trial+1}"])
        else:
            mc.fit(epochs[f"t{trial+1}"][-(reduce // 2) :])

        reductions = get_reductions()
        scalars = mc.reduce_to_scalar(reductions)
        df = pd.DataFrame([scalars], columns=mc.scalar_names())
    except ValueError:
        df = pd.DataFrame([np.zeros(len(mc.scalar_names()))], columns=mc.scalar_names())

    dfs.append(df)

# %%
df = pd.concat(dfs)
df = df.rename(columns={old: "_".join(["EEG", old]) for old in df.columns})

out_name = DEST / "eeg" / "markers" / subject / COND[cond] / "reviewer_0.1"

out_name.mkdir(exist_ok=True, parents=True)

df.to_csv(
    out_name / f"{subject}_{COND[cond]}_reduce_{reduce}_reviewer_0.1_eeg_markers.csv",
    index=False,
)
# %%
