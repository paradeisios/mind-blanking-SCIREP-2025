# %%
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SRC = Path("/data/project/mb_arousal/dataset/utils/")
# %%
bads = list(SRC.glob("eeg/*/*/*bad_epochs.txt*"))
# %%
ses_removed = []
good_epochs = 0

for txt in bads:
    epochs = []

    with open(txt) as file:
        for line in file:
            epochs.append(int(line.replace("/n", "")))

        epochs = np.array(epochs)

        total_bad = 0

        for ii in range(40):
            start = ii * 22
            end = ii * 22 + 21

            if ((epochs >= start) & (epochs <= end)).any():
                total_bad += 1
            else:
                good_epochs += 1

    ses_removed.append(total_bad)

print(f"Total sessions discarded {(np.array(ses_removed) > 20).sum()}")
print(f"Total clean epochs {good_epochs}")

# %%
