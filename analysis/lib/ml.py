# %%
from .constants import *
import pandas as pd
import numpy as np

from pathlib import Path

from julearn.pipeline import PipelineCreator
from julearn.scoring import register_scorer

from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
)

from sklearn.model_selection._split import _RepeatedSplits
from sklearn.model_selection import StratifiedGroupKFold


import statsmodels.stats.api as sms

# %%


def gather_session_df(sub, cond, reduce=False, reviewer=True):
    if not reduce:

        if reviewer:
            eeg_markers = list(
                DEST.glob(
                    f"eeg/markers/{sub}/{COND[cond]}/reviewer_0.1/sub-*_reduce_False_reviewer_0.1_eeg_markers.csv"
                )
            )[0]
        else:
            eeg_markers = list(
                DEST.glob(
                    f"eeg/markers/{sub}/{COND[cond]}/sub-*_reduce_False_eeg_markers.csv"
                )
            )[0]
        physio_markers = sorted(
            list(
                DEST.glob(f"physio/markers/{sub}/ses-{COND[cond]}/sub-*_reduce_110.csv")
            )
        )

    else:
        if reviewer:
            eeg_markers = list(
                DEST.glob(
                    f"eeg/markers/{sub}/{COND[cond]}/reviewer_0.1/sub-*_reduce_{reduce}_reviewer_0.1_eeg_markers.csv"
                )
            )[0]
        else:
            eeg_markers = list(
                DEST.glob(
                    f"eeg/markers/{sub}/{COND[cond]}/sub-*_reduce_{reduce}_eeg_markers.csv"
                )
            )[0]
        physio_markers = sorted(
            list(
                DEST.glob(
                    f"physio/markers/{sub}/ses-{COND[cond]}/sub-*_reduce_{reduce}.csv"
                )
            )
        )

    bad_epochs_file = list(SRC.glob(f"utils/eeg/{sub}/{COND[cond]}/*_bad_epochs.txt"))[
        0
    ]
    bad_epochs = []
    with open(bad_epochs_file) as file:
        for epoch in file:
            bad_epochs.append(int(epoch.replace("\n", "")))
    bad_epochs = np.array(bad_epochs)

    bads = []
    if not reduce:
        for ii in range(40):
            start = ii * 22
            end = ii * 22 + 21

            if ((bad_epochs >= start) & (bad_epochs <= end)).sum() >= 11:
                bads.append(ii)
    else:
        for ii in range(40):
            to_check = [(ii * 22 + 21) - reduction for reduction in range(reduce // 5)]
            if any(x in bad_epochs for x in to_check):
                bads.append(ii)

    target_file = list((SRC / sub / f"ses-{COND[cond]}" / "eeg").glob("*behavioral*"))[
        0
    ]
    target_df = pd.read_csv(target_file, sep="\t")
    eeg = pd.read_csv(eeg_markers)

    tmp = [eeg]
    for marker in physio_markers:
        tmp_df = pd.read_csv(marker)
        tmp_df = tmp_df.drop(columns=["sub", "cond"])
        tmp.append(tmp_df)

    sub_df = pd.concat(tmp, axis=1)
    sub_df = sub_df.assign(**{"sub": sub, "cond": cond})
    sub_df["target"] = target_df["resp"]

    if len(bads) > 0:
        sub_df = sub_df.drop(index=bads)

    return sub_df


def gather_all_markers(reduce, reviewer):
    """
    Helper function to load data

    Args:
        reduce (str): How much to reduce data

    Returns:
        df (pd.Dataframe): Dataframe of physio markers
    """

    sub_list = [
        "sub-001",
        "sub-002",
        "sub-003",
        "sub-005",
        "sub-006",
        "sub-007",
        "sub-008",
        "sub-009",
        "sub-011",
        "sub-012",
        "sub-013",
        "sub-014",
        "sub-015",
        "sub-016",
        "sub-017",
        "sub-018",
        "sub-019",
        "sub-020",
        "sub-021",
        "sub-022",
        "sub-023",
        "sub-024",
        "sub-025",
        "sub-026",
        "sub-027",
        "sub-028",
    ]

    dfs = []

    for sub in sub_list:
        for cond in COND.keys():
            tmp = gather_session_df(sub, cond, reduce=reduce, reviewer=reviewer)
            dfs.append(tmp)
    df = pd.concat(dfs)

    if reviewer:
        out_dir = DEST / "ml" / "dataframes" / "reviewer_0.1"
    else:
        out_dir = DEST / "ml" / "dataframes"

    out_dir.mkdir(exist_ok=True, parents=True)

    df.to_csv(out_dir / f"all_markers_reduce_{reduce}.csv", index=False)
    return df


from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
)


def custom_balanced_acc(y_true, y_pred):
    binary_predictions = (y_pred == -1).astype(int)
    balanced_acc = balanced_accuracy_score(y_true, binary_predictions)
    return balanced_acc


def custom_roc_auc(y_true, y_pred):
    binary_predictions = (y_pred == -1).astype(int)
    roc_auc = roc_auc_score(y_true, binary_predictions)
    return roc_auc


def custon_precision(y_true, y_pred):
    binary_predictions = (y_pred == -1).astype(int)
    precision = precision_score(y_true, binary_predictions)
    return precision


def custom_recall(y_true, y_pred):
    binary_predictions = (y_pred == -1).astype(int)
    recall = recall_score(y_true, binary_predictions)
    return recall


def custom_f1(y_true, y_pred):
    binary_predictions = (y_pred == -1).astype(int)
    f1 = f1_score(y_true, binary_predictions)
    return f1


def custom_f1_cv(estimator, X, y):
    y_pred = estimator.predict(X)
    binary_predictions = (y_pred == -1).astype(int)
    f1 = f1_score(y, binary_predictions)
    return f1


def custom_balanced_acc_cv(estimator, X, y):
    y_pred = estimator.predict(X)
    binary_predictions = (y_pred == -1).astype(int)
    balanced_acc = balanced_accuracy_score(y, binary_predictions)
    return balanced_acc


def make_pretty_results(df):
    models = []

    for model in df["model"].unique():
        tmp = df.loc[df["model"] == model]
        test_vals = [model]
        for test in ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]:
            scoring = np.round(tmp[f"test_{test}"].mean(), 2)
            scoring_ci = np.round(
                sms.DescrStatsW(tmp[f"test_{test}"]).tconfint_mean(), 2
            )
            test_vals.append(
                f"{str(scoring).lstrip('0')}, [{str(scoring_ci[0]).lstrip('0')}, {str(scoring_ci[1]).lstrip('0')}]"
            )
        models.append(test_vals)

    return pd.DataFrame(
        models,
        columns=[
            "Classifier",
            "Recall",
            "Precision",
            "F1",
            "ROC AUC",
            "Balanced Accuracy",
        ],
    )


# %%
class RepeatedStratifiedGroupKFold(_RepeatedSplits):
    def __init__(self, *, n_splits=5, n_repeats=10, random_state=None):
        super().__init__(
            StratifiedGroupKFold,
            n_repeats=n_repeats,
            random_state=random_state,
            n_splits=n_splits,
        )
