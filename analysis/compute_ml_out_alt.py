# %%
from lib.utils import *
from lib.constants import *
from lib.ml import *

import time
import pickle


from julearn import run_cross_validation
from julearn.pipeline import PipelineCreator
from julearn.utils import configure_logging
from julearn.scoring import register_scorer
from imblearn.ensemble import BalancedRandomForestClassifier

from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from sklearn.metrics import make_scorer

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# %%
start_time = time.time()
state = 2023

# %%
marker_df = gather_all_markers(reduce=False)
marker_df = marker_df.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
marker_df = marker_df.loc[(marker_df["target"] != "SLEEP")]

# %%
# specify tuning parameters
configure_logging(level="DEBUG")

inner_cv = StratifiedKFold(n_splits=5, random_state=state, shuffle=True)
outer_cv = RepeatedStratifiedGroupKFold(n_splits=5, n_repeats=10, random_state=state)

search_params = {
    "kind": "grid",
    "cv": inner_cv,  # to speed up the example
    "scoring": "f1",
}

scoring_metrics = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]

X = ["EEG.*", "ECG.*", "RSP.*", "GSR.*", "EYE.*"]
X_types = {x.split(".")[0]: [x] for x in X}

out_name = DEST / "ml"
out_name.mkdir(exist_ok=True, parents=True)

# %%
# register all custom scorers
register_scorer(scorer_name="custom_f1", scorer=make_scorer(custom_f1))
register_scorer(scorer_name="custom_recall", scorer=make_scorer(custom_recall))
register_scorer(scorer_name="custom_precision", scorer=make_scorer(custon_precision))
register_scorer(scorer_name="custom_roc_auc", scorer=make_scorer(custom_roc_auc))
register_scorer(
    scorer_name="custom_balanced_acc", scorer=make_scorer(custom_balanced_acc)
)

outlier_search_params = {
    "kind": "grid",
    "cv": inner_cv,  # to speed up the example
    "scoring": custom_balanced_acc_cv,
}

outlier_metrics = [
    "custom_recall",
    "custom_precision",
    "custom_f1",
    "custom_roc_auc",
    "custom_balanced_acc",
]

# %%
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    IsolationForest(contamination=0.1, n_jobs=-1, random_state=state),
    max_features=[5, 10, 15],
    max_samples=["auto", 2500, 3000, 3500],
    name="registered_isolation_forest",
)
scores, estimator, inspector = run_cross_validation(
    X=X,
    y="target",
    X_types=X_types,
    scoring=outlier_metrics,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=outlier_search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
    groups="sub",
)


scores = scores.rename(
    columns={
        "test_custom_recall": "test_recall",
        "train_custom_recall": "train_recall",
        "test_custom_precision": "test_precision",
        "train_custom_precision": "train_precision",
        "test_custom_f1": "test_f1",
        "train_custom_f1": "train_f1",
        "test_custom_roc_auc": "test_roc_auc",
        "train_custom_roc_auc": "train_roc_auc",
        "test_custom_balanced_acc": "test_balanced_accuracy",
        "train_custom_balanced_acc": "train_balanced_accuracy",
    }
)

scores["model"] = "IF"
scores.to_csv(
    out_name / "dataframes" / f"{scores['model'][0]}_subject_prediction_scores_alt.csv"
)

with open(
    out_name / "models" / f"{scores['model'][0]}_subject_prediction_model_alt.pkl", "wb"
) as f:
    pickle.dump(estimator, f)

with open(
    out_name / "inspectors" / f"{scores['model'][0]}_subject_prediction_inspector_alt.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)


# %%
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    OneClassSVM(),
    kernel=["poly", "rbf", "sigmoid"],
    gamma=[1e-6,1e-5,1e-4, 1e-3, 1e-2],
    coef0=[
        1e-12,
        1e-11,
        1e-10,
        1e-9,
        1e-8,
        1e-7,
        1e-6,
        1e-5
    ],
    nu=[0.3, 0.5,0.7, 0.9],
    name="registered_oneclass_svm",
)
scores, estimator, inspector = run_cross_validation(
    X=X,
    y="target",
    X_types=X_types,
    scoring=outlier_metrics,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=outlier_search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
    groups="sub",
)

scores = scores.rename(
    columns={
        "test_custom_recall": "test_recall",
        "train_custom_recall": "train_recall",
        "test_custom_precision": "test_precision",
        "train_custom_precision": "train_precision",
        "test_custom_f1": "test_f1",
        "train_custom_f1": "train_f1",
        "test_custom_roc_auc": "test_roc_auc",
        "train_custom_roc_auc": "train_roc_auc",
        "test_custom_balanced_acc": "test_balanced_accuracy",
        "train_custom_balanced_acc": "train_balanced_accuracy",
    }
)

scores["model"] = "OneSVM"
scores.to_csv(
    out_name / "dataframes" / f"{scores['model'][0]}_subject_prediction_scores_alt.csv"
)

with open(
    out_name / "models" / f"{scores['model'][0]}_subject_prediction_model_alt.pkl", "wb"
) as f:
    pickle.dump(estimator, f)

with open(
    out_name / "inspectors" / f"{scores['model'][0]}_subject_prediction_inspector_alt.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)