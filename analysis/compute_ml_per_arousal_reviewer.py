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

from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# %%
start_time = time.time()
state = 2023
reviewer = True
# %%
marker_df = gather_all_markers(reduce=False, reviewer=reviewer)
marker_df = marker_df.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
marker_df = marker_df.loc[(marker_df["target"] != "SLEEP")]

# %%
# specify tuning parameters
configure_logging(level="DEBUG")

inner_cv = StratifiedKFold(n_splits=5, random_state=state, shuffle=True)
outer_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=state)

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


(out_name / "reviewer_0.1" / "dataframes").mkdir(exist_ok=True, parents=True)
(out_name / "reviewer_0.1" / "models").mkdir(exist_ok=True, parents=True)
(out_name / "reviewer_0.1" / "inspectors").mkdir(exist_ok=True, parents=True)

# %%
arousal_data = marker_df.loc[marker_df["cond"] == "base"]

creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["entropy", "gini"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    name="registered_brf",
)

scores, estimator, inspector = run_cross_validation(
    X=X,
    y="target",
    X_types=X_types,
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=arousal_data,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)
scores["model"] = "arousal_bRF_base"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores_.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_{scores['model'][0]}_trial_prediction_model.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_trial_prediction_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)

# %%
arousal_data = marker_df.loc[marker_df["cond"] == "sd"]

creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["entropy", "gini"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    name="registered_brf",
)

scores, estimator, inspector = run_cross_validation(
    X=X,
    y="target",
    X_types=X_types,
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=arousal_data,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)
scores["model"] = "arousal_bRF_SD"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores_.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_{scores['model'][0]}_trial_prediction_model.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_trial_prediction_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)

# %%
arousal_data = marker_df.loc[marker_df["cond"] == "ex"]

creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["entropy", "gini"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    name="registered_brf",
)

scores, estimator, inspector = run_cross_validation(
    X=X,
    y="target",
    X_types=X_types,
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=arousal_data,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)
scores["model"] = "arousal_bRF_ex"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores_.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_{scores['model'][0]}_trial_prediction_model.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_trial_prediction_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)
# %%
