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

if reviewer:

    (out_name / "reviewer_0.1" / "dataframes").mkdir(exist_ok=True, parents=True)
    (out_name / "reviewer_0.1" / "models").mkdir(exist_ok=True, parents=True)
    (out_name / "reviewer_0.1" / "inspectors").mkdir(exist_ok=True, parents=True)

else:
    (out_name / "dataframes").mkdir(exist_ok=True, parents=True)
    (out_name / "models").mkdir(exist_ok=True, parents=True)
    (out_name / "inspectors").mkdir(exist_ok=True, parents=True)


# %%
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    "svm",
    C=[1e-8, 1e-5, 1e-2, 1e1, 1e2],
    gamma=[1e-1, 1e1, 2e1, 3e1, 4e1],
    kernel=["poly", "rbf", "sigmoid"],
    name="registered_svm",
)

scores, estimator, inspector = run_cross_validation(
    X=X,
    y="target",
    X_types=X_types,
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    seed=state,
)
scores["model"] = "SVM"

scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_trial_prediction_model.pkl",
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
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    "rf",
    n_estimators=100,
    criterion=["entropy", "gini"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    n_jobs=-1,
    name="registered_rf",
    random_state=state,
)

scores, estimator, inspector = run_cross_validation(
    X=X,
    y="target",
    X_types=X_types,
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)
scores["model"] = "RF"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_trial_prediction_model.pkl",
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
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    "et",
    n_estimators=100,
    criterion=["entropy", "gini"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    n_jobs=-1,
    name="registered_et",
    random_state=state,
)

scores, estimator, inspector = run_cross_validation(
    X=X,
    y="target",
    X_types=X_types,
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)
scores["model"] = "ET"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_trial_prediction_model.pkl",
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
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["gini", "entropy"],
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
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)
scores["model"] = "bRF"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_trial_prediction_model.pkl",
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
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    "dummy",
    strategy="stratified",
    name="dummy",
)

scores, estimator, inspector = run_cross_validation(
    X=X,
    y="target",
    X_types=X_types,
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)
scores["model"] = "DUMMY"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_trial_prediction_model.pkl",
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
    "scoring": custom_f1_cv,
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
    max_features=[10, 30, 50],
    max_samples=["auto", 1, 10, 100, 1000],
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
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_trial_prediction_model.pkl",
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

creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    OneClassSVM(),
    kernel=["poly", "rbf", "sigmoid"],
    gamma=[1e-1, 1e1, 2e1, 3e1, 4e1],
    coef0=[1e-8, 1e-5, 1e-2, 1e1, 1e2],
    nu=[0.7, 0.9],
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
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_trial_prediction_model.pkl",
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
# EEG
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["gini", "entropy"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    name="brf_eeg",
)

scores, estimator, inspector = run_cross_validation(
    X=["EEG.*"],
    y="target",
    X_types={"EEG": ["EEG.*"]},
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)

scores["model"] = "bRF_EEG"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_feature_combination_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_feature_combination_estimator.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_feature_combination_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)

# %%
# all physio
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["gini", "entropy"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    name="brf_body",
)

scores, estimator, inspector = run_cross_validation(
    X=["ECG.*", "EYE.*", "RSP.*", "GSR.*"],
    y="target",
    X_types={"ECG": ["ECG.*"], "EYE": ["EYE.*"], "GSR": ["GSR.*"], "RSP": ["RSP.*"]},
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)

scores["model"] = "bRF_BODY"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_feature_combination_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_feature_combination_estimator.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_feature_combination_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)

# %%
# ECG
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["gini", "entropy"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    name="brf_ecg",
)

scores, estimator, inspector = run_cross_validation(
    X=["ECG.*"],
    y="target",
    X_types={"ECG": ["ECG.*"]},
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)

scores["model"] = "bRF_ECG"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_feature_combination_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_feature_combination_estimator.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_feature_combination_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)
# %%
# EYE
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["gini", "entropy"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    name="brf_eye",
)

scores, estimator, inspector = run_cross_validation(
    X=["EYE.*"],
    y="target",
    X_types={"EYE": ["EYE.*"]},
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)

scores["model"] = "bRF_EYE"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_feature_combination_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_feature_combination_estimator.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_feature_combination_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)

# %%
# GSR
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["gini", "entropy"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    name="brf_gsr",
)

scores, estimator, inspector = run_cross_validation(
    X=["GSR.*"],
    y="target",
    X_types={"GSR": ["GSR.*"]},
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)

scores["model"] = "bRF_GSR"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_feature_combination_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_feature_combination_estimator.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_feature_combination_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)

# %%
# RSP
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["gini", "entropy"],
    max_depth=np.array([2, 5, 15, 30, 40, 60]),
    min_samples_split=np.arange(2, 18, 5),
    max_features=np.array([2, 5, 15, 30, 40, 60]),
    name="brf_rsp",
)

scores, estimator, inspector = run_cross_validation(
    X=["RSP.*"],
    y="target",
    X_types={"RSP": ["RSP.*"]},
    scoring=METRICS,
    pos_labels=["MB"],
    cv=outer_cv,
    data=marker_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)

scores["model"] = "bRF_RSP"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_feature_combination_scores.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_feature_combination_estimator.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_feature_combination_inspector.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)

# %%
marker_df = gather_all_markers(reduce=False, reviewer=True)
marker_df = marker_df.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
marker_df = marker_df.loc[(marker_df["target"] != "SLEEP")]


# %%r
keep_mask = marker_df.columns.str.startswith("EEG") | marker_df.columns.str.contains(
    "|".join(["sub", "cond", "target"])
)

# permute indices
perm_indx = np.random.permutation(range(marker_df.shape[0]))

# slice non eeg but permuted
physio_df = (
    marker_df.loc[:, ~keep_mask].sample(frac=1, random_state=42).reset_index(drop=True)
)

egg_perm_body_df = marker_df.copy()
egg_perm_body_df.loc[:, ~keep_mask] = physio_df

# %%
creator = PipelineCreator(problem_type="classification", apply_to="*")
creator.add("zscore")
creator.add(
    BalancedRandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=state),
    criterion=["gini", "entropy"],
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
    data=egg_perm_body_df,
    model=creator,
    search_params=search_params,
    return_estimator="all",
    return_inspector=True,
    return_train_score=True,
    n_jobs=-1,
    verbose=50,
    seed=state,
)
scores["model"] = "bRF_shuffled"
scores.to_csv(
    out_name
    / "reviewer_0.1"
    / "dataframes"
    / f"{scores['model'][0]}_trial_prediction_scores_shuffled.csv"
)

with open(
    out_name
    / "reviewer_0.1"
    / "models"
    / f"{scores['model'][0]}_trial_prediction_model_shuffled.pkl",
    "wb",
) as f:
    pickle.dump(estimator, f)

with open(
    out_name
    / "reviewer_0.1"
    / "inspectors"
    / f"{scores['model'][0]}_trial_prediction_inspector_shuffled.pkl",
    "wb",
) as f:
    pickle.dump(inspector, f)

# %%
