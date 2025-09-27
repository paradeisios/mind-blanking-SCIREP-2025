# %%
import os

os.chdir("..")
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

import shap
import pickle
from julearn.prepare import prepare_input_data
from julearn.inspect import preprocess

from lib.constants import *
from lib.ml import *

import arviz as az
from scipy.stats import gaussian_kde
from pathlib import Path

# %%
palette = sns.color_palette("colorblind")
sns.set_palette(palette)

modality_palette = {
    "EEG": palette[0],
    "GSR": palette[1],
    "EYE": palette[2],
    "ECG": "#ab271f",
    "RSP": "#AA4499",
}

renamer = {
    "bRF": "Balanced RF",
    "RF": "RF",
    "ET": "ET",
    "DUMMY": "Dummy",
    "SVM": "SVM",
    "IF": "IF",
    "OneSVM": "OC SVM",
}
SRC = Path("/data/project/mb_arousal")

save = True

reviewer = False

if reviewer:
    OUT = SRC / "results" / "behavioral" / "plots" / "reviewer_0.1"
else:
    OUT = SRC / "results" / "behavioral" / "plots"
OUT.mkdir(exist_ok=True, parents=True)


# %%
def recode_labels(array, renamer=renamer):
    return [renamer.get(value, value) for value in array]


def pretty_shap_df(model_path, df):

    # FORMAT THE DATA IN JULEARN STYLE
    X = ["EEG.*", "ECG.*", "RSP.*", "GSR.*", "EYE.*"]
    X_types = {x.split(".")[0]: [x] for x in X}

    # preprocess data
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    df_X, y, df_groups, X_types = prepare_input_data(
        X=X, y="target", df=df, pos_labels="MB", X_types=X_types, groups=None
    )
    df_preprocess = preprocess(
        model.best_estimator_,
        X=df_X.columns,
        data=df,
        until="zscore",
    )

    # MAKE COLUMNS BEAUTIFUL FOR FUTURE PLOTS
    new_names = []
    for name in df_X.columns:
        if name.startswith("EEG"):
            feature = name.split("/")[-1]
            domain = "".join([x for x in name.split("/")[-2] if x.isupper()])
            new_name = " ".join([domain, feature.title().replace("_", " ")])
            if new_name.endswith("n"):
                new_name = new_name[:-1] + new_name[-1].upper()
            if "Weighted" in new_name:
                new_name = "w" + " ".join(new_name.split(" ")[:-1])
            if "Summary" in new_name:
                new_name = new_name.split(" ")[-1].upper()

            new_names.append(new_name)
        else:
            feature = " ".join(name.split("_")[1:])
            new_names.append(feature)

    df_preprocess.columns = new_names

    # GET SHAPLEY VALUES
    explainer = shap.Explainer(model.best_estimator_[-1].model)
    shap_values = explainer(df_preprocess)

    # MAKE A SHAPLEY DATAFRAME IN CASE YOU NEED THE PLOT
    vals = shap_values[:, :, 0].values
    magnitude = np.abs(vals).mean(0)

    shap_df = pd.DataFrame(
        {
            "feature": df_X.columns,
            "shap": magnitude,
            "modality": [x.split("_")[0] for x in df_X.columns],
            "name": new_names,
        }
    )
    shap_df = shap_df.sort_values(by="shap", ascending=False)

    # CREATE A CLUSTERING OF THE DATA FOR SHAPLEY BARPLOT WITH CLUSTERING
    # clustering = shap.utils.hclust(df_preprocess, y)
    clustering = None

    return shap_df, explainer, shap_values, clustering


# %%

if reviewer:
    clf_path = DEST / "ml" / "reviewer_0.1" / "dataframes"
    mod_path = DEST / "ml" / "reviewer_0.1" / "models"
else:
    clf_path = DEST / "ml" / "dataframes"
    mod_path = DEST / "ml" / "models"

clfs_in = list(clf_path.glob("*_trial_prediction_scores.csv"))
brfs_in = list(clf_path.glob("bRF_*_feature_combination_scores.csv")) + list(
    clf_path.glob("bRF*_trial_prediction_scores.csv")
)

clfs_out = list(clf_path.glob("*_subject_prediction_scores.csv"))
# %%
f, a = plt.subplots(1, 2, figsize=(12, 5))
to_plot = "balanced_accuracy"

df_in = pd.concat([pd.read_csv(clf) for clf in clfs_in])


order = df_in.groupby("model")[f"test_{to_plot}"].mean().sort_values(ascending=False)
sns.swarmplot(
    data=df_in, x="model", y=f"test_{to_plot}", order=order.index, ax=a[0], size=5
)
a[0].set_ylabel(to_plot.replace("_", " ").title(), size=12)
a[0].set_xticklabels(recode_labels(order.index))
a[0].set_xlabel("")
a[0].set_title("Classifier evaluated on known subjects", size=14)
a[0].tick_params(axis="x", labelrotation=25)
a[0].tick_params(axis="both", labelsize=12)

a[0].annotate(
    "a",
    xy=(-0.1, 1.05),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

df_out = pd.concat([pd.read_csv(clf) for clf in clfs_out])


order = df_out.groupby("model")[f"test_{to_plot}"].mean().sort_values(ascending=False)

sns.swarmplot(
    data=df_out, x="model", y=f"test_{to_plot}", order=order.index, ax=a[1], size=5
)
a[1].set_ylabel("")
a[1].set_xticklabels(recode_labels(order.index))
a[1].set_xlabel("")
a[1].set_title("Classifier evaluated on unknown subjects", size=14)
a[1].tick_params(axis="x", labelrotation=25)
a[1].tick_params(axis="both", labelsize=12)

a[1].annotate(
    "b",
    xy=(-0.1, 1.05),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

f.tight_layout()

if save:
    f.savefig(OUT / "main_figure_06.png", dpi=600, bbox_inches="tight")

# %%
res = make_pretty_results(df_in)
if reviewer:
    out = DEST / "ml" / "reviewer_0.1" / "dataframes" / "classifier_comparison_out.csv"
else:
    out = DEST / "ml" / "dataframes" / "classifier_comparison_out.csv"

res.to_csv(out, index=False)

# %%
model_fname = mod_path / "bRF_trial_prediction_model.pkl"

marker_df = gather_all_markers(reduce=False, reviewer=reviewer)
marker_df = marker_df.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
marker_df = marker_df.loc[(marker_df["target"] != "SLEEP")]

shap_df, explainer, shap_values, clustering = pretty_shap_df(model_fname, marker_df)

# %%
f, a = plt.subplots(2, 2, figsize=(12, 8))
to_plot = "balanced_accuracy"

df = pd.concat([pd.read_csv(clf) for clf in brfs_in])
dummy = pd.read_csv(list(clf_path.glob("DUMMY*"))[0])
df = pd.concat([df, dummy])
df["name"] = [x.split("_")[-1] for x in df.model]
df["name"] = np.where(df["name"] == "bRF", "EEG+BODY", df["name"])

order = df.groupby("name")[f"test_{to_plot}"].mean().sort_values(ascending=False)

###########################################################
sns.swarmplot(data=df, x="name", y=f"test_{to_plot}", ax=a[0, 0], order=order.index)

a[0, 0].set_ylabel(to_plot.replace("_", " ").title())
a[0, 0].set_xlabel("")
a[0, 0].set_title("Performance on different feature combinations")

a[0, 0].annotate(
    "a",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

#########################################################
sns.barplot(
    x="shap",
    y="name",
    hue="modality",
    data=shap_df.head(10),
    palette=modality_palette,
    alpha=0.8,
    ax=a[0, 1],
)
a[0, 1].set_ylabel("")
a[0, 1].set_xlabel("")
a[0, 1].tick_params(which="both", labelsize=12)
a[0, 1].legend(fontsize=12)
a[0, 1].set_title("mean(|SHAP value|) (average impact on model output magnitude)")

a[0, 1].annotate(
    "b",
    xy=(-0.28, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

a[0, 1].spines["top"].set_visible(False)
a[0, 1].spines["right"].set_visible(False)

############################################################
# Plot on a[1, 0]
diff_brain_body = (
    df.query('model == "bRF"')["test_balanced_accuracy"]
    - df.query('model == "bRF_EEG"')["test_balanced_accuracy"]
)
hdi = az.hdi(diff_brain_body.values)
kde_x, kde_y = sns.kdeplot(diff_brain_body.values, ax=a[1, 0]).get_lines()[0].get_data()
mean_kde_value = gaussian_kde(diff_brain_body.values)(diff_brain_body.mean())

a[1, 0].fill_between(kde_x, kde_y, where=(kde_x > 0), color="blue", alpha=0.3)
a[1, 0].hlines(y=2, xmin=hdi[0], xmax=hdi[1], color="black", lw=2)
a[1, 0].axvline(x=0, color="grey", ls="--")
a[1, 0].scatter(
    diff_brain_body.mean(), mean_kde_value, color="red", s=300, marker="*", zorder=5
)
a[1, 0].set_title(
    f"Per fold BRAIN + BODY > BRAIN = {np.round((diff_brain_body > 0).mean(),2)}"
)
a[1, 0].set_xlabel("Balanced Accuracy")
a[1, 0].tick_params(which="both", labelsize=12)
a[1, 0].annotate(
    "c",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

y_jitter = np.random.normal(1, 0.1, size=len(diff_brain_body))
a[1, 0].scatter(diff_brain_body, y_jitter, color="red", alpha=0.4, s=50)

############################################################
# Plot on a[1, 1]
shuffled_file = list(clf_path.glob("*_trial_prediction_scores_shuffled.csv"))[0]
shuffled_df = pd.read_csv(shuffled_file)
diff_brain_body_shuffled = (
    df.query('model == "bRF"')["test_balanced_accuracy"]
    - shuffled_df.query('model == "bRF_shuffled"')["test_balanced_accuracy"]
)
hdi_shuffled = az.hdi(diff_brain_body_shuffled.values)
kde_x_shuffled, kde_y_shuffled = (
    sns.kdeplot(diff_brain_body_shuffled.values, ax=a[1, 1]).get_lines()[0].get_data()
)
mean_kde_value_shuffled = gaussian_kde(diff_brain_body_shuffled.values)(
    diff_brain_body_shuffled.mean()
)

a[1, 1].fill_between(
    kde_x_shuffled, kde_y_shuffled, where=(kde_x_shuffled > 0), color="blue", alpha=0.3
)
a[1, 1].hlines(y=2, xmin=hdi_shuffled[0], xmax=hdi_shuffled[1], color="black", lw=2)
a[1, 1].axvline(x=0, color="grey", ls="--")
a[1, 1].scatter(
    diff_brain_body_shuffled.mean(),
    mean_kde_value_shuffled,
    color="red",
    s=300,
    marker="*",
    zorder=5,
)
a[1, 1].set_title(
    f"Per fold BRAIN + BODY > BRAIN + shuffled BODY  = {np.round((diff_brain_body_shuffled > 0).mean(),2)}"
)
a[1, 1].set_xlabel("Balanced Accuracy")
a[1, 1].tick_params(which="both", labelsize=12)
a[1, 1].annotate(
    "d",
    xy=(-0.28, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

y_jitter = np.random.normal(1, 0.1, size=len(diff_brain_body_shuffled))
a[1, 1].scatter(diff_brain_body_shuffled, y_jitter, color="red", alpha=0.4, s=50)

f.tight_layout()

if save:
    f.savefig(OUT / "main_figure_07.png", dpi=600, bbox_inches="tight")

# %%
f = plt.figure(figsize=(12, 20))  # Adjust width and height as needed
shap.plots.beeswarm(shap_values[:, :, 0], max_display=57, plot_size=None, show=False)
plt.title("Dataset Partition: Full", fontsize=15)

if save:
    f.savefig(
        OUT / "supplimentary_shap_across_features.png", dpi=600, bbox_inches="tight"
    )
# %%
f, a = plt.subplots(1, 3, figsize=(10, 4))

arousal_models = list(mod_path.glob("arousal*.pkl"))

marker_df = gather_all_markers(reduce=False, reviewer=reviewer)
marker_df = marker_df.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
marker_df = marker_df.loc[(marker_df["target"] != "SLEEP")]

for ii, model_fname in enumerate(arousal_models):

    cond = model_fname.name.split("_")[2].lower()
    arousal_df = marker_df.loc[marker_df["cond"] == cond]
    shap_df, explainer, shap_values, clustering = pretty_shap_df(
        model_fname, arousal_df
    )

    sns.barplot(
        x="shap",
        y="name",
        hue="modality",
        data=shap_df.head(10),
        ax=a[ii],
        palette=modality_palette,
    )
    a[ii].set_xlabel("")
    a[ii].set_ylabel("")
    a[ii].tick_params(which="both", labelsize=12)
    a[ii].spines["top"].set_visible(False)
    a[ii].spines["right"].set_visible(False)
    a[ii].get_legend().remove()

for ii, letter in enumerate(["a", "b", "c"]):

    a[ii].annotate(
        letter,
        xy=(-0.7, 1.025),
        xycoords="axes fraction",
        annotation_clip=False,
        size="x-large",
        fontweight="bold",
    )

for ii, condition in enumerate(["Baseline", "Sleep Deprivation", "Post Exercise"]):
    a[ii].set_title(condition, size=14)

a[1].set_xlabel(
    "mean(|SHAP value|) (average impact on model output magnitude)", size=12
)
a[1].xaxis.labelpad = 20

labels = list(modality_palette.keys())
handles = [
    plt.Rectangle((0, 0), 1, 1, color=modality_palette[label]) for label in labels
]
a[1].legend(handles, labels)

f.tight_layout()

if save:
    f.savefig(OUT / "main_figure_08.png", dpi=600, bbox_inches="tight")

# %%

for ii, model_fname in enumerate(arousal_models):

    cond = model_fname.name.split("_")[2].lower()
    arousal_df = marker_df.loc[marker_df["cond"] == cond]
    shap_df, explainer, shap_values, clustering = pretty_shap_df(
        model_fname, arousal_df
    )

    f = plt.figure(figsize=(12, 20))  # Adjust width and height as needed
    shap.plots.beeswarm(
        shap_values[:, :, 0], max_display=57, plot_size=None, show=False
    )
    plt.title(f"Dataset Partition: {COND[cond]}", fontsize=15)

    if save:
        f.savefig(
            OUT / f"supplimentary_shap_across_{COND[cond]}.png",
            dpi=600,
            bbox_inches="tight",
        )

# %%
arousal_in = pd.concat([pd.read_csv(x) for x in list(clf_path.glob("arousal_*.csv"))])
# %%
brfs_reduced = [
    x for x in list(clf_path.glob("bRF*scores_reduced.csv")) if "subject" not in x.name
]

model_fname = mod_path / "bRF_trial_prediction_model_reduced.pkl"

marker_df = gather_all_markers(reduce=10, reviewer=reviewer)
marker_df = marker_df.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
marker_df = marker_df.loc[(marker_df["target"] != "SLEEP")]

shap_df, explainer, shap_values, clustering = pretty_shap_df(model_fname, marker_df)


f, a = plt.subplots(2, 2, figsize=(12, 8))
to_plot = "balanced_accuracy"

df = pd.concat([pd.read_csv(clf) for clf in brfs_reduced])
df["name"] = [x.split("_")[-1] for x in df.model]
df["name"] = np.where(df["name"] == "bRF", "EEG+BODY", df["name"])


order = df.groupby("name")[f"test_{to_plot}"].mean().sort_values(ascending=False)

###########################################################
sns.swarmplot(data=df, x="name", y=f"test_{to_plot}", ax=a[0, 0], order=order.index)

a[0, 0].set_ylabel(to_plot.replace("_", " ").title())
a[0, 0].set_xlabel("")
a[0, 0].set_title("Performance on different feature combinations")

a[0, 0].annotate(
    "a",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

#########################################################
sns.barplot(
    x="shap",
    y="name",
    hue="modality",
    data=shap_df.head(10),
    palette=modality_palette,
    alpha=0.8,
    ax=a[0, 1],
)
a[0, 1].set_ylabel("")
a[0, 1].set_xlabel("")
a[0, 1].tick_params(which="both", labelsize=12)
a[0, 1].legend(fontsize=12)
a[0, 1].set_title("mean(|SHAP value|) (average impact on model output magnitude)")

a[0, 1].annotate(
    "b",
    xy=(-0.18, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

a[0, 1].spines["top"].set_visible(False)
a[0, 1].spines["right"].set_visible(False)

############################################################
# Plot on a[1, 0]
diff_brain_body = (
    df.query('model == "bRF"')["test_balanced_accuracy"]
    - df.query('model == "bRF_EEG"')["test_balanced_accuracy"]
)
hdi = az.hdi(diff_brain_body.values)
kde_x, kde_y = sns.kdeplot(diff_brain_body.values, ax=a[1, 0]).get_lines()[0].get_data()
mean_kde_value = gaussian_kde(diff_brain_body.values)(diff_brain_body.mean())

a[1, 0].fill_between(kde_x, kde_y, where=(kde_x > 0), color="blue", alpha=0.3)
a[1, 0].hlines(y=2, xmin=hdi[0], xmax=hdi[1], color="black", lw=2)
a[1, 0].axvline(x=0, color="grey", ls="--")
a[1, 0].scatter(
    diff_brain_body.mean(), mean_kde_value, color="red", s=300, marker="*", zorder=5
)
a[1, 0].set_title(
    f"Per fold BRAIN + BODY > BRAIN = {np.round((diff_brain_body > 0).mean(),2)}"
)
a[1, 0].set_xlabel("Balanced Accuracy")
a[1, 0].tick_params(which="both", labelsize=12)
a[1, 0].annotate(
    "c",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

y_jitter = np.random.normal(1, 0.1, size=len(diff_brain_body))
a[1, 0].scatter(diff_brain_body, y_jitter, color="red", alpha=0.4, s=50)

############################################################
# Plot on a[1, 1]
shuffled_file = list(clf_path.glob("*_trial_prediction_scores_shuffled.csv"))[0]
shuffled_df = pd.read_csv(shuffled_file)
diff_brain_body_shuffled = (
    df.query('model == "bRF"')["test_balanced_accuracy"]
    - shuffled_df.query('model == "bRF_shuffled"')["test_balanced_accuracy"]
)
hdi_shuffled = az.hdi(diff_brain_body_shuffled.values)
kde_x_shuffled, kde_y_shuffled = (
    sns.kdeplot(diff_brain_body_shuffled.values, ax=a[1, 1]).get_lines()[0].get_data()
)
mean_kde_value_shuffled = gaussian_kde(diff_brain_body_shuffled.values)(
    diff_brain_body_shuffled.mean()
)

a[1, 1].fill_between(
    kde_x_shuffled, kde_y_shuffled, where=(kde_x_shuffled > 0), color="blue", alpha=0.3
)
a[1, 1].hlines(y=2, xmin=hdi_shuffled[0], xmax=hdi_shuffled[1], color="black", lw=2)
a[1, 1].axvline(x=0, color="grey", ls="--")
a[1, 1].scatter(
    diff_brain_body_shuffled.mean(),
    mean_kde_value_shuffled,
    color="red",
    s=300,
    marker="*",
    zorder=5,
)
a[1, 1].set_title(
    f"Per fold BRAIN + BODY > BRAIN + shuffled BODY  = {np.round((diff_brain_body_shuffled > 0).mean(),2)}"
)
a[1, 1].set_xlabel("Balanced Accuracy")
a[1, 1].tick_params(which="both", labelsize=12)
a[1, 1].annotate(
    "d",
    xy=(-0.18, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

y_jitter = np.random.normal(1, 0.1, size=len(diff_brain_body_shuffled))
a[1, 1].scatter(diff_brain_body_shuffled, y_jitter, color="red", alpha=0.4, s=50)

f.tight_layout()
if save:
    f.savefig(OUT / "reduced_timed.png", dpi=600, bbox_inches="tight")
# %%
f = plt.figure(figsize=(12, 20))  # Adjust width and height as needed
shap.plots.beeswarm(shap_values[:, :, 0], max_display=71, plot_size=None, show=False)
plt.title("Dataset Partition: Full (10 seconds)", fontsize=15)

if save:
    f.savefig(
        OUT / "supplimentary_shap_across_features_10s.png", dpi=600, bbox_inches="tight"
    )
# %%
