# %%
import pandas as pd
import numpy as np

from scipy import stats

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib
import ptitprince as pt
import seaborn as sns
import forestplot as fp

from statannotations.Annotator import Annotator

from pathlib import Path

plt.rcParams["font.family"] = "sans-serif"


SRC = Path("/data/project/mb_arousal")
DEST = Path("/data/project/mb_arousal/results/behavioral/dataframes")
OUT = SRC / "results" / "behavioral" / "plots"

palette = sns.color_palette("colorblind")
ar_palette = sns.color_palette(["grey", "#850101", "#01185D"])
sns.set_palette(palette)

save = True

# %%
fname = DEST / "all_behavioral.csv"
df = pd.read_csv(fname)
df = df.loc[df.reaction_time < 6]

est_binary = DEST / "all_estimates_without_sleep.csv"
df_est = pd.read_csv(est_binary)

# %%
#################### FIRST PLOT ########################################
df1 = df.drop(["reaction_time", "Unnamed: 0"], axis=1)
df1 = (
    df1.groupby(["subID", "condition", "response"])
    .value_counts()
    .reset_index(["subID", "condition", "response"])
)
df1["Proportion"] = df1[0] / df1.groupby(["subID", "condition"])[0].transform("sum")
df1 = df1.loc[df1.response != "SLEEP"]

to_append = []
for sub in df1["subID"].unique():
    for cond in df1["condition"].unique():
        tmp = df1.loc[(df1["subID"] == sub) & (df1["condition"] == cond)]
        if tmp.shape[0] != 3:
            missing = list(set(["MW", "SENS", "MB"]) - set(tmp["response"]))
            for value in missing:
                to_append.append(
                    pd.DataFrame(
                        [
                            {
                                "subID": sub,
                                "condition": cond,
                                "response": value,
                                0: 0,
                                "Proportion": 0,
                            }
                        ]
                    )
                )
to_append = pd.concat(to_append)
df1 = pd.concat([df1, to_append])


f, a = plt.subplots()

pt.RainCloud(
    x="response",
    y="Proportion",
    order=["MW", "SENS", "MB"],
    palette=palette,
    data=df1,
    ax=a,
    edgecolor="white",
    jitter=1,
    bw=0.5,
    width_viol=0.8,
)
a.set_xlabel("")
a.set_ylabel("Proportion of responses", size=14)
a.tick_params(axis="both", which="major", labelsize=12)
a.yaxis.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1])


pairs = [("MW", "SENS"), ("MW", "MB"), ("SENS", "MB")]

annotator = Annotator(
    a, pairs, x="response", y="Proportion", order=["MW", "SENS", "MB"], data=df1
)

annotator.configure(test=None, loc="inside", text_format="simple")
annotator.set_pvalues([0, 0, 0.0004])
annotator.annotate()


if save:
    f.savefig(OUT / "main_figure_02.png", dpi=600, bbox_inches="tight")

# %%
#################### SECOND PLOT ########################################
f, a = plt.subplots(1, 4, figsize=(14, 4))

plot_params = {
    "data": df1.loc[df1["response"] == "MB"],
    "x": "condition",
    "y": "Proportion",
    "order": ["base", "ex", "sd"],
}

# sns.stripplot(**plot_params, palette=ar_palette, ax=a[0], alpha=0.6, dodge=True)
# sns.barplot(**plot_params, ax=a[0], fill=None, linewidth=2, capsize=0.1)

pt.RainCloud(
    **plot_params,
    palette=ar_palette,
    edgecolor="white",
    jitter=1,
    bw=0.5,
    width_viol=0.5,
    ax=a[0],
)
a[0].set_xlabel("")
a[0].set_ylabel("Proportion of response", size=14)
a[0].tick_params(axis="both", which="major", labelsize=12)

pairs = [("base", "ex"), ("base", "sd"), ("ex", "sd")]
annotator = Annotator(a[0], pairs, **plot_params)
annotator.configure(test=None, loc="inside", text_format="simple")
annotator.set_pvalues([0.2, 0, 0])
annotator.annotate()

a[0].set_xticklabels(["Baseline", "High", "Low"])

a[0].annotate(
    "a",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)


tmp = df_est.loc[df_est.contrast == "base - ex"]
tmp = tmp.sort_values(["emmean"]).reset_index(drop=True)

sns.barplot(data=tmp, x="emmean", y="sub", ax=a[1], color="grey")
a[1].set_yticklabels("")
a[1].set_ylabel("Subjects", fontsize=14)
a[1].set_xlabel("Baseline-High", fontsize=14)
a[1].tick_params(axis="both", labelsize=12)

tmp = df_est.loc[df_est.contrast == "base - sd"]
tmp = tmp.sort_values(["emmean"]).reset_index(drop=True)

a[1].annotate(
    "b",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

sns.barplot(data=tmp, x="emmean", y="sub", ax=a[2], color="grey")
a[2].set_yticklabels("")
a[2].set_ylabel("")
a[2].set_xlabel("Baseline-Low", fontsize=14)
a[2].tick_params(axis="both", labelsize=12)

a[2].annotate(
    "c",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

tmp = df_est.loc[df_est.contrast == "ex - sd"]
tmp = tmp.sort_values(["emmean"]).reset_index(drop=True)

sns.barplot(data=tmp, x="emmean", y="sub", ax=a[3], color="grey")
a[3].set_yticklabels("")
a[3].set_ylabel("")
a[3].set_xlabel("High-Low", fontsize=14)
a[3].tick_params(axis="both", labelsize=12)

a[3].annotate(
    "d",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

if save:
    f.savefig(OUT / "main_figure_03.png", dpi=600, bbox_inches="tight")


# %%
f, a = plt.subplots(figsize=(9, 5))

plot_params = {
    "data": df1,
    "x": "response",
    "y": "Proportion",
    "hue": "condition",
    "order": ["MW", "SENS", "MB"],
    "hue_order": ["base", "ex", "sd"],
}

sns.stripplot(**plot_params, palette=ar_palette, ax=a, alpha=0.6, dodge=True)
sns.barplot(**plot_params, ax=a, fill=None, linewidth=2, capsize=0.1)
a.set_xlabel("")
a.set_ylabel("Proportion of response", size=14)
a.tick_params(axis="both", which="major", labelsize=12)

legends = []
for ii, name in enumerate(["Baseline", "PostEx", "SleepDep"]):
    new_l = Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label=name,
        markerfacecolor=ar_palette[ii],
        markersize=10,
    )
    legends.append(new_l)

a.legend(handles=legends, loc="best")

pairs = (
    (("MB", "base"), ("MB", "ex")),
    (("MB", "base"), ("MB", "sd")),
    (("MB", "ex"), ("MB", "sd")),
    (("MW", "base"), ("MW", "ex")),
    (("MW", "base"), ("MW", "sd")),
    (("MW", "ex"), ("MW", "sd")),
    (("SENS", "base"), ("SENS", "ex")),
    (("SENS", "base"), ("SENS", "sd")),
    (("SENS", "ex"), ("SENS", "sd")),
)

pvalues = [
    4.90947017e-01,
    4.26057116e-01,
    1.22868218e-01,
    1.54341658e-01,
    2.86628353e-04,
    2.34308282e-06,
    3.73979529e-03,
    3.73979529e-03,
    9.16494324e-01,
]

annotator = Annotator(a, pairs, **plot_params)
annotator.configure(test=None, loc="inside", text_format="simple")
annotator.set_pvalues(pvalues)
annotator.annotate()

if save:
    f.savefig(OUT / "supp_figure_03.png", dpi=600, bbox_inches="tight")

# %%
########## REACTION TIME PLOT ###################

f = plt.figure(figsize=(9, 7))

gs = f.add_gridspec(2, 6)

a_cond = f.add_subplot(gs[0, :3])
a_resp = f.add_subplot(gs[0, 3:])

bottom_gs = gs[1, :].subgridspec(1, 3)

effs_fname = DEST / "all_rt_estimates.csv"
effs = pd.read_csv(effs_fname)

df = df.loc[df.response != "SLEEP"]

plot_params = {
    "data": df.groupby(["subID", "condition"])["reaction_time"].mean().reset_index(),
    "x": "condition",
    "y": "reaction_time",
    "order": ["base", "ex", "sd"],
}

pt.RainCloud(
    **plot_params,
    ax=a_cond,
    palette=ar_palette,
    edgecolor="white",
    jitter=1,
    bw=0.5,
    width_viol=0.5,
)

pairs = [("base", "ex"), ("base", "sd"), ("ex", "sd")]

p_values = [
    effs[effs["contrast"] == "base - ex"]["p.value"].values[0],
    effs[effs["contrast"] == "base - sd"]["p.value"].values[0],
    effs[effs["contrast"] == "ex - sd"]["p.value"].values[0],
]

annotator = Annotator(a_cond, pairs, **plot_params)

annotator.configure(test=None, loc="inside", text_format="simple")
annotator.set_pvalues(p_values)
annotator.annotate()

a_cond.annotate(
    "a",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)


a_cond.set_ylabel("Reaction Time (s)", fontsize=14)
a_cond.set_xlabel("")
a_cond.set_xticklabels(["Baseline", "High", "Low"])
a_cond.tick_params(axis="both", which="major", labelsize=14)
a_cond.set_title("Main Effect of Arousal", size=14)


plot_params = {
    "data": df.groupby(["subID", "response"])["reaction_time"].mean().reset_index(),
    "x": "response",
    "y": "reaction_time",
    "order": ["MW", "SENS", "MB"],
}

pt.RainCloud(
    **plot_params,
    ax=a_resp,
    edgecolor="white",
    palette=palette,
    jitter=1,
    bw=0.5,
    width_viol=0.5,
)

pairs = [("MW", "MB"), ("MW", "SENS"), ("SENS", "MB")]

p_values = [
    effs[effs["contrast"] == "MB - MW"]["p.value"].values[0],
    effs[effs["contrast"] == "MW - SENS"]["p.value"].values[0],
    effs[effs["contrast"] == "MB - SENS"]["p.value"].values[0],
]

annotator = Annotator(a_resp, pairs, **plot_params)

annotator.configure(test=None, loc="inside", text_format="simple")
annotator.set_pvalues(p_values)
annotator.annotate()

a_resp.annotate(
    "b",
    xy=(-0.1, 1),
    xycoords="axes fraction",
    annotation_clip=False,
    size="xx-large",
    fontweight="bold",
)

a_resp.set_ylabel("")
a_resp.set_xlabel("")
a_resp.tick_params(axis="both", which="major", labelsize=14)
a_resp.set_title("Main Effect of Mental State", size=14)

################################################

for (ii, response), plot_num in zip(enumerate(["MW", "SENS", "MB"]), ["c", "d", "e"]):

    int_ax = f.add_subplot(gs[1, ii * 2 : ii * 2 + 2])
    data = (
        df.groupby(["subID", "condition", "response"])["reaction_time"]
        .mean()
        .reset_index()
        .query("response == @response")
    )

    plot_params = {
        "data": data,
        "x": "condition",
        "y": "reaction_time",
        "order": ["base", "ex", "sd"],
    }

    pt.RainCloud(
        **plot_params,
        ax=int_ax,
        edgecolor="white",
        palette=ar_palette,
        jitter=1,
        bw=0.5,
        width_viol=0.5,
    )

    pairs = [("base", "ex"), ("base", "sd"), ("ex", "sd")]

    p_values = [
        effs[effs["contrast"] == f"{response} : base - ex"]["p.value"].values[0],
        effs[effs["contrast"] == f"{response} : base - sd"]["p.value"].values[0],
        effs[effs["contrast"] == f"{response} : ex - sd"]["p.value"].values[0],
    ]

    annotator = Annotator(int_ax, pairs, **plot_params)
    annotator.configure(test=None, loc="inside", text_format="simple")
    annotator.set_pvalues(p_values)
    annotator.annotate()

    int_ax.set_xlabel(f"{response}")
    int_ax.set_xticklabels(["Baseline", "High", "Low"])
    int_ax.tick_params(axis="both", which="major", labelsize=12)

    if ii == 0:
        int_ax.set_ylabel("Reaction Time (s)", fontsize=14)
    else:
        int_ax.set_ylabel("")

    int_ax.annotate(
        plot_num,
        xy=(-0.1, 1.05),
        xycoords="axes fraction",
        annotation_clip=False,
        size="xx-large",
        fontweight="bold",
    )
f.tight_layout()
if save:
    f.savefig(OUT / "main_figure_04.png", dpi=600, bbox_inches="tight")

# sns.stripplot(**plot_params, ax=a_intx, alpha=0.6, dodge=True, palette=ar_palette)
# sns.boxplot(
#     **plot_params,
#     ax=a_intx,
#     linewidth=2,
#     color="white",
# )

# legends = []
# for ii, name in enumerate(["Baseline", "High", "Low"]):
#     new_l = Line2D(
#         [0],
#         [0],
#         marker="o",
#         color="w",
#         label=name,
#         markerfacecolor=ar_palette[ii],
#         markersize=10,
#     )
#     legends.append(new_l)

# a_intx.legend(handles=legends, loc="best", fontsize=14)
# a_intx.set_ylabel("Reaction Time (s)", fontsize=14)
# a_intx.set_xlabel("")
# a_intx.set_xticklabels(["MW", "SENS", "MB"])
# a_intx.tick_params(axis="both", which="major", labelsize=14)
# a_intx.set_title("Interaction of Arousal and Mental State", size=14)

# a_intx.annotate(
#     "c",
#     xy=(-0.03, 1),
#     xycoords="axes fraction",
#     annotation_clip=False,
#     size="xx-large",
#     fontweight="bold",
# )


# if save:
#     f.savefig(OUT / "main_figure_04.png", dpi=600, bbox_inches="tight")

# fig = plt.figure(figsize=(8, 5))
# gs = fig.add_gridspec(3, 3)

# a_intx = fig.add_subplot(gs[1:, 0:2])
# a_cond = fig.add_subplot(gs[0, :-1])
# a_resp = fig.add_subplot(gs[1:, -1])

# sns.pointplot(
#     data=df,
#     x="condition",
#     y="reaction_time",
#     hue="response",
#     ax=a_intx,
#     linewidth=4,
#     alpha=0.8,
# )

# sns.stripplot(
#     data=df.groupby(["subID", "condition", "response"])["reaction_time"]
#     .mean()
#     .reset_index(),
#     x="condition",
#     y="reaction_time",
#     hue="response",
#     ax=a_intx,
#     alpha=0.8,
# )

# a_intx.tick_params(axis="both", labelsize=12)
# a_intx.set_ylim([2.2, 3.75])
# a_intx.set_ylabel("Report Time", fontsize=14)
# a_intx.set_xticklabels(["Baseline", "Post-Ex", "Sleep-Deprivation"])
# a_intx.set_xlabel("")

# legend_elements = [
#     Line2D(
#         [0],
#         [0],
#         marker="o",
#         color="w",
#         label="MW",
#         markerfacecolor=sns.color_palette("colorblind")[0],
#         markersize=12,
#     ),
#     Line2D(
#         [0],
#         [0],
#         marker="o",
#         color="w",
#         label="SENS",
#         markerfacecolor=sns.color_palette("colorblind")[1],
#         markersize=12,
#     ),
#     Line2D(
#         [0],
#         [0],
#         marker="o",
#         color="w",
#         label="MB",
#         markerfacecolor=sns.color_palette("colorblind")[2],
#         markersize=12,
#     ),
# ]

# a_intx.legend(handles=legend_elements, loc="upper right")
# ###########################################

# plot_params = {
#     "data": df.groupby(["subID", "response"])["reaction_time"].mean().reset_index(),
#     "x": "response",
#     "y": "reaction_time",
#     "order": ["MW", "SENS", "MB"],
# }

# sns.boxplot(**plot_params, ax=a_resp, color="w", width=0.5)
# sns.stripplot(**plot_params, ax=a_resp)

# a_resp.set_xlabel("")
# a_resp.set_ylabel("")
# a_resp.set_yticks([])
# a_resp.tick_params(axis="x", labelsize=12)

# pairs = [("MW", "MB"), ("MW", "SENS"), ("SENS", "MB")]

# p_values = [
#     effs[effs["contrast"] == "MB - MW"]["p.value"].values[0],
#     effs[effs["contrast"] == "MW - SENS"]["p.value"].values[0],
#     effs[effs["contrast"] == "MB - SENS"]["p.value"].values[0],
# ]

# annotator = Annotator(a_resp, pairs, **plot_params)

# annotator.configure(test=None, loc="inside", text_format="simple")
# annotator.set_pvalues(p_values)
# annotator.annotate()

# ###########################################

# plot_params = {
#     "data": df.groupby(["subID", "condition"])["reaction_time"].mean().reset_index(),
#     "x": "reaction_time",
#     "y": "condition",
#     "orient": "h",
# }

# sns.boxplot(**plot_params, ax=a_cond, color="w", width=0.5)
# sns.stripplot(**plot_params, ax=a_cond)

# pairs = [("base", "ex"), ("base", "sd"), ("ex", "sd")]

# p_values = [
#     effs[effs["contrast"] == "base - ex"]["p.value"].values[0],
#     effs[effs["contrast"] == "base - sd"]["p.value"].values[0],
#     effs[effs["contrast"] == "ex - sd"]["p.value"].values[0],
# ]

# annotator = Annotator(a_cond, pairs, **plot_params)

# annotator.configure(test=None, loc="inside", text_format="simple")
# annotator.set_pvalues(p_values)
# annotator.annotate()

# a_cond.set_xlabel("")
# a_cond.set_xticks([])
# a_cond.set_ylabel("")
# a_cond.tick_params(axis="y", labelsize=12)
# a_cond.set_yticklabels(["Base", "PostEx", "SleepDep"])

# if save:
#     fig.savefig(
#         OUT / "reaction_times_across_conditions.png", dpi=600, bbox_inches="tight"
#     )


# %%
f = plt.figure()
group = []
varlabel = []
for eff in effs["contrast"].str.split(":"):
    if len(eff) != 2:
        if ("base" in eff[0]) or ("ex" in eff[0]):
            group.append("Condition")
        else:
            group.append("Report")

        varlabel.append(eff[0].upper())
    else:
        group.append(eff[0])
        varlabel.append(eff[1].upper())

effs["group"] = group
effs["varlabel"] = varlabel
effs["CL"] = [
    [x, y]
    for x, y in zip(np.round(effs["asymp.LCL"], 3), np.round(effs["asymp.UCL"], 3))
]

fp.forestplot(
    effs,  # the dataframe with results data
    estimate="emmean",  # col containing estimated effect size
    ll="asymp.LCL",
    hl="asymp.UCL",  # columns containing conf. int. lower and higher limits
    varlabel="varlabel",  # column containing variable label
    groupvar="group",
    # ylabel="Confidence limits",  # y-label title
    xlabel="Marginal Mean",  # x-label title,
    pval="p.value",
    color_alt_rows=True,
    annote=["CL"],
    annoteheaders=["Est. (95% Conf. Lim.)"],
    rightannote=["formatted_pval"],
    right_annoteheaders=["P-value"],
    table=True,
    **{
        "marker": "D",  # set maker symbol as diamond
        "markersize": 35,  # adjust marker size
        "xlinestyle": (0, (10, 5)),  # long dash for x-reference line
        "xlinecolor": ".1",  # gray color for x-reference line
        "xtick_size": 12,  # adjust x-ticker fontsize
    },
)

if save:
    f.savefig(OUT / "reaction_times_estimates.png", dpi=600, bbox_inches="tight")


# %%
from scipy.stats import spearmanr

fname = DEST / "all_behavioral.csv"
df = pd.read_csv(fname)
df = df.loc[df.reaction_time < 6]

df1 = df.drop(["reaction_time", "Unnamed: 0"], axis=1)
df1 = (
    df1.groupby(["subID", "condition", "response"])
    .value_counts()
    .reset_index(["subID", "condition", "response"])
)

to_append = []
for sub in df1["subID"].unique():
    for cond in df1["condition"].unique():
        tmp = df1.loc[(df1["subID"] == sub) & (df1["condition"] == cond)]
        if tmp.shape[0] != 4:
            missing = list(set(["MW", "SENS", "MB", "SLEEP"]) - set(tmp["response"]))
            for value in missing:
                to_append.append(
                    pd.DataFrame(
                        [
                            {
                                "subID": sub,
                                "condition": cond,
                                "response": value,
                                0: 0,
                            }
                        ]
                    )
                )
to_append = pd.concat(to_append)
df1 = pd.concat([df1, to_append])
df1 = df1.sort_values(["subID", "condition"])

f, a = plt.subplots(1, 3, figsize=(10, 4))

for ii, cond in enumerate(df1["condition"].unique()):

    tmp = df1.loc[df1["condition"] == cond]
    mb = tmp.loc[tmp["response"] == "MB"][0].values
    sleep = tmp.loc[tmp["response"] == "SLEEP"][0].values

    r, p = spearmanr(mb, sleep)

    sns.regplot(
        data=None,
        x=mb,
        y=sleep,
        ax=a[ii],
        color="black",
        label="r={}\np={}".format(np.round(r, 3), np.round(p, 3)),
    )
    a[ii].set_xlabel("Mind-Blank Reports", size=14)
    a[ii].set_ylabel("")

    a[ii].legend()
    a[ii].legend()
    a[ii].tick_params(axis="both", which="major", labelsize=12)

a[0].set_ylabel("Sleep Reports", size=14)
a[0].set_title("Baseline", size=14)
a[1].set_title("High", size=14)
a[2].set_title("Low", size=14)


f.tight_layout()

if save:
    f.savefig(OUT / "supp_figure_05.png", dpi=600, bbox_inches="tight")


# %%
