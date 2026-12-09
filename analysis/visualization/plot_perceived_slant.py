"""Figures for the perceived-slant analyses (reads the outputs of fit_perceived_slant_analysis1.py and
perceived_slant_individual_differences.py).

Outputs (outputs/visualization/perceived_slant/):
  analysis1_slopes.png          slope [95% CI] of theta_pred on theta_perc and on theta_stim (and the
                                perception slope theta_perc on theta_stim), rows = pooled / per stimulus,
                                columns = exclusion variant
  analysis1_scatter.png         theta_pred vs theta_perc (top) and vs theta_stim (bottom), per stimulus,
                                one color per subject (main variant)
  analysis1_spearman.png        per-subject Spearman rho(theta_stim, theta_pred) vs rho(theta_perc, theta_pred)
  analysis2_rc.png              r_c per nominal slant, rows = variant, columns = stimulus
                                (main: perception vs reconstruction; split halves: first vs second half)
  analysis2_permutation.png     R of every subject relabeling (gray) and of the true pairing (black)
  analysis2_subject_slopes.png  per-subject slope b (perception) vs b' (reconstruction) per stimulus

USAGE (from analysis/):  PYTHONPATH=src python3 visualization/plot_perceived_slant.py [--variant excl60_clearOnly]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
STAT_DIR = ANALYSIS_DIR / "outputs" / "statistics" / "perceived_slant"
OUT = ANALYSIS_DIR / "outputs" / "visualization" / "perceived_slant"
STIMULI = ["horizontal_thin_bar", "horizontal_thick_bar", "horizontal_cylinder", "vertical_thin_bar"]
# object and axis names follow the manuscript's figures (recon3d/plotting/contour_slant_lmm.py)
STIM_LABEL = {"all": "4 objects pooled", "horizontal_thin_bar": "Thin bar",
              "horizontal_thick_bar": "Thick bar", "horizontal_cylinder": "Cylinder",
              "vertical_thin_bar": "Thin bar (vertical)"}
EXP, REC, PER = "Experimental slant (deg)", "Reconstructed slant (deg)", "Perceived slant (deg)"
VARIANTS = ["excl60_clearOnly", "excl60_withCurved", "incl60_clearOnly", "incl60_withCurved"]
VARIANT_LABEL = {"excl60_clearOnly": "±60° excluded, Curved excluded",
                 "excl60_withCurved": "±60° excluded, Curved kept",
                 "incl60_clearOnly": "±60° kept, Curved excluded",
                 "incl60_withCurved": "±60° kept, Curved kept"}
# one fixed color per subject (same as RDSSlantJudgmentBehavior/analysis/summarize_ratings.py)
SUBJECT_COLOR = {"S1": "#257de0", "S2": "#f47230", "S3": "#00b894", "S4": "#f2a600", "S5": "#ee7fac"}
PERC_COLOR = "#6a4ce2"     # theta_perc as predictor (categorical slot 7; slots 1-5 are the subjects)
STIM_COLOR = "#666666"     # theta_stim as predictor (the manuscript's analysis)
PERCEPTION_COLOR = "#008a17"
TEXT = "#333333"
NULL_COLOR = "#b0b0b0"


def style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#555555", labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(OUT / name)


def plot_slopes(slopes):
    rows = ["all"] + STIMULI
    marks = [("recon", "theta_perc", PERC_COLOR, "o", "Reconstructed on perceived"),
             ("recon", "theta_stim", STIM_COLOR, "s", "Reconstructed on experimental"),
             ("perception", "theta_stim", PERCEPTION_COLOR, "^", "Perceived on experimental")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharex=True, sharey=True)
    for ax, v in zip(axes, VARIANTS):
        s = slopes[(slopes.variant == v) & (slopes.roi.isin(["WholeVC", "-"]))]
        for i, stim in enumerate(rows):
            for k, (an, pred, color, m, _) in enumerate(marks):
                r = s[(s.analysis == an) & (s.predictor == pred) & (s.stimulus == stim)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = i + (k - 1) * 0.22
                ax.plot([r.ci_low, r.ci_high], [y, y], color=color, linewidth=2, solid_capstyle="round")
                ax.plot(r.slope, y, marker=m, color=color, markersize=7, markeredgecolor="white",
                        markeredgewidth=1, linestyle="none")
        ax.axvline(1, color="#999999", linewidth=1, linestyle="--", zorder=0)
        ax.axvline(0, color="#cccccc", linewidth=1, zorder=0)
        if v == VARIANTS[0]:
            ax.axhspan(-0.5, 0.5, color="#f2f2f2", zorder=-1)
        style(ax, grid_axis="x")
        ax.set_title(VARIANT_LABEL[v] + (" (main)" if v == VARIANTS[0] else ""), fontsize=10, color=TEXT)
        ax.set_xlabel("Slope (95% CI)", fontsize=9, color=TEXT)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([STIM_LABEL[r] for r in rows], fontsize=9, color=TEXT)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=2, markersize=7, markeredgecolor="white",
                          label=lab) for _, _, c, m, lab in marks]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.06))
    n_subj = int(slopes.n_subjects.max())
    fig.suptitle(f"Analysis 1: slopes of the mixed models (Whole VC; {n_subj} subjects; 95% CI by Kenward–Roger)",
                 fontsize=11, color=TEXT)
    save(fig, "analysis1_slopes.png")


def plot_scatter(data, variant):
    d = data[(data.variant == variant) & (data.roi == "WholeVC")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), sharex=True, sharey=True)
    for j, stim in enumerate(STIMULI):
        g = d[d.stimulus == stim]
        for i, (x, lab) in enumerate([("perc_deg", PER), ("stim_deg", EXP)]):
            ax = axes[i, j]
            ax.plot([-90, 90], [-90, 90], color="#bbbbbb", linewidth=1, linestyle="--", zorder=0)
            for subj, gs in g.groupby("subject"):
                ax.plot(gs[x], gs.pred_deg, "o", color=SUBJECT_COLOR[subj], markersize=6,
                        markeredgecolor="white", markeredgewidth=1, label=subj)
            style(ax, grid_axis="both")
            ax.set_xlim(-90, 90)
            ax.set_ylim(-90, 90)
            ax.set_xticks([-90, -45, 0, 45, 90])
            ax.set_yticks([-90, -45, 0, 45, 90])
            ax.set_aspect("equal")
            ax.set_xlabel(lab, fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel(REC, fontsize=9, color=TEXT)
            if i == 0:
                ax.set_title(STIM_LABEL[stim], fontsize=10, color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[0, -1].legend(h, l, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(f"Analysis 1: reconstructed vs perceived (top) and experimental (bottom) slant — "
                 f"{VARIANT_LABEL[variant]}, Whole VC (dashed: identity)", fontsize=11, color=TEXT)
    save(fig, "analysis1_scatter.png")


def plot_spearman(sp):
    s = sp[sp.stimulus == "all"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, v in zip(axes, VARIANTS):
        g = s[s.variant == v]
        for _, r in g.iterrows():
            c = SUBJECT_COLOR[r.subject]
            ax.plot([0, 1], [r.rho_stim_pred, r.rho_perc_pred], color=c, linewidth=2, marker="o",
                    markersize=7, markeredgecolor="white", markeredgewidth=1, label=r.subject)
        style(ax)
        ax.set_xlim(-0.3, 1.3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Experimental vs\nreconstructed", "Perceived vs\nreconstructed"], fontsize=9, color=TEXT)
        ax.set_title(VARIANT_LABEL[v] + (" (main)" if v == VARIANTS[0] else ""), fontsize=10, color=TEXT)
    axes[0].set_ylabel("Spearman's ρ over conditions", fontsize=9, color=TEXT)
    axes[0].set_ylim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("Analysis 1: per-subject rank correlation with the reconstructed slant "
                 "(Whole VC, 4 objects pooled)", fontsize=11, color=TEXT)
    save(fig, "analysis1_spearman.png")


def plot_rc(rc):
    fig, axes = plt.subplots(4, 4, figsize=(14, 11), sharex=True, sharey=True)
    for i, v in enumerate(VARIANTS):
        for j, stim in enumerate(STIMULI):
            ax = axes[i, j]
            for test, color, ls, lab in [("split_half", NULL_COLOR, "--", "Perceived: first vs second half"),
                                         ("main", TEXT, "-", "Perceived vs reconstructed")]:
                g = rc[(rc.variant == v) & (rc.test == test) & (rc.stimulus == stim)].sort_values("nominal_deg")
                ax.plot(g.nominal_deg, g.r_c, color=color, linestyle=ls, linewidth=2, marker="o",
                        markersize=5, markeredgecolor="white", markeredgewidth=1, label=lab)
                ax.axhline(g.r_c.mean(), color=color, linestyle=":", linewidth=1)
            ax.axhline(0, color="#999999", linewidth=1)
            style(ax)
            ax.set_ylim(-1.05, 1.05)
            ax.set_xticks(sorted(rc.nominal_deg.unique()))
            ax.tick_params(axis="x", labelrotation=90)
            if i == 0:
                ax.set_title(STIM_LABEL[stim], fontsize=10, color=TEXT)
            if j == 0:
                ax.set_ylabel(VARIANT_LABEL[v].replace(", ", ",\n") + "\n\nr_c", fontsize=9, color=TEXT)
            if i == 3:
                ax.set_xlabel("Nominal slant (deg)", fontsize=9, color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Analysis 2: between-subject correlation r_c per condition (Whole VC; {int(rc.n_subjects.max())} subjects; "
                 "dotted: mean over the object's conditions)", fontsize=11, color=TEXT)
    save(fig, "analysis2_rc.png")


def plot_permutation(summary):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = []
    y = 0
    for v in VARIANTS:
        for test, tlab in [("main", "perceived vs reconstructed"), ("split_half", "perceived: first vs second half")]:
            null = pd.read_csv(STAT_DIR / "analysis2" / f"null_{v}_{test}.csv")
            r = summary[(summary.variant == v) & (summary.test == test)].iloc[0]
            jitter = (np.arange(len(null)) % 5 - 2) * 0.05
            ax.plot(null.R[1:], y + jitter[1:], "o", color=NULL_COLOR, markersize=4)
            ax.plot(r.R, y, "D", color=TEXT, markersize=7, markeredgecolor="white")
            ax.text(1.02, y, f"R = {r.R:.2f}, p = {r.p_one_sided:.3f}", fontsize=8, color=TEXT,
                    va="center", transform=ax.get_yaxis_transform())
            labels.append(f"{VARIANT_LABEL[v]}: {tlab}")
            y += 1
        y += 0.5
    ys = [i + (i // 2) * 0.5 for i in range(len(labels))]
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8, color=TEXT)
    ax.set_ylim(ys[-1] + 0.6, -0.6)
    ax.axvline(0, color="#999999", linewidth=1)
    style(ax, grid_axis="x")
    ax.set_xlabel("R = mean r_c over conditions", fontsize=9, color=TEXT)
    n = int(summary.n_permutations.iloc[0])
    ax.plot([], [], "o", color=NULL_COLOR, label=f"relabeled subjects ({n - 1} of {n} permutations)")
    ax.plot([], [], "D", color=TEXT, label="true pairing")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2)
    n_subj = len(summary.subjects.iloc[0].split())
    ax.set_title(f"Analysis 2: permutation test (Whole VC; {n_subj} subjects, min p = 1/{n})", fontsize=11, color=TEXT)
    save(fig, "analysis2_permutation.png")


def plot_subject_slopes(ss, variant):
    s = ss[ss.variant == variant]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), sharex=True, sharey=True)
    for ax, stim in zip(axes, STIMULI):
        g = s[s.stimulus == stim]
        ax.plot([0, 2], [0, 2], color="#bbbbbb", linewidth=1, linestyle="--", zorder=0)
        for _, r in g.iterrows():
            ax.plot(r.b_perc_on_stim, r.b_pred_on_stim, "o", color=SUBJECT_COLOR[r.subject], markersize=8,
                    markeredgecolor="white", markeredgewidth=1, label=r.subject)
        style(ax, grid_axis="both")
        ax.set_title(STIM_LABEL[stim], fontsize=10, color=TEXT)
        ax.set_xlabel("Perceptual slope\n(perceived on experimental)", fontsize=9, color=TEXT)
    axes[0].set_ylabel("Reconstruction slope\n(reconstructed on experimental)", fontsize=9, color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(f"Analysis 2 (sub): per-subject OLS slopes — {VARIANT_LABEL[variant]}, Whole VC "
                 "(dashed: identity)", fontsize=11, color=TEXT)
    save(fig, "analysis2_subject_slopes.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="excl60_clearOnly", help="variant for the scatter figures")
    a = ap.parse_args()
    a1 = STAT_DIR / "analysis1"
    a2 = STAT_DIR / "analysis2"
    plot_slopes(pd.read_csv(a1 / "slopes_all.csv"))
    data = pd.concat([pd.read_csv(a1 / v / "data.csv").assign(variant=v) for v in VARIANTS], ignore_index=True)
    plot_scatter(data, a.variant)
    plot_spearman(pd.read_csv(a1 / "spearman_all.csv"))
    plot_rc(pd.read_csv(a2 / "rc.csv"))
    plot_permutation(pd.read_csv(a2 / "summary.csv"))
    plot_subject_slopes(pd.read_csv(a1 / "subject_slopes_all.csv"), a.variant)


if __name__ == "__main__":
    main()
