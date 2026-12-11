"""Figures for the perceived-slant analyses (reads the outputs of fit_perceived_slant_analysis1.py and
perceived_slant_individual_differences.py).

Outputs (outputs/visualization/perceived_slant/):
  analysis1_slopes.png          slope [95% CI] of theta_pred on theta_perc and on theta_stim,
                                rows = pooled / per stimulus, columns = exclusion variant
  analysis1_perception_slopes.png  perception slope [95% CI] of theta_perc on theta_stim per stimulus
                                (supplementary; a different model, kept out of analysis1_slopes.png)
  analysis1_scatter_perceived.png     theta_pred vs theta_perc, 4 objects pooled + per stimulus; color =
                                      subject, marker = object; LMM slope [95% CI] and fitted line per panel
                                      (main variant)
  analysis1_scatter_stimulus.png      the same with theta_stim on the x axis
  *_main.png                    analysis1_slopes / analysis1_perception_slopes / analysis1_spearman for the
                                main variant only (for the report's main text)
  analysis1_spearman.png        per-subject Spearman rho(theta_stim, theta_pred) vs rho(theta_perc, theta_pred)
  analysis2_rc.png              r_c per nominal slant, rows = variant, columns = stimulus
                                (main: perception vs reconstruction; split halves: first vs second half)
  analysis2_permutation.png     R of every subject relabeling (gray) and of the true pairing (black)
  analysis2_permutation_{main,splithalf}_{main,all}.png
                                the same as histograms (gray) with the true pairing as a vertical line
                                (red: perceived vs reconstructed, blue: perceived first vs second half);
                                *_main = main variant only, *_all = the 4 variants
  analysis2_subject_slopes.png  per-subject slope b (perception) vs b' (reconstruction) per stimulus

USAGE (from analysis/):  PYTHONPATH=src python3 visualization/plot_perceived_slant.py [--variant excl60_withCurved]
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
# object and axis names follow the manuscript (main.pdf of 2026-11-17, Figure 5C: "Stimulus slant (deg)"; the
# figure code recon3d/plotting/contour_slant_lmm.py still says "Experimental slant")
STIM_LABEL = {"all": "4 objects pooled", "horizontal_thin_bar": "Thin bar",
              "horizontal_thick_bar": "Thick bar", "horizontal_cylinder": "Cylinder",
              "vertical_thin_bar": "Thin bar (vertical)"}
EXP, REC, PER = "Stimulus slant (deg)", "Reconstructed slant (deg)", "Perceived slant (deg)"
# main variant: ±60° excluded, Curved kept (PI decision 2026-12-09); listed first
MAIN_VARIANT = "excl60_withCurved"
VARIANTS = ["excl60_withCurved", "excl60_clearOnly", "incl60_clearOnly", "incl60_withCurved"]
VARIANT_LABEL = {"excl60_clearOnly": "±60° excluded, Curved excluded",
                 "excl60_withCurved": "±60° excluded, Curved kept",
                 "incl60_clearOnly": "±60° kept, Curved excluded",
                 "incl60_withCurved": "±60° kept, Curved kept"}
# one fixed color per subject (same as RDSSlantJudgmentBehavior/analysis/summarize_ratings.py)
SUBJECT_COLOR = {"S1": "#257de0", "S2": "#f47230", "S3": "#00b894", "S4": "#f2a600", "S5": "#ee7fac"}
PERC_COLOR = "#c8323c"     # theta_perc as predictor (red; distinct from the subject colors S2 orange / S5 pink)
STIM_COLOR = "#666666"     # theta_stim as predictor (the manuscript's analysis)
PERCEPTION_COLOR = "#008a17"
SPLIT_COLOR = "#2a78d6"    # true pairing of the split-half (perceived: first vs second half) permutation test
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


def plot_slopes(slopes, rows, marks, title, name, highlight_all=True, variants=VARIANTS):
    fig, axes = plt.subplots(1, len(variants), figsize=(1.5 + 3.4 * len(variants), 0.75 + 0.8 * len(rows)),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, v in zip(axes, variants):
        s = slopes[(slopes.variant == v) & (slopes.roi.isin(["WholeVC", "-"]))]
        for i, stim in enumerate(rows):
            for k, (an, pred, color, m, _) in enumerate(marks):
                r = s[(s.analysis == an) & (s.predictor == pred) & (s.stimulus == stim)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = i + (k - (len(marks) - 1) / 2) * 0.22
                ax.plot([r.ci_low, r.ci_high], [y, y], color=color, linewidth=2, solid_capstyle="round")
                ax.plot(r.slope, y, marker=m, color=color, markersize=7, markeredgecolor="white",
                        markeredgewidth=1, linestyle="none")
        ax.axvline(1, color="#999999", linewidth=1, linestyle="--", zorder=0)
        ax.axvline(0, color="#cccccc", linewidth=1, zorder=0)
        if v == MAIN_VARIANT and highlight_all:
            ax.axhspan(-0.5, 0.5, color="#f2f2f2", zorder=-1)
        style(ax, grid_axis="x")
        if len(variants) > 1:   # one variant: its name goes into the figure title instead
            ax.set_title(VARIANT_LABEL[v] + (" (main)" if v == MAIN_VARIANT else ""), fontsize=10, color=TEXT)
        ax.set_xlabel("Slope (95% CI)", fontsize=9, color=TEXT)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([STIM_LABEL[r] for r in rows], fontsize=9, color=TEXT)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=2, markersize=7, markeredgecolor="white",
                          label=lab) for _, _, c, m, lab in marks]
    fig.legend(handles=handles, loc="lower center", ncol=len(marks), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.06 if len(rows) > 4 else -0.08))
    n_subj = int(slopes.n_subjects.max())
    if len(variants) == 1:
        title = title + "\n" + VARIANT_LABEL[variants[0]]
        fig.subplots_adjust(top=0.8)
    fig.suptitle(title.format(n_subj=n_subj), fontsize=11, color=TEXT)
    save(fig, name)


# marker per object in the scatter figures (horizontal line / square / circle / vertical line)
STIM_MARKER = {"horizontal_thin_bar": "_", "horizontal_thick_bar": "s", "horizontal_cylinder": "o",
               "vertical_thin_bar": "|"}


def _scatter_points(ax, g, x):
    for (subj, stim), gs in g.groupby(["subject", "stimulus"]):
        m = STIM_MARKER[stim]
        if m in "_|":   # line markers have no face: draw them thicker
            ax.plot(gs[x], gs.pred_deg, m, color=SUBJECT_COLOR[subj], markersize=9, markeredgewidth=2.2)
        else:
            ax.plot(gs[x], gs.pred_deg, m, color=SUBJECT_COLOR[subj], markersize=6.5,
                    markeredgecolor="white", markeredgewidth=0.8)


def plot_scatter(data, slopes, variant, x, xlab, predictor, name, line_color):
    """Reconstructed slant vs x (perc_deg / stim_deg): 4 objects pooled + one panel per object."""
    d = data[(data.variant == variant) & (data.roi == "WholeVC")]
    sl = slopes[(slopes.variant == variant) & (slopes.analysis == "recon") & (slopes.roi == "WholeVC")
                & (slopes.predictor == predictor)]
    panels = ["all"] + STIMULI
    fig, axes = plt.subplots(1, len(panels), figsize=(17, 4.1), sharex=True, sharey=True)
    for ax, stim in zip(axes, panels):
        g = d if stim == "all" else d[d.stimulus == stim]
        ax.plot([-90, 90], [-90, 90], color="#bbbbbb", linewidth=1, linestyle="--", zorder=0)
        _scatter_points(ax, g, x)
        r = sl[sl.stimulus == stim].iloc[0]
        xs = np.array([g[x].min(), g[x].max()])   # fitted fixed-effect line over the data range only
        ax.plot(xs, r.intercept + r.slope * xs, color=line_color, alpha=0.5, linewidth=1.8, zorder=4)
        ax.text(0.04, 0.96, f"Slope = {r.slope:.2f}\n[{r.ci_low:.2f}, {r.ci_high:.2f}]", transform=ax.transAxes,
                fontsize=9, color=TEXT, va="top", ha="left")
        style(ax, grid_axis="both")
        ax.set_xlim(-90, 90)
        ax.set_ylim(-90, 90)
        ax.set_xticks([-90, -45, 0, 45, 90])
        ax.set_yticks([-90, -45, 0, 45, 90])
        ax.set_aspect("equal")
        ax.set_xlabel(xlab, fontsize=9, color=TEXT)
        ax.set_title("All objects" if stim == "all" else STIM_LABEL[stim], fontsize=10, color=TEXT)
    axes[0].set_ylabel(REC, fontsize=9, color=TEXT)
    subj_h = [plt.Line2D([], [], marker="o", linestyle="none", color=c, markersize=7, label=s)
              for s, c in SUBJECT_COLOR.items() if s in set(d.subject)]
    obj_h = [plt.Line2D([], [], marker=STIM_MARKER[st], linestyle="none", color="#555555",
                        markersize=8 if STIM_MARKER[st] in "_|" else 6.5,
                        markeredgewidth=2 if STIM_MARKER[st] in "_|" else 0.8,
                        markeredgecolor="#555555" if STIM_MARKER[st] in "_|" else "white", label=STIM_LABEL[st])
             for st in STIMULI]
    leg = axes[-1].legend(handles=subj_h, title="Subject", frameon=False, fontsize=9, title_fontsize=9,
                          loc="upper left", bbox_to_anchor=(1.03, 1.0))
    axes[-1].add_artist(leg)
    axes[-1].legend(handles=obj_h, title="Object", frameon=False, fontsize=9, title_fontsize=9,
                    loc="upper left", bbox_to_anchor=(1.03, 0.45))
    n_subj = d.subject.nunique()
    fig.suptitle(f"Analysis 1: reconstructed vs {xlab.split(' ')[0].lower()} slant — {VARIANT_LABEL[variant]}, "
                 f"Whole VC, {n_subj} subjects (solid: mixed-model fit, slope [95% CI] by Kenward–Roger; dashed: identity)",
                 fontsize=11, color=TEXT)
    save(fig, name)


def plot_spearman(sp, variants=VARIANTS, name="analysis1_spearman.png"):
    s = sp[sp.stimulus == "all"]
    fig, axes = plt.subplots(1, len(variants), figsize=(1.5 + 2.9 * len(variants), 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, v in zip(axes, variants):
        g = s[s.variant == v]
        for _, r in g.iterrows():
            c = SUBJECT_COLOR[r.subject]
            ax.plot([0, 1], [r.rho_stim_pred, r.rho_perc_pred], color=c, linewidth=2, marker="o",
                    markersize=7, markeredgecolor="white", markeredgewidth=1, label=r.subject)
        style(ax)
        ax.set_xlim(-0.3, 1.3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Stimulus vs\nreconstructed", "Perceived vs\nreconstructed"], fontsize=9, color=TEXT)
        if len(variants) > 1:   # one variant: its name goes into the figure title instead
            ax.set_title(VARIANT_LABEL[v] + (" (main)" if v == MAIN_VARIANT else ""), fontsize=10, color=TEXT)
    axes[0].set_ylabel("Spearman's ρ over conditions", fontsize=9, color=TEXT)
    axes[0].set_ylim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    if len(variants) == 1:
        fig.suptitle("Per-subject rank correlation with the reconstructed slant\n"
                     f"(Whole VC, 4 objects pooled; {VARIANT_LABEL[variants[0]]})", fontsize=11, color=TEXT)
    else:
        fig.suptitle("Analysis 1: per-subject rank correlation with the reconstructed slant "
                     "(Whole VC, 4 objects pooled)", fontsize=11, color=TEXT)
    save(fig, name)


RC_LINES = {"split_half": ("split_half", NULL_COLOR, "--", "Perceived: first vs second half"),
            "main": ("main", TEXT, "-", "Perceived vs reconstructed")}


def plot_rc(rc, variants=VARIANTS, name="analysis2_rc.png", lines=None):
    """lines: list of (test, color, linestyle, label); default = split half (gray dashed) + main (black)."""
    lines = lines or [RC_LINES["split_half"], RC_LINES["main"]]
    nv = len(variants)
    fig, axes = plt.subplots(nv, 4, figsize=(14, 0.8 + 2.55 * nv), sharex=True, sharey=True, squeeze=False)
    for i, v in enumerate(variants):
        for j, stim in enumerate(STIMULI):
            ax = axes[i, j]
            for test, color, ls, lab in lines:
                g = rc[(rc.variant == v) & (rc.test == test) & (rc.stimulus == stim)].sort_values("nominal_deg")
                ax.plot(g.nominal_deg, g.r_c, color=color, linestyle=ls, linewidth=2, marker="o",
                        markersize=5, markeredgecolor="white", markeredgewidth=1, label=lab)
            ax.axhline(0, color="#999999", linewidth=1)
            style(ax)
            ax.set_ylim(-1.05, 1.05)
            ax.set_xticks(sorted(rc[rc.variant.isin(variants)].nominal_deg.unique()))
            ax.tick_params(axis="x", labelrotation=90)
            if i == 0:
                ax.set_title(STIM_LABEL[stim], fontsize=10, color=TEXT)
            if j == 0:
                ax.set_ylabel((VARIANT_LABEL[v].replace(", ", ",\n") + "\n\n" if nv > 1 else "") + "r_c",
                              fontsize=9, color=TEXT)
            if i == nv - 1:
                ax.set_xlabel("Nominal slant (deg)", fontsize=9, color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02 if nv > 1 else -0.2))
    title = f"Between-subject correlation r_c per condition (Whole VC; {int(rc.n_subjects.max())} subjects)"
    if len(lines) == 1:
        title = (f"Between-subject correlation r_c per condition: {lines[0][3].lower()}\n"
                 f"(Whole VC; {int(rc.n_subjects.max())} subjects)")
    if nv == 1:
        title += "\n" + VARIANT_LABEL[variants[0]]
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.subplots_adjust(top=0.78 if nv == 1 else 0.93)
    save(fig, name)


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


def plot_permutation_hist(summary, test, color, name, variants=VARIANTS):
    """Permutation null of R (all n! relabelings, gray histogram) and the true pairing (vertical line),
    one panel per variant."""
    tlab = {"main": "Perceived vs reconstructed", "split_half": "Perceived: first vs second half"}[test]
    fig, axes = plt.subplots(len(variants), 1, figsize=(6.2, 1.2 + 2.4 * len(variants)), sharex=True,
                             squeeze=False)
    bins = np.arange(-1, 1.0001, 0.05)
    for ax, v in zip(axes[:, 0], variants):
        null = pd.read_csv(STAT_DIR / "analysis2" / f"null_{v}_{test}.csv")
        r = summary[(summary.variant == v) & (summary.test == test)].iloc[0]
        counts, _, _ = ax.hist(null.R, bins=bins, color=NULL_COLOR, edgecolor="white", linewidth=0.6)
        ax.set_ylim(0, counts.max() * 1.5)   # headroom for the label of the true pairing
        ax.axvline(r.R, color=color, linewidth=2.2)
        ax.text(r.R, 1.0, f" R = {r.R:.2f}\n p = {r.p_one_sided:.3f}", transform=ax.get_xaxis_transform(),
                color=color, fontsize=9, va="top", ha="left")
        style(ax)
        ax.set_xlim(-1, 1)
        ax.set_ylabel("Number of\nrelabelings", fontsize=9, color=TEXT)
        if len(variants) > 1:
            ax.set_title(VARIANT_LABEL[v] + (" (main)" if v == MAIN_VARIANT else ""), fontsize=10, color=TEXT)
    axes[-1, 0].set_xlabel("R = mean r_c over conditions", fontsize=9, color=TEXT)
    n = int(summary.n_permutations.iloc[0])
    n_subj = len(summary.subjects.iloc[0].split())
    handles = [plt.Rectangle((0, 0), 1, 1, color=NULL_COLOR, label=f"all {n} subject relabelings"),
               plt.Line2D([], [], color=color, linewidth=2.2, label="true pairing")]
    axes[0, 0].legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    title = f"Permutation test: {tlab}\n(Whole VC; {n_subj} subjects; one-sided p, min p = 1/{n})"
    if len(variants) == 1:
        title += "\n" + VARIANT_LABEL[variants[0]]
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout()
    save(fig, name)


def plot_subject_slopes(ss, variant):
    s = ss[ss.variant == variant]
    vals = s[["b_perc_on_stim", "b_pred_on_stim"]].to_numpy()
    lo = min(0.0, np.floor(np.nanmin(vals) * 2) / 2)   # same range on both axes (aspect equal)
    hi = max(2.0, np.ceil(np.nanmax(vals) * 2) / 2)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.3), sharex=True, sharey=True)
    for ax, stim in zip(axes, STIMULI):
        g = s[s.stimulus == stim]
        ax.plot([lo, hi], [lo, hi], color="#bbbbbb", linewidth=1, linestyle="--", zorder=0)
        for _, r in g.iterrows():
            ax.plot(r.b_perc_on_stim, r.b_pred_on_stim, "o", color=SUBJECT_COLOR[r.subject], markersize=8,
                    markeredgecolor="white", markeredgewidth=1, label=r.subject)
        r_subj = g.b_perc_on_stim.corr(g.b_pred_on_stim)   # Pearson r across the subjects (descriptive)
        ax.text(0.04, 0.96, f"r = {r_subj:.2f} (n = {len(g)})", transform=ax.transAxes, fontsize=9,
                color=TEXT, va="top", ha="left")
        style(ax, grid_axis="both")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks(np.arange(lo, hi + 1e-9, 0.5))
        ax.set_yticks(np.arange(lo, hi + 1e-9, 0.5))
        ax.set_aspect("equal")
        ax.set_title(STIM_LABEL[stim], fontsize=10, color=TEXT)
        ax.set_xlabel("Perceptual slope\n(perceived on stimulus)", fontsize=9, color=TEXT)
    axes[0].set_ylabel("Reconstruction slope\n(reconstructed on stimulus)", fontsize=9, color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(f"Analysis 2 (sub): per-subject OLS slopes — {VARIANT_LABEL[variant]}, Whole VC "
                 "(dashed: identity)", fontsize=11, color=TEXT)
    fig.subplots_adjust(top=0.98)
    save(fig, "analysis2_subject_slopes.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default=MAIN_VARIANT, help="variant for the scatter figures")
    a = ap.parse_args()
    a1 = STAT_DIR / "analysis1"
    a2 = STAT_DIR / "analysis2"
    slopes = pd.read_csv(a1 / "slopes_all.csv")
    # reconstruction slopes (red = on perceived, gray = on stimulus = the manuscript's slope)
    plot_slopes(slopes, ["all"] + STIMULI,
                [("recon", "theta_perc", PERC_COLOR, "o", "Reconstructed on perceived"),
                 ("recon", "theta_stim", STIM_COLOR, "s", "Reconstructed on stimulus")],
                "Analysis 1: slopes of the reconstructed slant (Whole VC; {n_subj} subjects; 95% CI by Kenward–Roger)",
                "analysis1_slopes.png")
    plot_slopes(slopes, ["all"] + STIMULI,
                [("recon", "theta_perc", PERC_COLOR, "o", "Reconstructed on perceived"),
                 ("recon", "theta_stim", STIM_COLOR, "s", "Reconstructed on stimulus")],
                "Slopes of the reconstructed slant\n(Whole VC; {n_subj} subjects; 95% CI by Kenward–Roger)",
                "analysis1_slopes_main.png", highlight_all=False, variants=[MAIN_VARIANT])
    # perceptual gain (a different model; supplementary): perceived on stimulus, per object
    plot_slopes(slopes, STIMULI,
                [("perception", "theta_stim", PERCEPTION_COLOR, "^", "Perceived on stimulus")],
                "Analysis 1 (supplementary): slopes of the perceived slant on the stimulus slant "
                "({n_subj} subjects; 95% CI by Kenward–Roger)",
                "analysis1_perception_slopes.png", highlight_all=False)
    plot_slopes(slopes, STIMULI,
                [("perception", "theta_stim", PERCEPTION_COLOR, "^", "Perceived on stimulus")],
                "Slopes of the perceived slant on the stimulus slant\n({n_subj} subjects; 95% CI by Kenward–Roger)",
                "analysis1_perception_slopes_main.png", highlight_all=False, variants=[MAIN_VARIANT])
    data = pd.concat([pd.read_csv(a1 / v / "data.csv").assign(variant=v) for v in VARIANTS], ignore_index=True)
    plot_scatter(data, slopes, a.variant, "perc_deg", PER, "theta_perc", "analysis1_scatter_perceived.png",
                 PERC_COLOR)
    plot_scatter(data, slopes, a.variant, "stim_deg", EXP, "theta_stim", "analysis1_scatter_stimulus.png",
                 STIM_COLOR)
    sp = pd.read_csv(a1 / "spearman_all.csv")
    plot_spearman(sp)
    plot_spearman(sp, variants=[MAIN_VARIANT], name="analysis1_spearman_main.png")
    rc = pd.read_csv(a2 / "rc.csv")
    plot_rc(rc)
    main_line = [("main", PERC_COLOR, "-", "Perceived vs reconstructed")]
    split_line = [("split_half", SPLIT_COLOR, "-", "Perceived: first vs second half")]
    # perceived vs reconstructed (red, as the permutation figure) with the split-half r_c as a dashed
    # reference (blue, as the split-half figures)
    both_lines = [("split_half", SPLIT_COLOR, "--", "Perceived: first vs second half"), main_line[0]]
    plot_rc(rc, variants=[MAIN_VARIANT], name="analysis2_rc_main.png", lines=both_lines)
    plot_rc(rc, variants=[MAIN_VARIANT], name="analysis2_rc_splithalf_main.png", lines=split_line)
    plot_rc(rc, name="analysis2_rc_all.png", lines=both_lines)
    plot_rc(rc, name="analysis2_rc_splithalf_all.png", lines=split_line)
    plot_permutation(pd.read_csv(a2 / "summary.csv"))
    summary2 = pd.read_csv(a2 / "summary.csv")
    plot_permutation_hist(summary2, "main", PERC_COLOR, "analysis2_permutation_main.png", variants=[MAIN_VARIANT])
    plot_permutation_hist(summary2, "split_half", SPLIT_COLOR, "analysis2_permutation_splithalf_main.png",
                          variants=[MAIN_VARIANT])
    plot_permutation_hist(summary2, "main", PERC_COLOR, "analysis2_permutation_all.png")
    plot_permutation_hist(summary2, "split_half", SPLIT_COLOR, "analysis2_permutation_splithalf_all.png")
    plot_subject_slopes(pd.read_csv(a1 / "subject_slopes_all.csv"), a.variant)


if __name__ == "__main__":
    main()
