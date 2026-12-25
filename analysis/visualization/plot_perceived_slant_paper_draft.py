"""Draft supplementary figure of the behavioral (perceived-slant) experiment for the revised manuscript.

A provisional figure for discussing content; the final layout is made by the figure owner from the
per-panel source data written next to it.

Panels (main variant: ±60° excluded, Curved kept, Whole VC):
  (a) Curved rate per subject vs |nominal slant| (15-60 deg; ±60 shown on purpose), plus the 5-subject mean.
      Denominator = all rated trials (Clear slant / Curved / Not fused / Forgot) in ratings.csv, as in the
      behavioral repo's summarize_ratings.py.
  (b) Perceived vs stimulus slant per object. One point = the mean of the 5 subjects' theta_perc for one
      condition (theta_perc = per subject x condition mean of Clear + Curved trials); error bar = SD across
      subjects; x = theta_stim (geometric slant recomputed for the presentation geometry), top axis = nominal
      slant; dashed = y = x; solid = fixed effect of theta_perc ~ theta_stim + (theta_stim | subject), fitted
      on the 30 subject x condition points (fit_perceived_slant_analysis1.py), slope [95% CI] printed.
  (c) Slope [95% CI] of theta_pred on theta_perc and on theta_stim, 4 objects pooled and per object.
  (d) Permutation tests of the individual-difference analysis: R over the 120 subject relabelings (gray)
      and of the true pairing (line); perceived first vs second half (the prerequisite check; kept next to
      the main test so the reader can see that the same test does detect a correspondence when there is
      one), and perceived vs reconstructed.

Outputs (outputs/visualization/perceived_slant/paper_draft/):
  behavior_supplementary_draft.{png,pdf}
  source_data_panel_{a,b_points,b_fits,c,d_null,d_observed}.csv

USAGE (from analysis/):  PYTHONPATH=src python3 visualization/plot_perceived_slant_paper_draft.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_perceived_slant import (EXP, PER, PERC_COLOR, SPLIT_COLOR, STAT_DIR, STIM_COLOR,  # noqa: E402
                                  STIM_LABEL, STIMULI, SUBJECT_COLOR, TEXT, NULL_COLOR, style)

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
RATINGS = ANALYSIS_DIR.parent / "data" / "perceived_slant" / "ratings.csv"
OUT = ANALYSIS_DIR / "outputs" / "visualization" / "perceived_slant" / "paper_draft"
VARIANT = "excl60_withCurved"
MAGS = [15, 30, 45, 60]
PANEL_KW = dict(fontsize=13, fontweight="bold", color=TEXT, va="bottom", ha="left")


def panel_a(ax):
    d = pd.read_csv(RATINGS)
    d["mag"] = d.nominal_deg.abs()
    t = (d.assign(curved=d.rating == "curved").groupby(["subject", "mag"])
         .agg(n_trials=("curved", "size"), n_curved=("curved", "sum")).reset_index())
    t["rate"] = t.n_curved / t.n_trials
    for s, g in t.groupby("subject"):
        ax.plot(g.mag, g.rate * 100, marker="o", color=SUBJECT_COLOR[s], linewidth=1.5, markersize=5,
                markeredgecolor="white", label=s)
    m = t.groupby("mag").rate.mean() * 100
    ax.plot(m.index, m.values, color="#222222", linewidth=3, label="Mean")
    ax.set_xticks(MAGS)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("|Nominal slant| (deg)", fontsize=9, color=TEXT)
    ax.set_ylabel("Curved (% of trials)", fontsize=9, color=TEXT)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    style(ax)
    return t


def panel_b(axes):
    d = pd.read_csv(STAT_DIR / "analysis1" / VARIANT / "data.csv")
    d = d[d.roi == "WholeVC"]
    pts = (d.groupby(["stimulus", "nominal_deg", "stim_deg"]).perc_deg
           .agg(mean="mean", sd="std", n_subjects="size").reset_index())
    sl = pd.read_csv(STAT_DIR / "analysis1" / "slopes_all.csv")
    fits = sl[(sl.variant == VARIANT) & (sl.analysis == "perception")][
        ["stimulus", "slope", "ci_low", "ci_high", "intercept", "n_obs"]]
    lim = 45
    for ax, stim in zip(axes, STIMULI):
        p = pts[pts.stimulus == stim].sort_values("stim_deg")
        f = fits[fits.stimulus == stim].iloc[0]
        ax.plot([-lim, lim], [-lim, lim], color="#999999", linestyle="--", linewidth=1, zorder=0)
        xs = np.array([p.stim_deg.min() - 3, p.stim_deg.max() + 3])
        ax.plot(xs, f.intercept + f.slope * xs, color=TEXT, linewidth=1.5, zorder=1)
        ax.errorbar(p.stim_deg, p["mean"], yerr=p.sd, fmt="o", color=TEXT, markersize=5, capsize=2,
                    markeredgecolor="white", elinewidth=1, zorder=2)
        ax.text(0.04, 0.96, f"slope {f.slope:.2f}\n[{f.ci_low:.2f}, {f.ci_high:.2f}]", transform=ax.transAxes,
                fontsize=8, color=TEXT, va="top")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([-40, -20, 0, 20, 40])
        ax.set_yticks([-40, -20, 0, 20, 40])
        ax.set_title(STIM_LABEL[stim], fontsize=10, color=TEXT, pad=24)
        ax.set_xlabel(EXP, fontsize=9, color=TEXT)
        top = ax.secondary_xaxis("top")
        top.set_xticks(p.stim_deg.tolist())
        top.set_xticklabels([f"{n:+d}" for n in p.nominal_deg], fontsize=6.5, color="#777777")
        top.set_xlabel("Nominal slant (deg)", fontsize=7, color="#777777", labelpad=2)
        top.tick_params(length=2, colors="#777777")
        top.spines["top"].set_color("#cccccc")
        style(ax, grid_axis=None)
    axes[0].set_ylabel(PER, fontsize=9, color=TEXT)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    return pts, fits


def panel_c(ax):
    sl = pd.read_csv(STAT_DIR / "analysis1" / "slopes_all.csv")
    s = sl[(sl.variant == VARIANT) & (sl.analysis == "recon") & (sl.roi == "WholeVC")]
    rows = ["all"] + STIMULI
    marks = [("theta_perc", PERC_COLOR, "o", "on perceived slant"),
             ("theta_stim", STIM_COLOR, "s", "on stimulus slant")]
    out = []
    for i, stim in enumerate(rows):
        for k, (pred, color, m, _) in enumerate(marks):
            r = s[(s.predictor == pred) & (s.stimulus == stim)].iloc[0]
            y = i + (k - 0.5) * 0.26
            ax.plot([r.ci_low, r.ci_high], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(r.slope, y, marker=m, color=color, markersize=7, markeredgecolor="white", linestyle="none")
            out.append(r[["stimulus", "predictor", "n_obs", "slope", "ci_low", "ci_high"]])
    ax.axvline(1, color="#999999", linestyle="--", linewidth=1, zorder=0)
    ax.axvline(0, color="#cccccc", linewidth=1, zorder=0)
    ax.axhspan(-0.5, 0.5, color="#f2f2f2", zorder=-1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([STIM_LABEL[r] for r in rows], fontsize=9, color=TEXT)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Slope of reconstructed slant (95% CI)", fontsize=9, color=TEXT)
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=2, markersize=7, markeredgecolor="white",
                          label=lab) for _, c, m, lab in marks]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="lower right")
    style(ax, grid_axis="x")
    return pd.DataFrame(out)


def panel_d(axes):
    summ = pd.read_csv(STAT_DIR / "analysis2" / "summary.csv")
    tests = [("split_half", SPLIT_COLOR, "Perceived: first vs second half"),
             ("main", PERC_COLOR, "Perceived vs reconstructed")]
    nulls, obs = [], []
    for ax, (test, color, title) in zip(axes, tests):
        null = pd.read_csv(STAT_DIR / "analysis2" / f"null_{VARIANT}_{test}.csv")
        r = summ[(summ.variant == VARIANT) & (summ.test == test)].iloc[0]
        ax.hist(null.R, bins=np.linspace(-1, 1, 21), color=NULL_COLOR, edgecolor="white")
        ax.axvline(r.R, color=color, linewidth=2.5)
        ax.text(0.03, 0.95, f"R = {r.R:.2f}\np = {r.p_one_sided:.3f}", transform=ax.transAxes, fontsize=8,
                color=color, va="top")
        ax.set_xlim(-1, 1)
        ax.set_title(title, fontsize=9, color=TEXT)
        ax.set_xlabel("R (mean between-subject r)", fontsize=9, color=TEXT)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        style(ax)
        nulls.append(null.assign(test=test))
        obs.append(r[["test", "R", "p_one_sided", "n_permutations", "n_conditions_used"]])
    axes[0].set_ylabel("Relabelings", fontsize=9, color=TEXT)
    return pd.concat(nulls, ignore_index=True), pd.DataFrame(obs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 8.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.45)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.15, 4.3], wspace=0.22)
    top_b = top[1].subgridspec(1, 4, wspace=0.12)
    bot = gs[1].subgridspec(1, 3, width_ratios=[1.5, 1, 1], wspace=0.3)
    ax_a = fig.add_subplot(top[0])
    ax_b = [fig.add_subplot(top_b[i]) for i in range(4)]
    ax_c = fig.add_subplot(bot[0])
    ax_d = [fig.add_subplot(bot[1]), fig.add_subplot(bot[2])]
    ta = panel_a(ax_a)
    pts, fits = panel_b(ax_b)
    tc = panel_c(ax_c)
    dnull, dobs = panel_d(ax_d)
    fig.canvas.draw()
    for ax, lab in [(ax_a, "a"), (ax_b[0], "b"), (ax_c, "c"), (ax_d[0], "d")]:
        bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.text(bb.x0 - 0.005, bb.y1 + 0.005, lab, **PANEL_KW)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"behavior_supplementary_draft.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    ta.to_csv(OUT / "source_data_panel_a.csv", index=False)
    pts.to_csv(OUT / "source_data_panel_b_points.csv", index=False)
    fits.to_csv(OUT / "source_data_panel_b_fits.csv", index=False)
    tc.to_csv(OUT / "source_data_panel_c.csv", index=False)
    dnull.to_csv(OUT / "source_data_panel_d_null.csv", index=False)
    dobs.to_csv(OUT / "source_data_panel_d_observed.csv", index=False)
    print(OUT)


if __name__ == "__main__":
    main()
