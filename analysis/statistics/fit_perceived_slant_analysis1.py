"""Analysis 1 of the perceived-slant study: is the reconstructed slant better predicted by the
perceived slant or by the stimulus slant?

Inputs (data/perceived_slant/):
  theta_pred.csv       from statistics/export_theta_pred.py (host)
  perceived_slant.csv  from RDSSlantJudgmentBehavior/analysis/export_perceived_slant.py (one row per
                       angle trial: subject, run, trial, stimulus, nominal_deg, rating, perc_deg)

theta_perc = mean of the subject's angle trials in the condition (stimulus x nominal slant). The four
exclusion variants (2 x 2) are all computed:
  excl60 / incl60          +-60 deg conditions left out / kept
  clearOnly / withCurved   Curved trials left out / kept (Not fused and Forgot have no angle)
A subject x condition with no trial left is dropped. Both models of a comparison are fitted on the
same rows (the subject x conditions that have a theta_perc).

Models (lmerTest, REML, Kenward-Roger; both variables z-scored over the rows used and the slope
converted back to deg/deg with sd_y / sd_x; 95% CI from emmeans::emtrends; uncorrelated random
intercept and slope per subject, (x || subject), following the 2026-12-16 manuscript change proposal;
singular fits flagged with lme4::isSingular, default tol 1e-4):
  pred ~ perc + (perc || subject)   and   pred ~ stim + (stim || subject)
    pooled over the 4 stimuli (main) and per stimulus (sub), Whole VC; pooled per sub-ROI (descriptive)
  perc ~ stim + (stim || subject)  per stimulus (perception slope, auxiliary)
Also: per-subject Spearman rho(perc, pred) and rho(stim, pred) over the conditions (Whole VC), and
per-subject OLS slopes b (perc on stim) and b' (pred on stim) per stimulus.

paper_reproduction.csv: pred ~ stim per stimulus, Whole VC, +-60 excluded, all subjects of
theta_pred.csv (with the original reconstructions and (x | subject) this equals the submitted
Table S1: 0.772, 1.113, 1.154, 0.372).

Outputs: outputs/statistics/perceived_slant/analysis1/
  paper_reproduction.csv, slopes_all.csv, spearman_all.csv, subject_slopes_all.csv (all variants)
  <variant>/{slopes.csv, spearman.csv, subject_slopes.csv, data.csv}

USAGE (inside the analysis container, from analysis/):
  ./scripts/docker_shell.sh python statistics/fit_perceived_slant_analysis1.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import rpy2.robjects as ro
from rpy2.rinterface_lib import callbacks
from scipy import stats as spstats

from recon3d.contour_slant import STIMULI
from recon3d.metadata import SUBROIS, WHOLE_VISUAL_ROI
from recon3d.stats.emmeans import estimate_emtrends
from recon3d.stats.frequentist_lmm import LMMHelper

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ANALYSIS_DIR.parent
DATA_DIR = REPO_ROOT / "data" / "perceived_slant"
DEFAULT_OUT = ANALYSIS_DIR / "outputs" / "statistics" / "perceived_slant" / "analysis1"
FORMULA = "y_z ~ x_z + (x_z || subject)"
VARIANTS = [(incl60, curved) for incl60 in (False, True) for curved in (False, True)]
VAR_NAME = {"perc": "theta_perc", "stim": "theta_stim", "pred": "theta_pred"}


def variant_name(incl60: bool, curved: bool) -> str:
    return f"{'incl60' if incl60 else 'excl60'}_{'withCurved' if curved else 'clearOnly'}"


def theta_perc(perc: pd.DataFrame, *, incl60: bool, curved: bool) -> pd.DataFrame:
    d = perc if curved else perc[perc["rating"] == "clear"]
    if not incl60:
        d = d[d["nominal_deg"].abs() != 60]
    return (d.groupby(["subject", "stimulus", "nominal_deg"])
            .agg(perc_deg=("perc_deg", "mean"), n_trials=("perc_deg", "size")).reset_index())


def joined(pred: pd.DataFrame, perc: pd.DataFrame, *, incl60: bool, curved: bool) -> pd.DataFrame:
    """theta_pred rows (all ROIs) of the subject x conditions that have a theta_perc."""
    p = theta_perc(perc, incl60=incl60, curved=curved)
    d = pred.merge(p, on=["subject", "stimulus", "nominal_deg"], how="inner", validate="many_to_one")
    return d.rename(columns={"true_deg": "stim_deg"})


def fit_slope(d: pd.DataFrame, x: str, y: str, model_name: str) -> dict:
    """y ~ x + (x | subject) with KR; slope in original units (deg/deg) with 95% CI, and the fixed
    intercept in deg (for drawing the fitted line)."""
    df = pd.DataFrame({"subject": d["subject"].astype(str).to_numpy(),
                       "x": d[f"{x}_deg"].to_numpy(float), "y": d[f"{y}_deg"].to_numpy(float)})
    sd_x, sd_y = df["x"].std(ddof=0), df["y"].std(ddof=0)
    row = {"predictor": VAR_NAME[x], "response": VAR_NAME[y], "n_obs": len(df),
           "n_subjects": df["subject"].nunique(), "sd_x": sd_x, "sd_y": sd_y}
    log = io.StringIO()
    r_msgs: list[str] = []
    saved = callbacks.consolewrite_warnerror
    callbacks.consolewrite_warnerror = r_msgs.append   # R warnings, printed immediately (warn = 1)
    ro.r("options(warn = 1)")
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        fitted = LMMHelper.fit_lmm_r(df, FORMULA, backend="lmerTest", df_method="Kenward-Roger",
                                     zscore_cols=["x", "y"], zscore_inplace=False,
                                     ensure_factor_cols=["subject"], model_name=model_name)
        tr = estimate_emtrends(fitted, x_var="x_z", specs="1",
                               denorm_slope=lambda v, du: v * du["y"].std(ddof=0) / du["x"].std(ddof=0),
                               one_sided=">")
    callbacks.consolewrite_warnerror = saved
    t = tr.iloc[0]
    intercept_z = float(ro.r(f"unname(lme4::fixef({model_name})[1])")[0])
    mean_x, mean_y = df["x"].mean(), df["y"].mean()
    row.update({"slope": t["slope_orig"], "ci_low": t["lower.CL_orig"], "ci_high": t["upper.CL_orig"],
                "slope_z": t["slope_z"], "df": t.get("df", np.nan),
                # fixed intercept, back to deg: y = mean_y + sd_y * (a_z + b_z * (x - mean_x) / sd_x)
                "intercept_z": intercept_z, "mean_x": mean_x, "mean_y": mean_y,
                "intercept": mean_y + sd_y * intercept_z - t["slope_orig"] * mean_x,
                "singular": bool(ro.r(f"lme4::isSingular({model_name})")[0]),
                "r_warnings": " ".join(" ".join(r_msgs).split())})
    return row


def slopes_for_variant(d: pd.DataFrame, tag: str) -> pd.DataFrame:
    rows = []
    whole = d[d["roi"] == WHOLE_VISUAL_ROI]
    scopes = [("pooled", WHOLE_VISUAL_ROI, "all", whole)]
    scopes += [("per_stimulus", WHOLE_VISUAL_ROI, s, whole[whole["stimulus"] == s]) for s in STIMULI]
    scopes += [("per_roi", r, "all", d[d["roi"] == r]) for r in SUBROIS]
    for k, (scope, roi, stim, sub) in enumerate(scopes):
        for x in ("perc", "stim"):
            r = fit_slope(sub, x, "pred", f"m_{tag}_{k}_{x}")
            rows.append({"analysis": "recon", "scope": scope, "roi": roi, "stimulus": stim, **r})
    # perception slope per stimulus (one theta_perc per subject x condition: use the Whole VC rows)
    for k, s in enumerate(STIMULI):
        r = fit_slope(whole[whole["stimulus"] == s], "stim", "perc", f"m_{tag}_perc_{k}")
        rows.append({"analysis": "perception", "scope": "per_stimulus", "roi": "-", "stimulus": s, **r})
    return pd.DataFrame(rows)


def spearman_for_variant(d: pd.DataFrame) -> pd.DataFrame:
    whole = d[d["roi"] == WHOLE_VISUAL_ROI]
    rows = []
    for stim in ["all"] + STIMULI:
        w = whole if stim == "all" else whole[whole["stimulus"] == stim]
        for subj, g in w.groupby("subject", observed=True):
            rows.append({"stimulus": stim, "subject": subj, "n_conditions": len(g),
                         "rho_perc_pred": spstats.spearmanr(g["perc_deg"], g["pred_deg"]).statistic,
                         "rho_stim_pred": spstats.spearmanr(g["stim_deg"], g["pred_deg"]).statistic})
    return pd.DataFrame(rows)


def subject_slopes_for_variant(d: pd.DataFrame) -> pd.DataFrame:
    whole = d[d["roi"] == WHOLE_VISUAL_ROI]
    rows = []
    for (stim, subj), g in whole.groupby(["stimulus", "subject"], observed=True):
        b = np.polyfit(g["stim_deg"], g["perc_deg"], 1)
        b2 = np.polyfit(g["stim_deg"], g["pred_deg"], 1)
        rows.append({"stimulus": stim, "subject": subj, "n_conditions": len(g),
                     "b_perc_on_stim": b[0], "a_perc_on_stim": b[1],
                     "b_pred_on_stim": b2[0], "a_pred_on_stim": b2[1]})
    return pd.DataFrame(rows)


def paper_reproduction(pred: pd.DataFrame) -> pd.DataFrame:
    w = pred[(pred["roi"] == WHOLE_VISUAL_ROI) & (pred["nominal_deg"].abs() != 60)].rename(columns={"true_deg": "stim_deg"})
    rows = []
    for k, s in enumerate(STIMULI):
        rows.append({"stimulus": s, **fit_slope(w[w["stimulus"] == s], "stim", "pred", f"m_paper_{k}")})
    out = pd.DataFrame(rows)
    out["paper_table_s1"] = out["stimulus"].map({"horizontal_thin_bar": 0.772, "horizontal_thick_bar": 1.113,
                                                 "horizontal_cylinder": 1.154, "vertical_thin_bar": 0.372})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    pred = pd.read_csv(a.data_dir / "theta_pred.csv")
    perc = pd.read_csv(a.data_dir / "perceived_slant.csv")
    a.out.mkdir(parents=True, exist_ok=True)

    rep = paper_reproduction(pred)
    rep.to_csv(a.out / "paper_reproduction.csv", index=False)
    print(rep[["stimulus", "slope", "ci_low", "ci_high", "paper_table_s1", "singular"]].round(3).to_string())

    alls = {"slopes": [], "spearman": [], "subject_slopes": []}
    for incl60, curved in VARIANTS:
        name = variant_name(incl60, curved)
        d = joined(pred, perc, incl60=incl60, curved=curved)
        vdir = a.out / name
        vdir.mkdir(parents=True, exist_ok=True)
        d.to_csv(vdir / "data.csv", index=False)
        tables = {"slopes": slopes_for_variant(d, name.replace("-", "_")),
                  "spearman": spearman_for_variant(d),
                  "subject_slopes": subject_slopes_for_variant(d)}
        for key, t in tables.items():
            t.insert(0, "variant", name)
            t.to_csv(vdir / f"{key}.csv", index=False)
            alls[key].append(t)
        s = tables["slopes"]
        print(f"\n== {name}: subjects {sorted(d['subject'].unique())}, Whole VC rows {int((d['roi'] == WHOLE_VISUAL_ROI).sum())}")
        print(s[s["scope"] != "per_roi"][["analysis", "scope", "stimulus", "predictor", "n_obs", "slope",
                                         "ci_low", "ci_high", "singular"]].round(3).to_string(index=False))
    for key, ts in alls.items():
        pd.concat(ts, ignore_index=True).to_csv(a.out / f"{key}_all.csv", index=False)
    print(f"\nsaved to {a.out}")


if __name__ == "__main__":
    main()
