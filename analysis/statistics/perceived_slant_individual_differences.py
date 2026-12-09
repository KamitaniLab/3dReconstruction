"""Analysis 2 of the perceived-slant study: do between-subject differences in perceived slant go with
between-subject differences in reconstructed slant, within the same stimulus condition?

Inputs (data/perceived_slant/): theta_pred.csv, perceived_slant.csv (see fit_perceived_slant_analysis1.py).
Whole VC only. For each exclusion variant (excl60/incl60 x clearOnly/withCurved):

1. r_c: per condition c (stimulus x nominal slant), the Pearson correlation across subjects between
   theta_perc (mean of the subject's angle trials) and theta_pred. Only subjects with a theta_perc in
   c are used; r_c is left out (NaN) if fewer than 3 subjects remain or either side is constant.
2. Statistic R = mean of r_c over the conditions. Null distribution: every relabeling pi of the
   subjects on the perception side (n! permutations, the same pi in all conditions); for each pi,
   r_c(pi) pairs theta_perc of subject pi(i) with theta_pred of subject i. One-sided p =
   #{pi : R(pi) >= R(identity)} / n!.
3. Prerequisite (split halves): the same statistic and test with theta_perc of the first half of the
   subject's runs (runs 1..floor(n/2) in time order) in place of theta_perc and that of the second
   half in place of theta_pred.
4. Sub-analysis: mean r_c per stimulus and r_c per condition (no test).

Outputs: outputs/statistics/perceived_slant/analysis2/
  summary.csv            variant x test (main / split_half): R, p, n_permutations, n_conditions used
  rc.csv                 variant x test x condition: r_c, n_subjects
  rc_by_stimulus.csv     variant x test x stimulus: mean r_c
  null_<variant>_<test>.csv  R(pi) for every permutation (identity first)

USAGE (from analysis/; host or container):  PYTHONPATH=src python3 statistics/perceived_slant_individual_differences.py
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ANALYSIS_DIR.parent
DATA_DIR = REPO_ROOT / "data" / "perceived_slant"
DEFAULT_OUT = ANALYSIS_DIR / "outputs" / "statistics" / "perceived_slant" / "analysis2"
WHOLE_VISUAL_ROI = "WholeVC"
STIMULI = ["horizontal_thin_bar", "horizontal_thick_bar", "horizontal_cylinder", "vertical_thin_bar"]
VARIANTS = [(incl60, curved) for incl60 in (False, True) for curved in (False, True)]
MIN_SUBJECTS = 3


def variant_name(incl60: bool, curved: bool) -> str:
    return f"{'incl60' if incl60 else 'excl60'}_{'withCurved' if curved else 'clearOnly'}"


def select_trials(perc: pd.DataFrame, *, incl60: bool, curved: bool) -> pd.DataFrame:
    d = perc if curved else perc[perc["rating"] == "clear"]
    return d if incl60 else d[d["nominal_deg"].abs() != 60]


def condition_matrix(values: pd.DataFrame, col: str, subjects: list[str], conditions: list[tuple]) -> np.ndarray:
    """conditions x subjects array of `col` (NaN where missing)."""
    m = values.set_index(["stimulus", "nominal_deg", "subject"])[col]
    return np.array([[m.get((s, n, subj), np.nan) for subj in subjects] for s, n in conditions], dtype=float)


def rc_per_condition(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pearson r across subjects (columns) per condition (rows); x and y are aligned by column."""
    r = np.full(x.shape[0], np.nan)
    n = np.zeros(x.shape[0], dtype=int)
    for c in range(x.shape[0]):
        ok = ~np.isnan(x[c]) & ~np.isnan(y[c])
        n[c] = ok.sum()
        if n[c] >= MIN_SUBJECTS and np.ptp(x[c, ok]) > 0 and np.ptp(y[c, ok]) > 0:
            r[c] = np.corrcoef(x[c, ok], y[c, ok])[0, 1]
    return r, n


def permutation_test(x: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray]:
    """x: perception side, y: reconstruction side (conditions x subjects). Relabel the columns of x."""
    n_subj = x.shape[1]
    stats = []
    for pi in itertools.permutations(range(n_subj)):   # identity first
        r, _ = rc_per_condition(x[:, list(pi)], y)
        stats.append(np.nanmean(r))
    stats = np.array(stats)
    obs = stats[0]
    p = float(np.mean(stats >= obs - 1e-12))
    return float(obs), p, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    pred = pd.read_csv(a.data_dir / "theta_pred.csv")
    pred = pred[pred["roi"] == WHOLE_VISUAL_ROI]
    perc = pd.read_csv(a.data_dir / "perceived_slant.csv")
    subjects = sorted(perc["subject"].unique())
    a.out.mkdir(parents=True, exist_ok=True)

    n_runs = perc.groupby("subject")["run"].max()
    perc = perc.assign(half=np.where(perc["run"] <= perc["subject"].map(n_runs) // 2, "first", "second"))

    summary, rc_rows = [], []
    for incl60, curved in VARIANTS:
        name = variant_name(incl60, curved)
        d = select_trials(perc, incl60=incl60, curved=curved)
        conditions = sorted({(s, n) for s, n in zip(pred["stimulus"], pred["nominal_deg"])
                             if incl60 or abs(n) != 60}, key=lambda c: (STIMULI.index(c[0]), c[1]))
        keys = ["subject", "stimulus", "nominal_deg"]
        tp = d.groupby(keys)["perc_deg"].mean().reset_index()
        halves = d.groupby(keys + ["half"])["perc_deg"].mean().unstack("half").reset_index()
        tests = {
            "main": (condition_matrix(tp, "perc_deg", subjects, conditions),
                     condition_matrix(pred, "pred_deg", subjects, conditions)),
            "split_half": (condition_matrix(halves, "first", subjects, conditions),
                           condition_matrix(halves, "second", subjects, conditions)),
        }
        for test, (x, y) in tests.items():
            obs, p, null = permutation_test(x, y)
            r, n = rc_per_condition(x, y)
            summary.append({"variant": name, "test": test, "R": obs, "p_one_sided": p,
                            "n_permutations": len(null), "min_p": 1 / len(null),
                            "n_conditions_used": int(np.sum(~np.isnan(r))), "n_conditions": len(conditions),
                            "subjects": " ".join(subjects)})
            pd.DataFrame({"permutation": range(len(null)), "R": null}).to_csv(
                a.out / f"null_{name}_{test}.csv", index=False)
            for (s, nom), rc, nc in zip(conditions, r, n):
                rc_rows.append({"variant": name, "test": test, "stimulus": s, "nominal_deg": nom,
                                "r_c": rc, "n_subjects": nc})

    summary = pd.DataFrame(summary)
    rc = pd.DataFrame(rc_rows)
    by_stim = (rc.groupby(["variant", "test", "stimulus"], sort=False)
               .agg(mean_r_c=("r_c", "mean"), n_conditions_used=("r_c", "count")).reset_index())
    summary.to_csv(a.out / "summary.csv", index=False)
    rc.to_csv(a.out / "rc.csv", index=False)
    by_stim.to_csv(a.out / "rc_by_stimulus.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(by_stim.set_index(["variant", "test", "stimulus"])["mean_r_c"].unstack("stimulus")[STIMULI]
          .round(2).to_string())
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()
