"""Export the reconstructed slant (theta_pred) of the contour-matched RDS trials to a CSV.

Calls build_contour_slant_dataframe (the same computation as fit_lmm_slope.py) with the +-60 deg
trials included, for every subject, ROI and stimulus, and adds the nominal slant so the table can be
joined with the perceived slant of the behavioral experiment. Run on the host (the reconstruction
directories under data/ are symlinks that do not resolve inside the analysis container); the LMMs
then read the CSV inside the container.

Columns: subject, roi, stimulus, test_dataset, stimulus_file, nominal_deg, true_deg (theta_stim),
pred_deg (theta_pred).

USAGE (from analysis/):  PYTHONPATH=src python3 statistics/export_theta_pred.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from recon3d.config import load_yaml_config
from recon3d.contour_slant import build_contour_slant_dataframe
from recon3d.metadata import CONTOUR_SLANT_TRIALS_INCLUDING_LARGEST_SLANT

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ANALYSIS_DIR.parent
DEFAULT_CONFIG = ANALYSIS_DIR / "configs" / "atlasnet.yaml"
DEFAULT_OUT = REPO_ROOT / "data" / "perceived_slant" / "theta_pred.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()

    model_name = load_yaml_config(a.config)["representation"]["reconstruction_name"]
    df = build_contour_slant_dataframe(data_root=a.data_root, model_name=model_name, include_largest_slant=True)
    nominal = {(stim, float(t["exp_true_deg"])): int(t["nominal_deg"])
               for stim, trials in CONTOUR_SLANT_TRIALS_INCLUDING_LARGEST_SLANT.items() for t in trials}
    df["nominal_deg"] = [nominal[(str(s), float(t))] for s, t in zip(df["stimulus"], df["true_deg"])]
    cols = ["subject", "roi", "stimulus", "test_dataset", "stimulus_file", "nominal_deg", "true_deg", "pred_deg"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(a.out, index=False)
    print(f"model: {model_name}")
    print(df.groupby(["roi", "stimulus"], observed=True).size().unstack().to_string())
    print(f"{len(df)} rows -> {a.out}")


if __name__ == "__main__":
    main()
