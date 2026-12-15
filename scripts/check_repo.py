"""Check a fresh clone: required files, demo, and (unless --quick) that the scripts reproduce the shipped results.

    python scripts/check_repo.py --quick              # files + demo, ~10 s, no download
    python scripts/check_repo.py                      # full check with the data in data/raw (~1 min)
    python scripts/check_repo.py --download           # full check, downloads the raw data from DfT instead
"""
import argparse, hashlib, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PREPARED_SHA256 = "50b43f1dcc3cb0662de0ce78ab2ff0a1ea2bb8b1d28aacae39d85f047fd6a1a8"
REQUIRED = [
    "README.md", "REPORT.md", "DATA_LICENCE.md", "requirements.txt", "environment.json", ".gitignore",
    "notebooks/01_data_preparation.ipynb", "notebooks/02_model_training.ipynb",
    "notebooks/03_evaluation.ipynb", "notebooks/04_demo_and_report.ipynb",
    "src/ts_common.py", "src/prepare_data.py", "src/train_evaluate.py", "src/demo.py",
    "data/prepared/dataset_manifest.json", "data/prepared/feature_audit.csv", "data/prepared/features.json",
    "data/prepared/split_assignments.csv", "data/prepared/target_mapping.json",
    "data/raw/dft-road-casualty-statistics-collision-2025.csv", "data/raw/dft-road-casualty-statistics-vehicle-2025.csv",
    "data/raw/dft-road-casualty-statistics-collision-2024.csv", "data/raw/dft-road-casualty-statistics-vehicle-2024.csv",
    "data/raw/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx",
    "data/prepared/collisions_2025_prepared.csv",
    "models/selected_pipeline.joblib", "models/decision_rule.json", "models/input_schema.json",
    "models/results_manifest.json", "models/selection.json", "models/cv_best.joblib", "models/Dummy_pipeline.joblib", "models/LogisticRegression_pipeline.joblib",
    "reference/v1_test_predictions.csv",
    "tables/test_predictions.csv", "tables/test_overall_metrics.csv", "tables/model_comparison.csv",
    "tables/bootstrap_ci.csv", "tables/vehicle_ablation.csv", "tables/temporal_validation.csv",
    "figures/confusion_matrices.png", "figures/calibration.png", "figures/severity_map_observed.html",
]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def run(args):
    t0 = time.time()
    res = subprocess.run([sys.executable] + [str(a) for a in args], capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"FAIL  {Path(args[0]).name} exited with {res.returncode}:\n{res.stderr[-3000:]}")
    print(f"      {Path(args[0]).name} finished in {time.time() - t0:.0f}s")
    return res.stdout

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only files + demo, no download or refit")
    ap.add_argument("--download", action="store_true", help="download the raw data from DfT instead of using data/raw")
    args = ap.parse_args()

    missing = [f for f in REQUIRED if not (ROOT / f).exists()]
    if missing:
        sys.exit(f"FAIL  missing files: {missing}")
    print(f"PASS  all {len(REQUIRED)} required files present")

    work = Path(tempfile.mkdtemp(prefix="ts_check_"))
    try:
        shutil.copytree(ROOT / "models", work / "models")
        out = json.loads(run([ROOT / "src" / "demo.py", "--base", work, "--json"]))
        assert out["predicted_class"] in ("Slight", "Serious", "Fatal") and not out["schema_problems"], out
        assert abs(sum(out["probabilities"].values()) - 1) < 1e-6
        print(f"PASS  demo runs (demo scenario -> {out['predicted_class']})")
        if args.quick:
            return

        if not args.download:
            shutil.copytree(ROOT / "data" / "raw", work / "data" / "raw")
        run([ROOT / "src" / "prepare_data.py", "--base", work])
        prepared = work / "data" / "prepared"
        assert pd.read_csv(ROOT / "data" / "prepared" / "split_assignments.csv").equals(
            pd.read_csv(prepared / "split_assignments.csv")), "split assignments differ"
        got = sha256(prepared / "collisions_2025_prepared.csv")
        assert got == PREPARED_SHA256 == sha256(ROOT / "data" / "prepared" / "collisions_2025_prepared.csv"), \
            f"prepared table hash {got} differs from data/prepared"
        print("PASS  prepare_data.py reproduces the modelling table (SHA-256) and the split row for row")

        run([ROOT / "src" / "train_evaluate.py", "--base", work, "--refit-selected", "--skip-importance"])
        a = pd.read_csv(ROOT / "tables" / "test_predictions.csv")
        b = pd.read_csv(work / "tables" / "test_predictions.csv")
        cols = ["p_Slight", "p_Serious", "p_Fatal"]
        assert (a["collision_index"] == b["collision_index"]).all() and (a["pred"] == b["pred"]).all()
        diff = float(np.abs(a[cols].values - b[cols].values).max())
        assert diff < 1e-9, diff
        print(f"PASS  train_evaluate.py reproduces all {len(a):,} test predictions (max difference {diff:.1e})")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print("ALL CHECKS PASSED")

if __name__ == "__main__":
    main()
