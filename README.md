# Traffic Accident Severity Prediction (MLST 2026/2027, project 09)

Predicts the recorded severity (Slight / Serious / Fatal) of a police-reported injury collision in Great Britain
from conditions known immediately before impact (road, junction, light, weather, speed limit, time, vehicle types),
and tests transfer to an area excluded from training (Scotland) and to the previous year (2024).
Retrospective study of DfT STATS19 data.

**Documentation:** [project report (PDF)](docs/MLST_Report.pdf) · [Word version](docs/MLST_Report.docx) ·
[presentation](docs/MLST_Presentation.pptx) · [estimator demo video](docs/MLST_Estimator_Demo.mp4) · [`REPORT.md`](REPORT.md), a short summary generated from the result tables.

**Team:** Faris Maglajlija · Omar Junuzovic · Harun Avdic · Tarik Skaljic

## Results (frozen model, tuned decision rule)
| Test set | Macro-F1 [95% CI] | Balanced accuracy | Fatal recall |
|---|---|---|---|
| Familiar area (England & Wales, held-out 20% of collisions from the training areas) | 0.410 [0.399, 0.421] | 0.410 | 0.079 |
| Unseen area (Scotland) | 0.415 [0.395, 0.437] | 0.428 | 0.190 |

Selected model: Logistic Regression (C = 0.1) after a grouped-CV comparison with Random Forest,
HistGradientBoosting and XGBoost; class decision weights tuned on out-of-fold predictions. Details in `REPORT.md`.

## Who did what
Each member owns one stage of the project: its notebook, its code, its outputs and its report sections.

| Member | Stage | Notebook | Code | Outputs | `REPORT.md` |
|---|---|---|---|---|---|
| Omar Junuzovic | Data preparation | `notebooks/01_data_preparation.ipynb` | `src/prepare_data.py` | `data/`, class-imbalance figure | 1–6 |
| Tarik Skaljic | Model training | `notebooks/02_model_training.ipynb` | `src/ts_common.py` | `models/`, cross-validation tables and figures | 7–10, 18 |
| Harun Avdic | Evaluation | `notebooks/03_evaluation.ipynb` | `src/train_evaluate.py`, `scripts/check_repo.py` | test tables and figures, `reference/` | 11–17 |
| Faris Maglajlija | Demo and report | `notebooks/04_demo_and_report.ipynb` | `src/demo.py` | `REPORT.md`, observed-severity map | 19–20 |

`reference/` holds the version 1 test predictions, used only for the paired comparison in notebook 03.

## Data
`data/raw/` holds the DfT STATS19 files used (collision + vehicle tables for 2025 and 2024, and the DfT data guide);
`data/prepared/collisions_2025_prepared.csv` is the modelling table built from them. Official source (the notebook and
`src/prepare_data.py` can also download the files themselves):
<https://www.gov.uk/government/statistical-data-sets/road-safety-open-data>

| File | SHA-256 |
|---|---|
| `dft-road-casualty-statistics-collision-2025.csv` | `e699c19bdb82e47e449b6f3381ac87631865f6a31cef118c9955ba80ca870e2b` |
| `dft-road-casualty-statistics-vehicle-2025.csv` | `f1c14a413db6e6aee839d98b5d910535a0654119cdc9f9bbccfc6e408542e498` |
| `dft-road-casualty-statistics-collision-2024.csv` | `32a78f4662e309160f37b1ea2b82017e85e07b62a022d680da7140e88706a17c` |
| `dft-road-casualty-statistics-vehicle-2024.csv` | `1a60f65f07a44454bc03c63b35d6741f41c9dfbb05a26753406aef8bff4ae6cd` |
| `collisions_2025_prepared.csv` | `50b43f1dcc3cb0662de0ce78ab2ff0a1ea2bb8b1d28aacae39d85f047fd6a1a8` |

DfT may revise published files; the copies in `data/raw/` are the exact versions used.

## Reproduce
Python 3.13, CPU only.

    pip install -r requirements.txt
    python scripts/check_repo.py --quick                  # files + demo (~10 s)
    python scripts/check_repo.py                          # full check with data/raw (~1 min)
    python scripts/check_repo.py --download               # full check, downloads from DfT instead

Notebooks: run them in order, 01 → 04, from the `notebooks/` folder. Each one reads the saved outputs of the previous
ones, so any of them can also be run alone after cloning. 01, 03 and 04 take a few minutes; 02 takes about 35 minutes.
In Google Colab the first cell clones this repository.

The same pipeline as scripts:

    python src/prepare_data.py   --base ./traffic_severity    # downloads 2025 data from DfT, builds table and split
    python src/train_evaluate.py --base ./traffic_severity    # model search, selection, refit, test evaluation
    python src/demo.py           --base ./traffic_severity    # demo scenario

Interactive severity estimator in the browser (uses the frozen model in `models/`; opens http://127.0.0.1:8765):

    python src/app.py

Seed 42; exact versions in `requirements.txt` / `environment.json`.

## Data licence
Contains public sector information licensed under the Open Government Licence v3.0. See `DATA_LICENCE.md`.

## Responsible use
Teaching prototype; not field-validated; does not predict whether a collision will happen; probabilities are
only roughly calibrated, and less so in Scotland (see `figures/calibration.png`). Not for emergency-response,
enforcement or insurance decisions.
