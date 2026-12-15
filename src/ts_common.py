import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, log_loss, precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42
CLASS_NAMES = ["Slight", "Serious", "Fatal"]
LABELS = [0, 1, 2]
CATEGORICAL = ["day_of_week", "first_road_class", "road_type", "junction_detail", "junction_control",
               "second_road_class", "pedestrian_crossing", "light_conditions", "weather_conditions",
               "road_surface_conditions", "carriageway_hazards", "urban_or_rural_area", "trunk_road_flag",
               "veh_pedal_cycle", "veh_motorcycle", "veh_car", "veh_light_goods", "veh_heavy_goods", "veh_bus", "veh_other"]
VEHICLE_GROUPS = {"veh_pedal_cycle": [1], "veh_motorcycle": [2, 3, 4, 5, 23, 97], "veh_car": [8, 9],
                  "veh_light_goods": [19], "veh_heavy_goods": [20, 21, 98], "veh_bus": [10, 11],
                  "veh_other": [16, 17, 18, 22, 33, 90, 99, -1]}
NUMERIC = ["speed_limit", "hour", "month"]
FEATURES = CATEGORICAL + NUMERIC

DEMO_SCENARIO = {
    "day_of_week": "7",
    "first_road_class": "3",
    "road_type": "6",
    "junction_detail": "0",
    "junction_control": "-1",
    "second_road_class": "0",
    "pedestrian_crossing": "0",
    "light_conditions": "6",
    "weather_conditions": "2",
    "road_surface_conditions": "2",
    "carriageway_hazards": "0",
    "urban_or_rural_area": "2",
    "trunk_road_flag": "2",
    "veh_pedal_cycle": "0",
    "veh_motorcycle": "0",
    "veh_car": "1",
    "veh_light_goods": "0",
    "veh_heavy_goods": "0",
    "veh_bus": "0",
    "veh_other": "0",
    "speed_limit": 60.0,
    "hour": 23,
    "month": 12.0,
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load_prepared(prep_dir):
    prep_dir = Path(prep_dir)
    feats = json.loads((prep_dir / "features.json").read_text())
    assert feats["categorical"] == CATEGORICAL and feats["numeric"] == NUMERIC, "feature lists differ"
    data = pd.read_csv(prep_dir / "collisions_2025_prepared.csv", dtype={c: str for c in CATEGORICAL})
    for c in NUMERIC:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    return data

# Pipelines
def categorical_block():
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)),
    ])

def periodic_block(period_start, period_end, n_knots):
    knots = np.linspace(period_start, period_end, n_knots).reshape(-1, 1)
    return Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("spline", SplineTransformer(knots=knots, degree=3, extrapolation="periodic"))])

def linear_preprocessor():
    return ColumnTransformer([
        ("cat", categorical_block(), CATEGORICAL),
        ("speed", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scale", StandardScaler())]), ["speed_limit"]),
        ("hour", periodic_block(0, 24, 7), ["hour"]),
        ("month", periodic_block(1, 13, 5), ["month"]),
    ])

def tree_preprocessor():
    return ColumnTransformer([
        ("cat", categorical_block(), CATEGORICAL),
        ("num", SimpleImputer(strategy="median"), NUMERIC),
    ])

def native_categorical_preprocessor():
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan, min_frequency=20), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])

def make_pipeline(family, params):
    if family == "Dummy":
        return Pipeline([("prep", tree_preprocessor()), ("model", DummyClassifier(strategy="most_frequent"))])
    if family == "LogisticRegression":
        clf = LogisticRegression(C=params["C"], class_weight=params["class_weight"], max_iter=2000, solver="lbfgs")
        return Pipeline([("prep", linear_preprocessor()), ("model", clf)])
    if family == "RandomForest":
        clf = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                     min_samples_leaf=params["min_samples_leaf"],
                                     class_weight=params["class_weight"], n_jobs=-1, random_state=SEED)
        return Pipeline([("prep", tree_preprocessor()), ("model", clf)])
    if family == "HistGradientBoosting":
        clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                             max_leaf_nodes=params["max_leaf_nodes"], l2_regularization=1.0,
                                             categorical_features=list(range(len(CATEGORICAL))),
                                             class_weight=params["class_weight"], early_stopping=False,
                                             random_state=SEED)
        return Pipeline([("prep", native_categorical_preprocessor()), ("model", clf)])
    if family == "XGBoost":
        clf = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=params["max_depth"],
                            min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                            objective="multi:softprob", tree_method="hist", n_jobs=-1, random_state=SEED)
        return Pipeline([("prep", tree_preprocessor()), ("model", clf)])
    raise ValueError(family)

def fit_pipeline(family, params, X, y):
    pipe = make_pipeline(family, params)
    if family == "XGBoost" and params["class_weight"] == "balanced":
        return pipe.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
    return pipe.fit(X, y)

GRID = {
    "Dummy": [{}],
    "LogisticRegression": [{"C": C, "class_weight": w} for C in (0.1, 1.0) for w in (None, "balanced")],
    "RandomForest": [{"min_samples_leaf": m, "class_weight": w}
                     for m in (1, 2, 5, 10) for w in (None, "balanced_subsample")],
    "HistGradientBoosting": [{"max_leaf_nodes": n, "class_weight": w}
                             for n in (15, 31, 63) for w in (None, "balanced")],
    "XGBoost": [{"max_depth": d, "class_weight": w} for d in (4, 6, 8, 10) for w in (None, "balanced")],
}
COMPLEXITY = ["Dummy", "LogisticRegression", "RandomForest", "HistGradientBoosting", "XGBoost"]
TIE_TOLERANCE = 0.005

# Decision rule
def macro_f1_fast(y, pred):
    n = len(LABELS)
    cm = np.bincount(n * y + pred, minlength=n * n).reshape(n, n)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.mean(np.divide(2 * np.diag(cm), denom, out=np.zeros(n), where=denom > 0)))

def tune_decision_weights(oof, y, folds):
    w_serious = np.round(np.arange(0.5, 3.0001, 0.05), 3)
    w_fatal = np.unique(np.round(np.r_[np.geomspace(0.2, 20, 61), 1.0], 3))
    rows = []
    for ws in w_serious:
        for wf in w_fatal:
            w = np.array([1.0, ws, wf])
            scores = [macro_f1_fast(y[va], (oof[va] * w).argmax(axis=1)) for _, va in folds]
            rows.append({"w_serious": ws, "w_fatal": wf,
                         "mean_macro_f1": np.mean(scores), "sd_macro_f1": np.std(scores, ddof=1)})
    search = pd.DataFrame(rows)
    best = search.loc[search["mean_macro_f1"].idxmax()]
    return [1.0, float(best["w_serious"]), float(best["w_fatal"])], search

def mean_fold_ap(oof, y, folds):
    return float(np.mean([np.mean([average_precision_score(y[va] == k, oof[va, k]) for k in LABELS])
                          for _, va in folds]))

def load_decision_weights(models_dir):
    path = Path(models_dir) / "decision_rule.json"
    return json.loads(path.read_text())["weights"] if path.exists() else [1.0, 1.0, 1.0]

# Prediction
def aligned_proba(model, X):
    raw = model.predict_proba(X)
    out = np.zeros((len(X), len(LABELS)))
    for j, cls in enumerate(model.classes_):
        out[:, LABELS.index(int(cls))] = raw[:, j]
    return out

def decide(proba, weights):
    return np.array(LABELS)[(proba * np.asarray(weights)).argmax(axis=1)]

def make_input_row(values):
    missing = [f for f in FEATURES if f not in values]
    if missing:
        raise KeyError(f"missing inputs: {missing}")
    row = {}
    for c in CATEGORICAL:
        v = values[c]
        if not isinstance(v, str) or not v.lstrip("-").isdigit():
            raise TypeError(f"{c} must be a DfT code string such as '6', got {v!r}")
        row[c] = v
    for c in NUMERIC:
        row[c] = np.nan if values[c] is None else float(values[c])
    return pd.DataFrame([row], columns=FEATURES)

def check_against_schema(values, schema):
    problems = []
    for c in CATEGORICAL:
        if values[c] not in schema["categorical"][c]["codes_seen_in_development"]:
            problems.append(f"{c}={values[c]!r} was never seen in development data")
    for c in NUMERIC:
        v, lim = values[c], schema["numeric"][c]
        if v is not None and not (lim["min"] <= float(v) <= lim["max"]):
            problems.append(f"{c}={v} is outside the training range [{lim['min']}, {lim['max']}]")
    return problems

def predict_scenario(model, values, weights=(1.0, 1.0, 1.0)):
    p = aligned_proba(model, make_input_row(values))
    return CLASS_NAMES[int(decide(p, weights)[0])], dict(zip(CLASS_NAMES, p[0].tolist()))

# Evaluation
def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (centre - half, centre + half)

def evaluate(model, name, frame, weights=(1.0, 1.0, 1.0), prior=None):
    X, y = frame[FEATURES], frame["target"].to_numpy()
    proba = aligned_proba(model, X)
    pred = decide(proba, weights)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    present = [k for k in LABELS if s[k] > 0]
    per_class = pd.DataFrame({"test_set": name, "class": CLASS_NAMES, "support": s,
                              "prevalence": s / len(y), "precision": p, "recall": r, "f1": f})
    per_class["ovr_average_precision"] = [average_precision_score(y == k, proba[:, k]) if s[k] > 0 else np.nan
                                          for k in LABELS]
    per_class["ap_no_skill_baseline"] = per_class["prevalence"]
    onehot = np.eye(len(LABELS))[y]
    prior = np.full(len(LABELS), 1 / len(LABELS)) if prior is None else np.asarray(prior)
    lo, hi = wilson_ci(int(((y == 2) & (pred == 2)).sum()), int(s[2]))
    overall = {"test_set": name, "n": len(y),
               "macro_f1": f1_score(y, pred, labels=present, average="macro", zero_division=0),
               "macro_avg_precision_ovr": float(np.nanmean(per_class["ovr_average_precision"])),
               "balanced_accuracy": balanced_accuracy_score(y, pred), "accuracy": accuracy_score(y, pred),
               "fatal_recall": r[2], "fatal_recall_95ci": f"[{lo:.3f}, {hi:.3f}]",
               "brier_multiclass": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
               "brier_prior_baseline": float(np.mean(np.sum((prior - onehot) ** 2, axis=1))),
               "log_loss": float(log_loss(y, proba, labels=LABELS)),
               "log_loss_prior_baseline": float(log_loss(y, np.tile(prior, (len(y), 1)), labels=LABELS))}
    cm = confusion_matrix(y, pred, labels=LABELS)
    preds = pd.DataFrame({"collision_index": frame["collision_index"].values, "test_set": name,
                          "true": y, "pred": pred, "pred_argmax": proba.argmax(axis=1),
                          **{f"p_{CLASS_NAMES[k]}": proba[:, k] for k in LABELS}})
    return overall, per_class, cm, preds
