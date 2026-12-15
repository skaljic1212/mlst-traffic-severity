import argparse, json, os, platform, sys, time, warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_common as tc

def grouped_folds(X, y, groups, min_fatal=30):
    for n_splits in (5, 4, 3):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=tc.SEED)
        folds = list(cv.split(X, y, groups=groups))
        if min((y[va] == 2).sum() for _, va in folds) >= min_fatal:
            break
    for tr, va in folds:
        assert set(groups[tr]).isdisjoint(groups[va])
    return folds

def macro_ovr_ap(estimator, X, y):
    proba = estimator.predict_proba(X)
    classes = [int(c) for c in estimator.classes_]
    return float(np.mean([average_precision_score(y == c, proba[:, j])
                          for j, c in enumerate(classes) if (y == c).any()]))

def main():
    ap = argparse.ArgumentParser(description="Grouped CV, model selection, decision rule, refit and test evaluation.")
    ap.add_argument("--base", default=os.environ.get("TS_BASE", "/content/traffic_severity"))
    ap.add_argument("--out", default=None, help="output folder (default: --base)")
    ap.add_argument("--refit-selected", action="store_true",
                    help="skip CV; refit the configuration and decision rule recorded in <base>/models")
    ap.add_argument("--skip-importance", action="store_true")
    args = ap.parse_args()
    base = Path(args.base)
    out = Path(args.out) if args.out else base
    models_dir, tables_dir = out / "models", out / "tables"
    models_dir.mkdir(parents=True, exist_ok=True); tables_dir.mkdir(parents=True, exist_ok=True)

    data = tc.load_prepared(base / "data" / "prepared")
    dev = data[data["split"] == "development"].reset_index(drop=True)
    X_dev, y_dev, g_dev = dev[tc.FEATURES], dev["target"].to_numpy(), dev["police_force"].to_numpy()
    folds = grouped_folds(X_dev, y_dev, g_dev)
    print(f"{len(folds)} grouped folds (groups = police_force)")

    if args.refit_selected:
        rm = json.loads((base / "models" / "results_manifest.json").read_text())
        family, params = rm["selected_family"], rm["selected_params"]
        weights = tc.load_decision_weights(base / "models")
        decision = json.loads((base / "models" / "decision_rule.json").read_text())
        candidates = {family: params}
        print("Refitting the recorded selection:", family, params, "| decision weights", weights)
    else:
        rows, oof = [], {}
        for family in tc.COMPLEXITY:
            for params in tc.GRID[family]:
                key = (family, json.dumps(params))
                oof[key] = np.zeros((len(y_dev), len(tc.LABELS)))
                for fold, (tr, va) in enumerate(folds):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        t0 = time.time()
                        pipe = tc.fit_pipeline(family, params, X_dev.iloc[tr], y_dev[tr])
                        fit_s = time.time() - t0
                    proba = pipe.predict_proba(X_dev.iloc[va])
                    oof[key][va] = proba
                    pred = proba.argmax(axis=1)
                    rec = recall_score(y_dev[va], pred, labels=tc.LABELS, average=None, zero_division=0)
                    rows.append({"family": family, "params": json.dumps(params), "fold": fold,
                                 "macro_f1": f1_score(y_dev[va], pred, labels=tc.LABELS, average="macro", zero_division=0),
                                 **{f"recall_{tc.CLASS_NAMES[k]}": rec[k] for k in tc.LABELS}, "fit_seconds": fit_s})
                print(family, params, "done")
        cv = pd.DataFrame(rows)
        cv.to_csv(tables_dir / "cv_fold_results_all_configs.csv", index=False)
        searches, tuned = {}, []
        for key, o in oof.items():
            w, searches[key] = tc.tune_decision_weights(o, y_dev, folds)
            tuned.append({"family": key[0], "params": key[1],
                          "mean_macro_f1_tuned": float(searches[key]["mean_macro_f1"].max()),
                          "w_serious": w[1], "w_fatal": w[2], "mean_macro_avg_precision": tc.mean_fold_ap(o, y_dev, folds)})
        summary = (cv.groupby(["family", "params"])
                   .agg(mean_macro_f1=("macro_f1", "mean"), sd_macro_f1=("macro_f1", "std"),
                        mean_recall_Fatal=("recall_Fatal", "mean"), mean_recall_Serious=("recall_Serious", "mean"),
                        mean_fit_seconds=("fit_seconds", "mean")).reset_index()
                   .merge(pd.DataFrame(tuned), on=["family", "params"]))
        summary.to_csv(tables_dir / "cv_summary_all_configs.csv", index=False)
        comparison = (summary.sort_values("mean_macro_f1_tuned", ascending=False).groupby("family", sort=False)
                      .head(1).set_index("family").loc[tc.COMPLEXITY].reset_index())
        comparison.to_csv(tables_dir / "model_comparison.csv", index=False)
        best = comparison["mean_macro_f1_tuned"].max()
        family = next(f for f in tc.COMPLEXITY
                      if comparison.set_index("family").loc[f, "mean_macro_f1_tuned"] >= best - tc.TIE_TOLERANCE)
        params = json.loads(comparison.set_index("family").loc[family, "params"])
        candidates = {r["family"]: json.loads(r["params"]) for _, r in comparison.iterrows()}
        print(comparison.round(4).to_string(index=False))
        print("Selected by the predeclared rule:", family, params)

        search = searches[(family, json.dumps(params))]
        best_row = search.loc[search["mean_macro_f1"].idxmax()]
        weights = [1.0, float(best_row["w_serious"]), float(best_row["w_fatal"])]
        search.to_csv(tables_dir / "decision_rule_search.csv", index=False)
        decision = {"rule": "predicted class = argmax(probability * weight)", "class_order": tc.CLASS_NAMES,
                    "weights": weights,
                    "tuned_on": "out-of-fold grouped-CV probabilities of the selected configuration (development data only)",
                    "cv_macro_f1_argmax": float(search.query("w_serious == 1.0 and w_fatal == 1.0")["mean_macro_f1"].iloc[0]),
                    "cv_macro_f1_tuned": float(best_row["mean_macro_f1"])}
        print("Decision weights (Slight, Serious, Fatal):", weights)

        if not args.skip_importance:
            imp = []
            scorers = {"macro_f1": "f1_macro", "macro_avg_prec": macro_ovr_ap}
            for fold, (tr, va) in enumerate(folds):
                pipe = tc.fit_pipeline(family, params, X_dev.iloc[tr], y_dev[tr])
                r = permutation_importance(pipe, X_dev.iloc[va], y_dev[va], scoring=scorers,
                                           n_repeats=3, random_state=tc.SEED, n_jobs=1)
                for metric in scorers:
                    for j, feat in enumerate(tc.FEATURES):
                        for rep in range(3):
                            imp.append({"metric": metric, "fold": fold, "repeat": rep, "feature": feat,
                                        "importance": r[metric].importances[j, rep]})
            imp = pd.DataFrame(imp)
            imp.to_csv(tables_dir / "permutation_importance_raw.csv", index=False)
            for metric in scorers:
                (imp[imp["metric"] == metric].groupby("feature")["importance"]
                 .agg(mean="mean", sd="std").sort_values("mean", ascending=False)
                 .to_csv(tables_dir / f"permutation_importance_{metric}.csv"))

    for fam, prm in candidates.items():
        joblib.dump(tc.fit_pipeline(fam, prm, X_dev, y_dev), models_dir / f"{fam}_pipeline.joblib", compress=3)
    selected_file = models_dir / "selected_pipeline.joblib"
    selected_file.write_bytes((models_dir / f"{family}_pipeline.joblib").read_bytes())
    (models_dir / "decision_rule.json").write_text(json.dumps(decision, indent=2))
    selected = joblib.load(selected_file)
    prior = np.bincount(y_dev, minlength=len(tc.LABELS)) / len(y_dev)

    overall, per_class, preds = [], [], []
    for name, split in (("familiar_area", "test_familiar_area"), ("unseen_area", "test_unseen_area")):
        o, pc, cm, pr = tc.evaluate(selected, name, data[data["split"] == split], weights, prior)
        overall.append(o); per_class.append(pc); preds.append(pr)
        pd.DataFrame(cm, index=[f"true_{c}" for c in tc.CLASS_NAMES],
                     columns=[f"pred_{c}" for c in tc.CLASS_NAMES]).to_csv(tables_dir / f"confusion_{name}.csv")
    overall = pd.DataFrame(overall).set_index("test_set")
    overall.to_csv(tables_dir / "test_overall_metrics.csv")
    pd.concat(per_class, ignore_index=True).to_csv(tables_dir / "test_per_class_metrics.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(tables_dir / "test_predictions.csv", index=False)
    (models_dir / "results_manifest.json").write_text(json.dumps({
        "selected_family": family, "selected_params": params, "decision_rule": decision,
        "selected_sha256": tc.sha256(selected_file),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}}, indent=2))
    print(overall.round(4).to_string())
    print("Saved models to", models_dir, "and tables to", tables_dir)

if __name__ == "__main__":
    main()
