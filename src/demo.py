import argparse, json, os, sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_common as tc

DISCLAIMER = ("Model-estimated probabilities from a retrospective study of police-recorded 2025 collisions. "
              "They assume an injury collision has ALREADY happened; they do not predict whether one will. "
              "The predicted class multiplies the probabilities by the tuned decision weights, so 'Fatal' can be "
              "chosen even when P(Fatal) is small: it flags a higher-risk profile, not a likely death. "
              "Not field-validated; not for operational use.")

def main():
    ap = argparse.ArgumentParser(description="Severity estimate for one hypothetical scenario.")
    ap.add_argument("--base", default=os.environ.get("TS_BASE", "/content/traffic_severity"))
    ap.add_argument("--scenario", default=None, help="JSON file with all 23 inputs (see models/input_schema.json)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    models = Path(args.base) / "models"
    model = joblib.load(models / "selected_pipeline.joblib")
    schema = json.loads((models / "input_schema.json").read_text())
    weights = tc.load_decision_weights(models)
    values = json.loads(Path(args.scenario).read_text()) if args.scenario else tc.DEMO_SCENARIO
    problems = tc.check_against_schema(values, schema)
    label, probs = tc.predict_scenario(model, values, weights)
    if args.json:
        print(json.dumps({"predicted_class": label, "probabilities": probs, "decision_weights": weights,
                          "schema_problems": problems}))
        return
    for c in tc.CATEGORICAL:
        print(f"{c:25s} {values[c]:>4s}  {schema['categorical'][c]['labels'].get(values[c], '?')}")
    for c in tc.NUMERIC:
        print(f"{c:25s} {values[c]}")
    if problems:
        print("WARNING:", problems)
    print("\nPredicted class (decision rule, weights", weights, "):", label)
    for k, v in probs.items():
        print(f"  P({k:7s}) = {v:.3f}")
    print("\n" + DISCLAIMER)

if __name__ == "__main__":
    main()
