import argparse, json, os, platform, re, shutil, sys, urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_common import CATEGORICAL, CLASS_NAMES, FEATURES, NUMERIC, SEED, VEHICLE_GROUPS, sha256

COLLISION_URL = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2025.csv"
GUIDE_URL = ("https://assets.publishing.service.gov.uk/media/6ab2a71d997a4b2950cced58/"
             "dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx")
DATASET_PAGE = "https://www.gov.uk/government/statistical-data-sets/road-safety-open-data"
VEHICLE_URL = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-vehicle-2025.csv"
EXPECTED_SHA256 = "e699c19bdb82e47e449b6f3381ac87631865f6a31cef118c9955ba80ca870e2b"
MIN_FATAL_FOR_HOLDOUT = 100
FAMILIAR_TEST_SIZE = 0.20
UNKNOWN_PATTERN = re.compile(r"missing|out of range|unknown|unallocated", re.IGNORECASE)

def download(url, dest, min_bytes):
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print("Using existing", dest.name)
        return
    print("Downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (student project)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    if dest.stat().st_size < min_bytes or dest.read_bytes()[:1] == b"<":
        raise RuntimeError(f"{dest.name} is not a valid download. Get it manually from {DATASET_PAGE}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("TS_BASE", "/content/traffic_severity"))
    base = Path(ap.parse_args().base)
    raw_dir, out = base / "data" / "raw", base / "data" / "prepared"
    raw_dir.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)

    collision_file = raw_dir / "dft-road-casualty-statistics-collision-2025.csv"
    guide_file = raw_dir / "dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx"
    download(COLLISION_URL, collision_file, 5_000_000)
    download(GUIDE_URL, guide_file, 10_000)
    vehicle_file = raw_dir / "dft-road-casualty-statistics-vehicle-2025.csv"
    download(VEHICLE_URL, vehicle_file, 5_000_000)
    collision_sha = sha256(collision_file)
    if collision_sha != EXPECTED_SHA256:
        print("WARNING: collision file differs from the 7 Dec 2026 copy; results may differ.")

    guide = pd.read_excel(guide_file, sheet_name="2024_code_list")
    guide.columns = ["table", "field", "code", "label", "note"]
    guide = guide[guide["table"] == "collision"].copy()
    guide["code_num"] = pd.to_numeric(guide["code"], errors="coerce")

    def code_labels(column):
        g = guide[guide["field"] == column].dropna(subset=["code_num"])
        return dict(zip(g["code_num"].astype(int), g["label"].fillna("(no label in guide)").astype(str).str.strip()))

    def unknown_codes(column):
        return sorted(c for c, lab in code_labels(column).items() if UNKNOWN_PATTERN.search(lab))

    raw = pd.read_csv(collision_file, low_memory=False)
    assert set(raw["collision_year"].unique()) == {2025} and raw["collision_index"].is_unique

    severity_labels = code_labels("collision_severity")
    assert severity_labels == {1: "Fatal", 2: "Serious", 3: "Slight"}
    target_mapping = {"Slight": 0, "Serious": 1, "Fatal": 2}
    dft_to_class = {code: target_mapping[label] for code, label in severity_labels.items()}

    m = raw[["collision_index", "police_force", "latitude", "longitude", "collision_injury_based"]].copy()
    m["severity_label"] = raw["collision_severity"].map(severity_labels)
    m["target"] = raw["collision_severity"].map(dft_to_class).astype(int)
    m["hour"] = pd.to_datetime(raw["time"], format="%H:%M", errors="coerce").dt.hour
    m["month"] = pd.to_datetime(raw["date"], format="%d/%m/%Y", errors="coerce").dt.month
    m["speed_limit"] = raw["speed_limit"].where(~raw["speed_limit"].isin(unknown_codes("speed_limit")))
    for col in CATEGORICAL:
        if col not in VEHICLE_GROUPS:
            m[col] = raw[col].astype(int).astype(str)
    vehicles = pd.read_csv(vehicle_file, usecols=["collision_index", "vehicle_type"], low_memory=False)
    flags = pd.DataFrame({n: vehicles["vehicle_type"].isin(c) for n, c in VEHICLE_GROUPS.items()})
    flags = flags.groupby(vehicles["collision_index"]).any().astype(int).astype(str)
    m = m.join(flags, on="collision_index")
    assert m[list(VEHICLE_GROUPS)].notna().all().all()
    m["country"] = pd.cut(m["police_force"], bins=[0, 59, 90, 100],
                          labels=["England", "Wales", "Scotland"]).astype(str)
    m["force_name"] = m["police_force"].map(code_labels("police_force"))

    by_country = pd.crosstab(m["country"], m["severity_label"])
    by_country["total"] = by_country.sum(axis=1)
    unseen_country = by_country[by_country["Fatal"] >= MIN_FATAL_FOR_HOLDOUT]["total"].idxmin()
    unseen_forces = sorted(m.loc[m["country"] == unseen_country, "police_force"].unique().tolist())
    m["split"] = "unassigned"
    is_unseen = m["police_force"].isin(unseen_forces)
    m.loc[is_unseen, "split"] = "test_unseen_area"
    seen_idx = m.index[~is_unseen]
    dev_idx, fam_idx = train_test_split(seen_idx, test_size=FAMILIAR_TEST_SIZE,
                                        stratify=m.loc[seen_idx, "target"], random_state=SEED)
    m.loc[dev_idx, "split"] = "development"
    m.loc[fam_idx, "split"] = "test_familiar_area"
    assert (m["split"] != "unassigned").all()
    assert set(m.loc[m["split"] == "development", "police_force"]).isdisjoint(unseen_forces)

    keep = (["collision_index", "police_force", "force_name", "country", "latitude", "longitude",
             "collision_injury_based", "severity_label", "target", "split"] + FEATURES)
    m[keep].to_csv(out / "collisions_2025_prepared.csv", index=False)
    m[["collision_index", "police_force", "split"]].to_csv(out / "split_assignments.csv", index=False)
    (out / "features.json").write_text(json.dumps({
        "categorical": CATEGORICAL, "numeric": NUMERIC, "all": FEATURES,
        "unknown_codes_per_categorical": {c: [str(x) for x in unknown_codes(c)] if c not in VEHICLE_GROUPS else []
                                          for c in CATEGORICAL},
        "note": "Categorical values are nominal DfT code strings (each code its own category). "
                "hour and month are cyclic; speed_limit NaN = unknown (-1/99 in the guide). "
                "veh_* = '1' if any vehicle of that type was involved (vehicle table).",
        "vehicle_groups": VEHICLE_GROUPS,
    }, indent=2))
    (out / "target_mapping.json").write_text(json.dumps({
        "class_to_index": target_mapping, "class_names_by_index": CLASS_NAMES,
        "dft_code_to_label": {str(k): v for k, v in severity_labels.items()},
        "dft_code_to_index": {str(k): v for k, v in dft_to_class.items()},
    }, indent=2))
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"publisher": "Department for Transport (STATS19 road safety open data)",
                   "dataset_page": DATASET_PAGE, "collision_url": COLLISION_URL, "guide_url": GUIDE_URL,
                   "release": "final 2025", "licence": "Open Government Licence v3.0",
                   "collision_sha256": collision_sha, "guide_sha256": sha256(guide_file),
                   "vehicle_url": VEHICLE_URL, "vehicle_sha256": sha256(vehicle_file)},
        "rows_raw": int(len(raw)), "rows_prepared": int(len(m)),
        "split_rule": f"hold out whole nation with fewest collisions and >= {MIN_FATAL_FOR_HOLDOUT} Fatal; "
                      f"remaining areas stratified 80/20 development/familiar test, seed {SEED}",
        "unseen_area": {"country": unseen_country, "police_force_codes": [int(x) for x in unseen_forces]},
        "split_sizes": {k: int(v) for k, v in m["split"].value_counts().items()},
        "seed": SEED,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Unseen area:", unseen_country, unseen_forces, "| split sizes:", manifest["split_sizes"])
    print("Saved prepared data to", out)

if __name__ == "__main__":
    main()
