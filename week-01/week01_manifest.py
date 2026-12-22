"""
Week 01 - Industrial sensor data collection, manifests, observation windows
and independent (held-out) equipment units.

Dataset: Microsoft Azure Predictive Maintenance (Kaggle: arnabbiswas1/microsoft-azure-predictive-maintenance)
Put these files in ./data :
  PdM_telemetry.csv  PdM_errors.csv  PdM_maint.csv  PdM_failures.csv  PdM_machines.csv

Run:  python week01_manifest.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data"); OUT = Path("outputs_week01"); OUT.mkdir(exist_ok=True)
SEED = 42
OBS_WINDOW_H = 24          # sensor history the model may look at
HORIZON_H = 24             # predict failure within next 24 h
LONG_HORIZON_H = 168       # and within next 7 days
SENSORS = ["volt", "rotate", "pressure", "vibration"]

def load():
    rd = lambda f, **k: pd.read_csv(DATA / f, **k)
    tel = rd("PdM_telemetry.csv", parse_dates=["datetime"])
    err = rd("PdM_errors.csv", parse_dates=["datetime"])
    mnt = rd("PdM_maint.csv", parse_dates=["datetime"])
    fail = rd("PdM_failures.csv", parse_dates=["datetime"])
    mach = rd("PdM_machines.csv")
    return tel, err, mnt, fail, mach

def build_manifest(tel, err, mnt, fail, mach):
    g = tel.groupby("machineID")["datetime"].agg(start="min", end="max", n_readings="count")
    m = mach.set_index("machineID").join(g)
    m["n_failures"] = fail.groupby("machineID").size().reindex(m.index, fill_value=0)
    m["n_maintenance"] = mnt.groupby("machineID").size().reindex(m.index, fill_value=0)
    m["n_errors"] = err.groupby("machineID").size().reindex(m.index, fill_value=0)
    m["failure_times"] = fail.groupby("machineID")["datetime"].apply(
        lambda s: ";".join(s.dt.strftime("%Y-%m-%d %H:%M"))).reindex(m.index, fill_value="")
    m["failed_components"] = fail.groupby("machineID")["failure"].apply(
        lambda s: ";".join(sorted(set(s)))).reindex(m.index, fill_value="")
    m["sensors"] = ",".join(SENSORS)
    m["sensor_file"] = "PdM_telemetry.csv"
    m["has_failure"] = (m["n_failures"] > 0).astype(int)
    return m.reset_index()

def make_labels(tel, fail):
    """Hourly rows with 'hours to next failure' and binary labels."""
    tel = tel.sort_values(["machineID", "datetime"]).copy()
    f = fail.groupby("machineID")["datetime"].apply(lambda s: np.sort(s.values))
    out = []
    for mid, df in tel.groupby("machineID"):
        t = df["datetime"].values
        ft = f.get(mid, np.array([], dtype="datetime64[ns]"))
        idx = np.searchsorted(ft, t)                      # next failure >= t
        nxt = np.where(idx < len(ft), ft[np.minimum(idx, max(len(ft) - 1, 0))] if len(ft) else t, t)
        h = np.where(idx < len(ft), (nxt - t) / np.timedelta64(1, "h"), np.inf) if len(ft) else np.full(len(t), np.inf)
        df = df.assign(hours_to_failure=h,
                       fail_24h=(h <= HORIZON_H).astype(int),
                       fail_7d=(h <= LONG_HORIZON_H).astype(int))
        out.append(df)
    return pd.concat(out, ignore_index=True)

def split_units(manifest):
    """Reserve whole machines (not rows) -> no leakage. Stratified by has_failure."""
    rng = np.random.default_rng(SEED)
    split = {"train": [], "val": [], "test_reserved": []}
    for _, grp in manifest.groupby("has_failure"):
        ids = rng.permutation(grp["machineID"].values)
        n = len(ids); n_te = max(1, round(.2 * n)); n_va = max(1, round(.1 * n))
        split["test_reserved"] += ids[:n_te].tolist()
        split["val"] += ids[n_te:n_te + n_va].tolist()
        split["train"] += ids[n_te + n_va:].tolist()
    return {k: sorted(map(int, v)) for k, v in split.items()}

def main():
    tel, err, mnt, fail, mach = load()
    man = build_manifest(tel, err, mnt, fail, mach)
    split = split_units(man)
    man["split"] = man["machineID"].map({i: s for s, ids in split.items() for i in ids})
    man.to_csv(OUT / "equipment_manifest.csv", index=False)

    labels = make_labels(tel, fail)
    labels["split"] = labels["machineID"].map(dict(zip(man.machineID, man.split)))
    labels.replace(np.inf, np.nan).to_csv(OUT / "sensor_labels.csv", index=False)
    err.to_csv(OUT / "events_errors.csv", index=False)
    mnt.to_csv(OUT / "events_maintenance.csv", index=False)
    fail.to_csv(OUT / "events_failures.csv", index=False)

    cfg = {"seed": SEED, "observation_window_hours": OBS_WINDOW_H,
           "prediction_horizons_hours": [HORIZON_H, LONG_HORIZON_H],
           "data_period": [str(tel.datetime.min()), str(tel.datetime.max())],
           "sensors": SENSORS, "splits": split,
           "rule": "Held-out machines are never used for fitting, scaling, tuning or feature selection."}
    json.dump(cfg, open(OUT / "observation_config.json", "w"), indent=2)

    print(man.groupby("split")[["has_failure", "n_failures", "n_maintenance"]].agg(["count", "sum"]).iloc[:, [0, 1, 3, 5]])
    print("Reserved test units:", split["test_reserved"])

if __name__ == "__main__":
    main()
