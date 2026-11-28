"""TerraPulse - Early Landslide Warning System: model training.

Run:  python train_model.py

Units: moisture_pct (%), tilt_deg (deg), tilt_rate (deg/min), vibration_g (g)
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
SYNTH_PATH = DATA_DIR / "baseline_synthetic.csv"

FEATURES = ["moisture_pct", "tilt_deg", "tilt_rate", "vibration_g"]
TARGET = "alert_level"
CLASSES = ["Normal", "Watch", "Warning", "Alert"]
SEED = 42
MIN_ROWS = 100  # uploaded CSVs smaller than this are merged with the synthetic baseline
BLOCK = 50      # rows per block for the train/test split (a rain episode is 50 rows)

# Gaussian sensor noise (std dev) added to the synthetic measurements
NOISE = {"moisture": 1.5, "tilt": 0.3, "rate": 0.15, "vib": 0.025}

# Accepted column-name variants (after lowercasing / underscore-normalizing)
ALIASES = {
    "timestamp": ["timestamp", "time", "datetime", "date"],
    "moisture_pct": ["moisture_pct", "moisture", "soil_moisture", "soil_moisture_pct",
                     "soilmoisture", "moisture_content", "water_content", "vwc"],
    "tilt_deg": ["tilt_deg", "tilt", "slope", "slope_angle", "tilt_angle",
                 "inclination", "angle"],
    "tilt_rate": ["tilt_rate", "tilt_velocity", "displacement_rate",
                  "deformation_rate", "creep_rate"],
    "vibration_g": ["vibration_g", "vibration", "vib", "acceleration", "accel",
                    "seismic", "pga"],
    TARGET: ["alert_level", "label", "landslide", "target", "class",
             "risk_level", "risk", "alert", "status"],
}
# Text labels found in public datasets -> alert level
LABEL_TEXT = {
    "normal": 0, "safe": 0, "stable": 0, "low": 0, "none": 0, "no": 0, "false": 0,
    "no landslide": 0, "watch": 1, "medium": 1, "moderate": 1,
    "warning": 2, "high": 2, "alert": 3, "critical": 3, "severe": 3,
    "very high": 3, "yes": 3, "true": 3, "landslide": 3,
}


# ----------------------------------------------------------------------------
# 1. Physics-based synthetic baseline (SYNTHETIC - not field data)
# ----------------------------------------------------------------------------
def _label(m, rate, vib, tilt):
    """Alert rules applied to the noise-free physical state."""
    if m >= 65 and (rate >= 4.0 or vib >= 0.5):
        return 3  # sharp tilt rate / vibration burst on saturated soil
    if (m >= 60 and rate >= 1.5) or tilt >= 15:
        return 2  # sustained saturation + accelerating tilt, or a large absolute tilt
    if m >= 45 or rate >= 0.8 or tilt >= 6 or vib >= 0.15:
        return 1  # saturating soil / mild creep
    return 0      # m < 45, tilt < 6, rate < 0.8, vib < 0.15


def _row(rng, m, tilt, rate, vib):
    """Label from the clean state, then add Gaussian sensor noise to the readings."""
    return [
        float(np.clip(m + rng.normal(0, NOISE["moisture"]), 0, 100)),
        max(0.0, tilt + rng.normal(0, NOISE["tilt"])),
        max(0.0, rate + rng.normal(0, NOISE["rate"])),
        max(0.0, vib + rng.normal(0, NOISE["vib"])),
        _label(m, rate, vib, tilt),
    ]


def _episode(rng, n, kind):
    """One rainfall event: rain -> saturation -> creep -> (possible) slope failure."""
    peak = {"stable": rng.uniform(0.10, 0.20),
            "watch": rng.uniform(0.25, 0.40),
            "failure": rng.uniform(0.75, 0.95)}[kind]
    m, tilt, damage = rng.uniform(25, 40), rng.uniform(0, 2), 0.0
    rows = []
    for t in range(n):
        if kind == "failure":                        # sustained heavy storm
            rain = peak * min(1.0, t / (0.15 * n))
        else:                                        # short rain pulse
            rain = peak * np.sin(np.pi * t / n) ** 2
        # moisture: infiltration (slows near saturation) minus drainage
        m += 7 * rain * (1 - m / 100) - 0.6 * (m / 100) * (1 - rain)
        m = float(np.clip(m, 5, 100))
        sat = float(np.clip((m - 50) / 50, 0, 1))    # 0 at 50%, 1 at 100%
        damage += 0.5 * max(0.0, sat - 0.5) ** 2    # strength loss only when very wet
        rate = min(8.0, 0.1 + 1.5 * sat + 0.25 * (np.exp(3.5 * damage) - 1))  # deg/min
        vib = 0.03 + (rng.exponential(0.3) if damage > 0.5 else 0.0)          # burst near failure
        tilt = min(45.0, tilt + rate)                # 1 reading per minute
        rows.append(_row(rng, m, tilt, rate, vib))
    return rows


def _low_moisture(rng, n):
    """Dry soil with minor tilt bumps, knocks and passing-truck vibration: never Alert."""
    rows = []
    for _ in range(n):
        m, tilt = rng.uniform(12, 44), rng.uniform(0, 5.5)
        rate, vib = rng.uniform(0.05, 1.4), rng.uniform(0.01, 0.14)
        r = rng.random()
        if r < 0.06:
            vib = rng.uniform(0.3, 0.8)              # vibration spike
        elif r < 0.10:
            rate = rng.uniform(2.0, 5.0)             # sensor knock
        rows.append(_row(rng, m, tilt, rate, vib))
    return rows


def _coverage(rng, n):
    """Random states across the full sensor range so every class is well covered."""
    rows = []
    for _ in range(n):
        rate = rng.choice([rng.uniform(0, 1.5), rng.uniform(1.5, 4.0), rng.uniform(4.0, 7.0)],
                          p=[0.35, 0.40, 0.25])
        vib = rng.exponential(0.08) if rng.random() < 0.8 else rng.uniform(0.3, 0.9)
        rows.append(_row(rng, rng.uniform(15, 100), rng.uniform(0, 10), rate, vib))
    return rows


def generate_synthetic(path=SYNTH_PATH, n_rows=1200, seed=SEED):
    """Create the labeled SYNTHETIC baseline dataset (not real field data)."""
    rng = np.random.default_rng(seed)
    n_low, n_cov, ep_len, chunk = 150, 150, 50, 10
    n_ep = (n_rows - n_low - n_cov) // ep_len
    blocks = [_episode(rng, ep_len, k) for k in (["failure", "failure", "watch", "stable"] * n_ep)[:n_ep]]
    for rows in (_low_moisture(rng, n_low), _coverage(rng, n_cov)):
        blocks += [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    rows = [r for i in rng.permutation(len(blocks)) for r in blocks[i]]

    df = pd.DataFrame(rows, columns=FEATURES + [TARGET])
    df.insert(0, "timestamp", pd.date_range("2026-01-01", periods=len(df), freq="1min")
              .strftime("%Y-%m-%dT%H:%M:%S"))
    df = df.round({"moisture_pct": 2, "tilt_deg": 3, "tilt_rate": 3, "vibration_g": 3})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ----------------------------------------------------------------------------
# 2. CSV loading / normalization
# ----------------------------------------------------------------------------
def _norm(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _to_levels(series, src):
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().mean() < 0.5:                     # text labels
        num = series.astype(str).str.strip().str.lower().map(LABEL_TEXT)
    elif src != TARGET and set(num.dropna().unique()) <= {0, 1}:
        num = num * 3                                # binary landslide flag -> Normal/Alert
    return num.round().clip(0, 3)


def load_csv(csv_path):
    """Load a CSV (unified or Kaggle-style) and return FEATURES + alert_level."""
    raw = pd.read_csv(csv_path)
    raw.columns = [_norm(c) for c in raw.columns]
    df, label_src = pd.DataFrame(index=raw.index), None
    for target, names in ALIASES.items():
        src = next((n for n in names if n in raw.columns), None)
        if src is None:
            continue
        df[target] = raw[src]
        if target == TARGET:
            label_src = src
    if TARGET not in df:
        raise ValueError("no label column found (expected alert_level/label/landslide...)")

    df[TARGET] = _to_levels(df[TARGET], label_src)
    df = df.dropna(subset=[TARGET])
    for col in FEATURES:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "moisture_pct" in df and df["moisture_pct"].max() <= 1.0:
        df["moisture_pct"] = df["moisture_pct"] * 100            # fraction -> percent
    if "tilt_rate" not in df:                                    # derive deg/min from tilt change
        step = df["tilt_deg"].diff().abs() if "tilt_deg" in df else pd.Series(0.0, index=df.index)
        if "timestamp" in df:
            mins = pd.to_datetime(df["timestamp"], errors="coerce").diff().dt.total_seconds() / 60
            step = step / mins.where(mins > 0)
        df["tilt_rate"] = step
    for col in FEATURES:
        if col not in df:
            print(f"  [warn] {Path(csv_path).name}: no '{col}' column, filling with 0")
            df[col] = 0.0
        df[col] = df[col].fillna(df[col].median()).fillna(0.0)
    df[TARGET] = df[TARGET].astype(int)
    return df[FEATURES + [TARGET]].reset_index(drop=True)


# ----------------------------------------------------------------------------
# 3. Training
# ----------------------------------------------------------------------------
def _train_and_save(df, dataset_info):
    X, y = df[FEATURES], df[TARGET]
    # Split by BLOCKS of consecutive rows (not single rows) so neighbouring readings from the
    # same rain episode never end up in both train and test -> a more honest accuracy.
    groups = np.arange(len(df)) // BLOCK
    try:
        tr_idx, te_idx = next(GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
        X_tr, X_te, y_tr, y_te = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    except ValueError:                                           # tiny / single-block data
        X_tr, X_te, y_tr, y_te = X, X, y, y

    # max_depth / min_samples_leaf limit overfitting to the synthetic rules
    model = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3,
                                   class_weight="balanced", random_state=SEED, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    metrics = {
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "classes": CLASSES,
        "confusion_matrix": confusion_matrix(y_te, pred, labels=[0, 1, 2, 3]).tolist(),
        "feature_importance": {f: round(float(v), 4)
                               for f, v in zip(FEATURES, model.feature_importances_)},
        "dataset_info": dataset_info,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.pkl")
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def retrain_from_csv(csv_path):
    """Train on one CSV (unified or Kaggle-style), save model + metrics, return metrics.

    CSVs with fewer than MIN_ROWS rows (e.g. a 20-second demo recording) are merged
    with data/baseline_synthetic.csv so the model stays usable.
    """
    df = load_csv(csv_path)
    info = f"{len(df)} rows from {Path(csv_path).name}"
    if len(df) < MIN_ROWS:
        if not SYNTH_PATH.exists():
            generate_synthetic()
        base = load_csv(SYNTH_PATH)
        df = pd.concat([df, base], ignore_index=True)
        info += (f" (under {MIN_ROWS} rows, merged with {len(base)} rows of "
                 f"{SYNTH_PATH.name} (synthetic))")
    return _train_and_save(df, info)


# ----------------------------------------------------------------------------
# 4. Entry point
# ----------------------------------------------------------------------------
def main():
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    synth = generate_synthetic()
    print(f"Generated SYNTHETIC baseline: {SYNTH_PATH.name} ({len(synth)} rows)")

    frames, parts = [], []
    for csv in sorted(DATA_DIR.glob("*.csv")):
        if csv.name.startswith("trial_"):
            # raw trial logs hold the system's OWN alert levels, not ground truth:
            # label them (or upload them via the Retrain button) before training on them
            print(f"  [skip] {csv.name}: unlabelled trial log")
            continue
        try:
            df = load_csv(csv)
        except Exception as e:
            print(f"  [skip] {csv.name}: {e}")
            continue
        frames.append(df)
        tag = "synthetic" if csv.name == SYNTH_PATH.name else "external"
        parts.append(f"{len(df)} rows {csv.name} ({tag})")
        print(f"  [use]  {csv.name}: {len(df)} rows")

    data = pd.concat(frames, ignore_index=True)
    info = (f"{len(data)} rows total: " + "; ".join(parts)
            + ". Synthetic rows are physics-based simulated data, not field measurements.")
    metrics = _train_and_save(data, info)

    print(f"\nTrained on {len(data)} rows")
    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print("Feature importance:", metrics["feature_importance"])
    print("Saved: model/model.pkl, model/metrics.json")


if __name__ == "__main__":
    main()
