"""Data collection, cleaning, and feature engineering pipeline.

Generates realistic hourly smart-meter readings for Household, Campus, and Industrial
sectors, and supports loading and cleaning external CSV meter datasets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    OFF_PEAK_DISCOUNT_FACTOR,
    PEAK_HOURS,
    PEAK_SURCHARGE_FACTOR,
    RANDOM_SEED,
    SECTOR_CONFIGS,
    get_all_zone_profiles,
)

FEATURE_COLUMNS = [
    "building_id",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_peak_hour",
    "temperature_c",
    "humidity_pct",
    "occupancy_ratio",
    "cooling_degree_hours",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24",
    "rolling_std_24",
]


def _hourly_occupancy(building: str, hour: int, is_weekend: bool) -> float:
    """Return normalized occupancy / activity [0..1] for any Household, Campus, or Industrial zone."""
    # Household zones
    if building == "Living Room & AC":
        if 18 <= hour <= 22:
            return 0.92
        if 7 <= hour <= 9 or 13 <= hour <= 17:
            return 0.65 if is_weekend else 0.42
        return 0.08
    if building == "Master & Kids Bedrooms":
        if 22 <= hour or hour <= 6:
            return 0.94
        if 14 <= hour <= 16 and is_weekend:
            return 0.55
        return 0.12
    if building == "Kitchen & Refrigerator":
        if hour in (7, 8, 9, 12, 13, 19, 20, 21):
            return 0.88
        return 0.28
    if building == "Water Heater (Geyser) & Bath":
        if hour in (6, 7, 8, 20, 21):
            return 0.90
        return 0.04
    if building == "Home Office & EV / Inverter":
        if 9 <= hour <= 18 and not is_weekend:
            return 0.85
        if 19 <= hour <= 23:
            return 0.60
        return 0.10

    # Industrial zones
    if building in ("CNC & Assembly Line", "Packaging & Admin Floor"):
        if is_weekend:
            return 0.22
        if 8 <= hour <= 20:
            return 0.94
        if 21 <= hour <= 22:
            return 0.45
        return 0.08
    if building in ("Chiller & HVAC Plant", "Air Compressors & Pumps"):
        if is_weekend:
            return 0.35
        if 7 <= hour <= 21:
            return 0.88
        return 0.18
    if building == "Warehouse & Cold Storage":
        return 0.85 if 8 <= hour <= 20 else 0.62

    # Campus zones
    if building == "Hostel & Mess":
        if 0 <= hour <= 6 or hour >= 22:
            occ = 0.90
        elif 7 <= hour <= 9 or 19 <= hour <= 21:
            occ = 0.85
        elif 10 <= hour <= 17:
            occ = 0.30 if not is_weekend else 0.72
        else:
            occ = 0.65
        return float(np.clip(occ, 0.05, 1.0))

    if building == "Auditorium & Sports":
        if is_weekend:
            return 0.55 if 10 <= hour <= 20 else 0.08
        if 15 <= hour <= 20:
            return 0.75
        if 9 <= hour <= 14:
            return 0.35
        return 0.05

    # Academic Block A, Engineering Lab Block, Library & Admin
    if is_weekend:
        if building == "Library & Admin" and 10 <= hour <= 17:
            return 0.35
        return 0.08
    if 9 <= hour <= 17:
        return 0.92 if 10 <= hour <= 16 else 0.78
    if 18 <= hour <= 20:
        return 0.38 if building == "Library & Admin" else 0.25
    return 0.05


def generate_sector_meter_data(
    sector: str = "Campus",
    days: int = 120,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Synthesize hourly smart-meter data for Household, Campus, or Industrial sector."""
    sector_cfg = SECTOR_CONFIGS.get(sector, SECTOR_CONFIGS["Campus"])
    zone_profiles = sector_cfg["zones"]
    sector_offset = {"Household": 11, "Campus": 0, "Industrial": 23}.get(sector, 0)
    rng = np.random.default_rng(seed + sector_offset)

    end_ts = pd.Timestamp("2026-12-17 23:00:00")
    timestamps = pd.date_range(end=end_ts, periods=days * 24, freq="h")

    hour_of_day = timestamps.hour.to_numpy()
    day_of_year = timestamps.dayofyear.to_numpy()

    seasonal_temp = 26.5 + 3.5 * np.sin(2 * np.pi * (day_of_year - 80) / 365.0)
    diurnal_temp = 5.2 * np.sin(2 * np.pi * (hour_of_day - 9) / 24.0)
    temp_noise = rng.normal(0.0, 0.9, size=len(timestamps))
    temperature_c = np.round(seasonal_temp + diurnal_temp + temp_noise, 2)
    humidity_pct = np.round(
        np.clip(72.0 - 1.8 * diurnal_temp + rng.normal(0, 4.0, size=len(timestamps)), 28.0, 96.0),
        1,
    )

    records = []
    zone_names = list(zone_profiles.keys())
    min_kw = 0.08 if sector == "Household" else 4.0

    for b_idx, zone in enumerate(zone_names):
        prof = zone_profiles[zone]
        span = prof["peak_kw"] - prof["base_kw"]

        for t_idx, ts in enumerate(timestamps):
            hr = int(ts.hour)
            is_wknd = ts.dayofweek >= 5
            occ = _hourly_occupancy(zone, hr, is_wknd)
            temp = float(temperature_c[t_idx])
            hum = float(humidity_pct[t_idx])

            cdh = max(0.0, temp - 22.0)
            hvac_load = prof["hvac_share"] * span * (0.25 + 0.75 * occ) * min(1.35, cdh / 9.5)
            lighting_equip = (prof["lighting_share"] + 0.14) * span * occ
            weekend_scale = prof["weekend_factor"] if is_wknd else 1.0

            kwh = prof["base_kw"] * (0.65 + 0.35 * weekend_scale) + hvac_load + lighting_equip
            kwh *= float(rng.normal(1.0, 0.04))

            records.append(
                {
                    "timestamp": ts,
                    "building": zone,
                    "building_id": b_idx,
                    "temperature_c": temp,
                    "humidity_pct": hum,
                    "occupancy_ratio": round(occ, 3),
                    "kwh": round(max(min_kw, kwh), 3),
                    "injected_anomaly": False,
                }
            )

    df = pd.DataFrame(records)

    # Inject realistic sector-specific night waste anomalies (forgotten geyser/AC/lights/compressors)
    night_zones = {
        "Household": ["Living Room & AC", "Water Heater (Geyser) & Bath", "Home Office & EV / Inverter"],
        "Campus": ["Academic Block A", "Engineering Lab Block", "Library & Admin"],
        "Industrial": ["CNC & Assembly Line", "Air Compressors & Pumps", "Chiller & HVAC Plant"],
    }.get(sector, zone_names[:3])

    for zone in night_zones:
        night_mask = (
            (df["building"] == zone)
            & (df["timestamp"].dt.hour.isin([1, 2, 3, 4]))
            & (df["timestamp"].dt.dayofweek < 5)
        )
        candidates = df.index[night_mask].to_numpy()
        if len(candidates) > 0:
            chosen = rng.choice(candidates, size=min(10, len(candidates)), replace=False)
            df.loc[chosen, "kwh"] = (df.loc[chosen, "kwh"] * rng.uniform(1.90, 2.65, size=len(chosen))).round(3)
            df.loc[chosen, "injected_anomaly"] = True

    # Inject recent daytime fault spikes so alerts are visible across the 14-day window
    recent_mask = (df["timestamp"] >= df["timestamp"].max() - pd.Timedelta(days=10)) & (
        df["timestamp"].dt.hour.isin([12, 14, 15])
    )
    recent_candidates = df.index[recent_mask].to_numpy()
    if len(recent_candidates) >= 6:
        fault_chosen = rng.choice(recent_candidates, size=6, replace=False)
        df.loc[fault_chosen, "kwh"] = (df.loc[fault_chosen, "kwh"] * rng.uniform(1.60, 2.05, size=len(fault_chosen))).round(3)
        df.loc[fault_chosen, "injected_anomaly"] = True

    # Inject ~0.4% missing values so cleaning/imputation runs cleanly
    miss_idx = rng.choice(df.index.to_numpy(), size=max(5, int(0.004 * len(df))), replace=False)
    df.loc[miss_idx, "kwh"] = np.nan

    return df.sort_values(["building", "timestamp"]).reset_index(drop=True)


def generate_campus_meter_data(days: int = 120, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Backward-compatible helper for Campus sector generation."""
    return generate_sector_meter_data(sector="Campus", days=days, seed=seed)


def clean_meter_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw meter data: standardize schema, remove duplicates, impute gaps."""
    df = raw_df.copy()
    required = {"timestamp", "building", "kwh"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Uploaded dataset is missing required columns: {sorted(missing_cols)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "building"]).copy()

    initial_rows = len(df)
    missing_kwh_before = int(df["kwh"].isna().sum())

    df = df.sort_values(["building", "timestamp"])
    dupes_removed = int(df.duplicated(subset=["building", "timestamp"]).sum())
    df = df.drop_duplicates(subset=["building", "timestamp"], keep="last").reset_index(drop=True)

    known_zones = list(get_all_zone_profiles().keys())
    building_map = {b: i for i, b in enumerate(known_zones)}
    for b in df["building"].unique():
        if b not in building_map:
            building_map[b] = len(building_map)
    df["building_id"] = df["building"].map(building_map).astype(int)

    if "temperature_c" not in df.columns:
        hr = df["timestamp"].dt.hour
        df["temperature_c"] = np.round(27.0 + 4.5 * np.sin(2 * np.pi * (hr - 9) / 24.0), 2)
    if "humidity_pct" not in df.columns:
        df["humidity_pct"] = 62.0
    if "occupancy_ratio" not in df.columns:
        df["occupancy_ratio"] = [
            _hourly_occupancy(b, int(ts.hour), ts.dayofweek >= 5)
            for b, ts in zip(df["building"], df["timestamp"])
        ]
    if "injected_anomaly" not in df.columns:
        df["injected_anomaly"] = False

    df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")
    df["kwh"] = (
        df.groupby("building")["kwh"]
        .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
        .fillna(df["kwh"].median())
    )
    df["kwh"] = df["kwh"].clip(lower=0.05)

    for col in ["temperature_c", "humidity_pct", "occupancy_ratio"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df.groupby("building")[col].transform(lambda s: s.interpolate(limit_direction="both")).ffill().bfill()

    report = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(df),
        "duplicates_removed": dupes_removed,
        "missing_kwh_imputed": missing_kwh_before,
        "buildings": sorted(df["building"].unique().tolist()),
        "date_start": str(df["timestamp"].min()),
        "date_end": str(df["timestamp"].max()),
    }
    return df, report


def engineer_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar, cyclical, weather, tariff, and lag features per building/zone."""
    df = clean_df.sort_values(["building", "timestamp"]).copy()
    hr = df["timestamp"].dt.hour
    dow = df["timestamp"].dt.dayofweek
    month = df["timestamp"].dt.month

    df["hour"] = hr
    df["dayofweek"] = dow
    df["is_weekend"] = (dow >= 5).astype(int)
    df["is_peak_hour"] = hr.isin(PEAK_HOURS).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * hr / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hr / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    df["cooling_degree_hours"] = np.maximum(0.0, df["temperature_c"] - 22.0)

    grp = df.groupby("building")["kwh"]
    df["lag_1"] = grp.shift(1)
    df["lag_24"] = grp.shift(24)
    df["lag_168"] = grp.shift(168)
    df["rolling_mean_24"] = grp.transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
    df["rolling_std_24"] = grp.transform(lambda s: s.shift(1).rolling(24, min_periods=1).std()).fillna(0.0)

    df["tariff_multiplier"] = np.where(
        hr.isin(PEAK_HOURS),
        PEAK_SURCHARGE_FACTOR,
        np.where(hr.isin([23, 0, 1, 2, 3, 4, 5]), OFF_PEAK_DISCOUNT_FACTOR, 1.0),
    )

    df = df.dropna(subset=["lag_1", "lag_24", "lag_168"]).reset_index(drop=True)
    return df


def save_sample_dataset(df: pd.DataFrame, sector: str = "Campus") -> str:
    """Persist generated sector dataset to data/<sector>_energy_hourly.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    slug = sector.lower().strip()
    out_path = DATA_DIR / f"{slug}_energy_hourly.csv"
    df.to_csv(out_path, index=False)
    return str(out_path)
