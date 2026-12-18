"""End-to-end training & evaluation script across Household, Campus, and Industrial modes."""

from __future__ import annotations

import sys

from src.config import ARTIFACTS_DIR, SECTOR_CONFIGS
from src.data_pipeline import (
    clean_meter_data,
    engineer_features,
    generate_sector_meter_data,
    save_sample_dataset,
)
from src.models import train_and_evaluate_all


def train_sector(sector: str) -> None:
    slug = sector.lower().strip()
    art_dir = ARTIFACTS_DIR / slug
    print(f"\n=== Training Sector: {sector} ===")
    raw_df = generate_sector_meter_data(sector=sector, days=120)
    csv_path = save_sample_dataset(raw_df, sector=sector)
    clean_df, report = clean_meter_data(raw_df)
    feat_df = engineer_features(clean_df)
    results = train_and_evaluate_all(feat_df, artifacts_dir=art_dir)

    print(f"Dataset: {csv_path} ({report['cleaned_rows']} rows, {report['missing_kwh_imputed']} imputed)")
    print(f"LSTM Backend: {results['metrics']['lstm_backend']}")
    for name, m in results["metrics"]["models"].items():
        print(
            f"  - {name:25s} | MAE={m['MAE']:6.3f} kWh | "
            f"RMSE={m['RMSE']:6.3f} kWh | MAPE={m['MAPE_%']:5.2f}% | R2={m['R2']:.4f}"
        )
    flagged = int(results["test_predictions"]["is_anomaly"].sum())
    print(f"Flagged {flagged} anomalous hours in the 14-day test window.")


def main() -> None:
    requested = sys.argv[1:] if len(sys.argv) > 1 else list(SECTOR_CONFIGS.keys())
    for sector in requested:
        if sector not in SECTOR_CONFIGS:
            raise ValueError(f"Unknown sector '{sector}'. Choose from {list(SECTOR_CONFIGS.keys())}")
        train_sector(sector)
    print("\nAll requested sector models trained! Run: streamlit run app.py")


if __name__ == "__main__":
    main()
