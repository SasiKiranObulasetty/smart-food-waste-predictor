"""Tests for dataset ingestion, cleaning, missing-value imputation, and feature preparation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from backend.services.preprocessing import (
    FEATURE_COLUMNS,
    build_preprocessor,
    load_and_clean_dataset,
    prepare_feature_frame,
)


def test_load_and_clean_dataset_production_csv(isolated_env: dict[str, Path]) -> None:
    cleaned = load_and_clean_dataset(isolated_env["data_path"])
    assert cleaned.rows_raw >= 700
    assert cleaned.rows_clean == cleaned.rows_raw
    assert cleaned.rows_dropped == 0
    assert list(cleaned.dataframe["meal_type"].unique())
    assert cleaned.dataframe["consumed_qty"].min() >= 0


def test_preprocessing_drops_negative_and_imputes_covariates(tmp_path: Path) -> None:
    rows = []
    for i in range(25):
        rows.append(
            {
                "date": f"2026-01-{(i % 28) + 1:02d}",
                "meal_type": "lunch" if i % 2 == 0 else "dinner",
                "weekday": "" if i == 0 else "Monday",
                "is_holiday": None if i == 1 else 0,
                "temperature_c": None if i == 2 else 22.5,
                "is_rainy": 0,
                "campus_event": None if i == 3 else "none",
                "enrolled_students": -100 if i == 4 else 1200,
                "prepared_qty": 950,
                "consumed_qty": -5 if i == 5 else 820,
                "wasted_qty": 130,
            }
        )
    csv_file = tmp_path / "messy_canteen.csv"
    pd.DataFrame(rows).to_csv(csv_file, index=False)

    cleaned = load_and_clean_dataset(csv_file)
    assert cleaned.rows_raw == 25
    assert cleaned.rows_dropped == 2  # row 4 (negative enrolled) & row 5 (negative consumed)
    assert cleaned.rows_clean == 23
    assert cleaned.missing_values_imputed >= 4

    features = prepare_feature_frame(cleaned.dataframe)
    assert list(features.columns) == FEATURE_COLUMNS
    assert not features.isna().any().any()


def test_preprocessing_rejects_missing_required_columns(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame([{"date": "2026-01-01", "meal_type": "lunch"}]).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_and_clean_dataset(bad_csv)


def test_preprocessor_transforms_cleanly_on_unseen_event() -> None:
    train_df = pd.DataFrame(
        [
            {
                "meal_type": "lunch",
                "weekday": "Monday",
                "is_holiday": 0,
                "temperature_c": 24.0,
                "is_rainy": 0,
                "campus_event": "none",
                "enrolled_students": 1200,
            },
            {
                "meal_type": "dinner",
                "weekday": "Saturday",
                "is_holiday": 1,
                "temperature_c": 19.0,
                "is_rainy": 1,
                "campus_event": "exam_week",
                "enrolled_students": 1250,
            },
        ]
    )
    unseen_df = pd.DataFrame(
        [
            {
                "meal_type": "breakfast",
                "weekday": "Sunday",
                "is_holiday": 1,
                "temperature_c": 17.5,
                "is_rainy": 0,
                "campus_event": "tech_fest",
                "enrolled_students": 1280,
            }
        ]
    )

    preprocessor = build_preprocessor()
    X_train = prepare_feature_frame(train_df)
    X_unseen = prepare_feature_frame(unseen_df)

    preprocessor.fit(X_train)
    transformed = preprocessor.transform(X_unseen)
    assert transformed.shape[0] == 1
    assert transformed.shape[1] > len(FEATURE_COLUMNS)
