"""Dataset loading, cleaning, feature preparation, and scikit-learn preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REQUIRED_COLUMNS = (
    "date",
    "meal_type",
    "weekday",
    "is_holiday",
    "temperature_c",
    "is_rainy",
    "campus_event",
    "enrolled_students",
    "prepared_qty",
    "consumed_qty",
    "wasted_qty",
)

NUMERIC_FEATURES = [
    "temperature_c",
    "enrolled_students",
    "is_holiday",
    "is_rainy",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "meal_type",
    "weekday",
    "campus_event",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "consumed_qty"
VALID_MEAL_TYPES = {"breakfast", "lunch", "snacks", "dinner"}


@dataclass(frozen=True)
class CleanedDataset:
    """Cleaned DataFrame alongside audit counts of dropped rows and imputed values."""

    dataframe: pd.DataFrame
    rows_raw: int
    rows_clean: int
    rows_dropped: int
    missing_values_imputed: int


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Derive deterministic model features from raw input rows without fitting transformers."""
    features = df.copy()
    features["weekday"] = features["weekday"].astype(str)
    features["meal_type"] = features["meal_type"].astype(str).str.lower().str.strip()
    features["campus_event"] = features["campus_event"].astype(str).str.lower().str.strip()
    features["is_holiday"] = features["is_holiday"].astype(int)
    features["is_rainy"] = features["is_rainy"].astype(int)
    features["is_weekend"] = features["weekday"].isin(["Saturday", "Sunday"]).astype(int)
    features["temperature_c"] = features["temperature_c"].astype(float)
    features["enrolled_students"] = features["enrolled_students"].astype(int)
    return features[FEATURE_COLUMNS]


def build_preprocessor() -> ColumnTransformer:
    """Construct an unfitted ColumnTransformer for numeric scaling and categorical encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def load_and_clean_dataset(csv_path: Path) -> CleanedDataset:
    """Load canteen CSV, validate schema, filter invalid rows, and impute non-target missing values."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    raw_df = pd.read_csv(csv_path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_cols)}")

    rows_raw = len(raw_df)
    df = raw_df.copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["meal_type"] = df["meal_type"].astype(str).str.lower().str.strip()

    numeric_cols = ["temperature_c", "enrolled_students", "prepared_qty", "consumed_qty", "wasted_qty"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows that violate schema or lack a valid target / core identifiers
    valid_mask = (
        df["date"].notna()
        & df["meal_type"].isin(VALID_MEAL_TYPES)
        & df["consumed_qty"].notna()
        & (df["consumed_qty"] >= 0)
        & df["enrolled_students"].notna()
        & (df["enrolled_students"] > 0)
        & df["prepared_qty"].notna()
        & (df["prepared_qty"] >= 0)
    )
    df = df.loc[valid_mask].copy()

    imputed_count = 0

    # Derive weekday from parsed date if missing
    missing_weekday = df["weekday"].isna() | (df["weekday"].astype(str).str.strip() == "")
    if missing_weekday.any():
        imputed_count += int(missing_weekday.sum())
        df.loc[missing_weekday, "weekday"] = df.loc[missing_weekday, "date"].dt.day_name()

    # Impute boolean/categorical/numerical covariates cleanly
    for binary_col in ("is_holiday", "is_rainy"):
        df[binary_col] = pd.to_numeric(df[binary_col], errors="coerce")
        na_mask = df[binary_col].isna()
        if na_mask.any():
            imputed_count += int(na_mask.sum())
            df.loc[na_mask, binary_col] = 0
        df[binary_col] = df[binary_col].clip(0, 1).astype(int)

    event_na = df["campus_event"].isna() | (df["campus_event"].astype(str).str.strip() == "")
    if event_na.any():
        imputed_count += int(event_na.sum())
        df.loc[event_na, "campus_event"] = "none"

    temp_na = df["temperature_c"].isna()
    if temp_na.any():
        imputed_count += int(temp_na.sum())
        median_temp = float(df["temperature_c"].median()) if df["temperature_c"].notna().any() else 22.0
        df.loc[temp_na, "temperature_c"] = median_temp

    wasted_na = df["wasted_qty"].isna() | (df["wasted_qty"] < 0)
    if wasted_na.any():
        imputed_count += int(wasted_na.sum())
        df.loc[wasted_na, "wasted_qty"] = (df["prepared_qty"] - df["consumed_qty"]).clip(lower=0)

    df = df.sort_values(["date", "meal_type"]).reset_index(drop=True)
    rows_clean = len(df)
    if rows_clean < 20:
        raise ValueError(f"Insufficient valid rows ({rows_clean}) to train forecasting models.")

    return CleanedDataset(
        dataframe=df,
        rows_raw=rows_raw,
        rows_clean=rows_clean,
        rows_dropped=rows_raw - rows_clean,
        missing_values_imputed=imputed_count,
    )
