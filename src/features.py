from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_RAW_COLS = [
    "OverallQual",
    "OverallCond",
    "GrLivArea",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "GarageCars",
    "GarageArea",
    "FullBath",
    "HalfBath",
    "BsmtFullBath",
    "BsmtHalfBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "YearBuilt",
    "YearRemodAdd",
    "YrSold",
    "LotArea",
]

CATEGORICAL_COLS = [
    "Neighborhood",
    "HouseStyle",
    "BldgType",
    "KitchenQual",
    "ExterQual",
    "Foundation",
    "CentralAir",
]

ENGINEERED_COLS = [
    "TotalSF",
    "TotalBath",
    "HouseAge",
    "RemodAge",
    "IsRemodeled",
    "QualXArea",
    "LivingToLotRatio",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize schema and compute domain-specific real estate features."""
    out = df.copy()

    for col in NUMERIC_RAW_COLS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in CATEGORICAL_COLS:
        if col not in out.columns:
            out[col] = "Unknown"
        out[col] = out[col].fillna("Unknown").astype(str)

    # Domain feature engineering
    out["TotalSF"] = out["GrLivArea"].fillna(0) + out["TotalBsmtSF"].fillna(0)
    out["TotalBath"] = (
        out["FullBath"].fillna(0)
        + 0.5 * out["HalfBath"].fillna(0)
        + out["BsmtFullBath"].fillna(0)
        + 0.5 * out["BsmtHalfBath"].fillna(0)
    )

    yr_sold = out["YrSold"].fillna(2010)
    yr_built = out["YearBuilt"].fillna(1980)
    yr_remod = out["YearRemodAdd"].fillna(yr_built)

    out["HouseAge"] = np.clip(yr_sold - yr_built, 0, 200)
    out["RemodAge"] = np.clip(yr_sold - yr_remod, 0, 200)
    out["IsRemodeled"] = (yr_remod > yr_built).astype(int)
    out["QualXArea"] = out["OverallQual"].fillna(5) * out["TotalSF"]
    out["LivingToLotRatio"] = out["GrLivArea"].fillna(0) / np.maximum(out["LotArea"].fillna(1), 1)

    return out


def get_feature_lists() -> tuple[list[str], list[str]]:
    numeric_features = NUMERIC_RAW_COLS + ENGINEERED_COLS
    categorical_features = CATEGORICAL_COLS
    return numeric_features, categorical_features


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )