"""Shared preprocessing for the Real Estate Segmentation project (Member 3).

transform_new_data(df) applies exactly the same engineering, encoding and
scaling steps as notebooks/03_feature_engineering.ipynb to raw property rows,
and returns a DataFrame whose columns (and order) match
data/processed/features_scaled.csv.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

_cache = {}


def _load():
    """Load the fitted objects once and reuse them."""
    if not _cache:
        _cache["scaler"] = joblib.load(MODELS_DIR / "scaler.joblib")
        _cache["encoder"] = joblib.load(MODELS_DIR / "encoder.joblib")
        with open(MODELS_DIR / "preprocessing_params.json") as f:
            _cache["params"] = json.load(f)
        with open(MODELS_DIR / "feature_columns.json") as f:
            _cache["columns"] = json.load(f)
    return _cache


def transform_new_data(df):
    """Turn raw property rows into the scaled feature vector used for clustering.

    Required raw columns: Type, Regionname, Rooms, Bathroom, Car, Price,
    Distance, Landsize, BuildingArea, Lattitude, Longtitude, Propertycount.
    Returns a DataFrame with the same columns, order and scale as the training matrix.
    """
    obj = _load()
    scaler, encoder = obj["scaler"], obj["encoder"]
    params, feature_columns = obj["params"], obj["columns"]

    df = df.copy()

    missing = [c for c in params["raw_input_columns"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df[params["raw_input_columns"]].isna().any().any():
        raise ValueError("Input contains missing values; fill every field before transforming.")
    if (df["Rooms"] < 1).any() or (df["Price"] <= 0).any() or (df["BuildingArea"] <= 0).any() or (df["Landsize"] < 0).any():
        raise ValueError("Rooms must be >= 1, Price and BuildingArea > 0, Landsize >= 0.")

    
    for col, upper in params["cap_upper"].items():
        df[col] = df[col].clip(upper=upper)

  
    df["price_per_sqm"] = df["Price"] / df["BuildingArea"]
    df["bath_per_room"] = df["Bathroom"] / df["Rooms"]
    low, high = params["price_per_sqm_clip"]
    df["price_per_sqm"] = df["price_per_sqm"].clip(low, high)

    
    df["Regionname"] = df["Regionname"].replace(params["victoria_map"])
    cat_cols = params["cat_cols"]
    encoded = pd.DataFrame(
        encoder.transform(df[cat_cols]),
        columns=encoder.get_feature_names_out(cat_cols),
        index=df.index,
    ).astype(int)
    df = pd.concat([df.drop(columns=cat_cols), encoded], axis=1)

    
    num_cols = params["num_cols"]
    X = df[num_cols].copy()
    X["Price"] = np.log(X["Price"])
    X["BuildingArea"] = np.log1p(X["BuildingArea"])
    X["Landsize"] = np.sqrt(X["Landsize"])
    df[num_cols] = scaler.transform(X)

    return df[feature_columns]
