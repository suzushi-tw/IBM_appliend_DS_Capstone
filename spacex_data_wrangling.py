"""
SpaceX Falcon 9 - Data Wrangling
IBM Applied Data Science Capstone - Slide 5

Reads dataset_part_1.csv (API) or dataset_part_2_webscraping.csv (scraping),
cleans and engineers features, outputs dataset_part_3_wrangled.csv.
"""

import pandas as pd
import numpy as np

# ── Load ───────────────────────────────────────────────────────────────────────

def load_data(path="dataset_part_1.csv"):
    df = pd.read_csv(path)
    print(f"Loaded {path}: {df.shape}")
    return df


# ── Missing value analysis ─────────────────────────────────────────────────────

def missing_report(df):
    missing = df.isnull().sum()
    pct     = (missing / len(df) * 100).round(2)
    report  = pd.DataFrame({"missing": missing, "pct": pct})
    print("\n── Missing values ────────────────────────────")
    print(report[report["missing"] > 0].to_string())
    return report


# ── Imputation & cleaning ─────────────────────────────────────────────────────

def clean(df):
    # payload_mass: fill with column mean (reasonable imputation for numeric)
    if "payload_mass" in df.columns:
        mean_mass = df["payload_mass"].mean()
        df["payload_mass"] = df["payload_mass"].fillna(mean_mass)

    # Categorical columns: fill blanks with "Unknown"
    cat_cols = ["orbit", "launch_site", "version_booster",
                "booster_version", "customer"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").str.strip()

    # Parse date column
    date_col = "date_utc" if "date_utc" in df.columns else "date"
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df["year"]   = df[date_col].dt.year
    df["month"]  = df[date_col].dt.month

    return df


# ── Feature engineering ───────────────────────────────────────────────────────

ORBIT_SUCCESS_TARGETS = ["LEO", "ISS", "PO", "ES-L1", "HEO", "MEO", "SSO"]

def engineer_features(df):
    # Classify orbit type as success-favorable or not
    if "orbit" in df.columns:
        df["orbit_favorable"] = df["orbit"].apply(
            lambda o: 1 if any(t in str(o) for t in ORBIT_SUCCESS_TARGETS) else 0
        )

    # Booster reuse flag
    if "reused" in df.columns:
        df["reused_flag"] = df["reused"].apply(
            lambda x: 1 if str(x).lower() == "true" else 0
        )

    # GridFins flag
    if "gridfins" in df.columns:
        df["gridfins_flag"] = df["gridfins"].apply(
            lambda x: 1 if str(x).lower() == "true" else 0
        )

    # Legs flag
    if "legs" in df.columns:
        df["legs_flag"] = df["legs"].apply(
            lambda x: 1 if str(x).lower() == "true" else 0
        )

    return df


# ── One-hot encode categoricals for ML downstream ─────────────────────────────

def encode(df, cols=("orbit", "launch_site")):
    for col in cols:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col)
            df = pd.concat([df, dummies], axis=1)
    return df


# ── Pipeline ───────────────────────────────────────────────────────────────────

def wrangle(input_path="dataset_part_1.csv",
            output_path="dataset_part_3_wrangled.csv"):
    df = load_data(input_path)
    missing_report(df)

    df = clean(df)
    df = engineer_features(df)

    # Ensure binary class column exists
    if "class" not in df.columns:
        if "booster_landing" in df.columns:
            df["class"] = (df["booster_landing"] == "Success").astype(int)
        elif "launch_outcome" in df.columns:
            df["class"] = df["launch_outcome"].str.lower().str.contains("success").astype(int)
        else:
            raise ValueError("Cannot derive target 'class' column from input data.")

    print(f"\nClass distribution:\n{df['class'].value_counts().to_string()}")
    print(f"Success rate: {df['class'].mean():.1%}")

    df.to_csv(output_path, index=False)
    print(f"\nSaved → {output_path}  shape={df.shape}")
    return df


if __name__ == "__main__":
    # Try API dataset first, fall back to scraped
    import os
    src = "dataset_part_1.csv" if os.path.exists("dataset_part_1.csv") \
          else "dataset_part_2_webscraping.csv"
    df = wrangle(src)
    print(df.dtypes)
