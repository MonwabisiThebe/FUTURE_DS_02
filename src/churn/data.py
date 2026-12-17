"""Loading and cleaning the Telco customer data."""
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ID, TARGET = "customerID", "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_customers(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Return cleaned customers with a 0/1 `Churned` column.

    The 11 blank TotalCharges values all belong to customers with 0 months of
    tenure (not billed yet), so they are set to 0 rather than dropped.
    """
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank = df["TotalCharges"].isna()
    if not (df.loc[blank, "tenure"] == 0).all():
        raise ValueError("Unexpected blank TotalCharges for customers with tenure > 0")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    if TARGET in df:
        df["Churned"] = (df[TARGET] == "Yes").astype(int)
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs: every column except the ID and the target."""
    return df.drop(columns=[c for c in (ID, TARGET, "Churned") if c in df])


def categorical_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in NUMERIC]
