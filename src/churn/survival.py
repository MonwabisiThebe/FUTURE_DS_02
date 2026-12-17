"""Kaplan-Meier survival curves, implemented directly with NumPy.

Duration = tenure in months. Event = the customer churned. Customers who are
still active are right-censored: we only know they stayed at least `tenure` months.
"""
import numpy as np
import pandas as pd


def kaplan_meier(durations, events) -> pd.DataFrame:
    """Return the survival curve S(t): the share of customers still active after t months."""
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    times = np.unique(d)
    at_risk = np.array([(d >= t).sum() for t in times])
    churned = np.array([((d == t) & (e == 1)).sum() for t in times])
    survival = np.cumprod(1 - churned / at_risk)
    return pd.DataFrame({"month": times, "at_risk": at_risk, "churned": churned,
                         "survival": survival})


def survival_at(curve: pd.DataFrame, month: float) -> float:
    """S(month): survival at the last event time at or before `month`."""
    past = curve[curve["month"] <= month]
    return float(past["survival"].iloc[-1]) if len(past) else 1.0


def median_lifetime(curve: pd.DataFrame) -> float:
    """First month where survival drops to 50% or below (NaN if it never does)."""
    below = curve[curve["survival"] <= 0.5]
    return float(below["month"].iloc[0]) if len(below) else float("nan")
