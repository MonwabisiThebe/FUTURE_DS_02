"""Retention campaign economics: choose who to target by expected profit, not by accuracy.

Assumptions (all parameters, so they can be changed and stress-tested):
- A retention offer costs `offer_months` x the customer's monthly charge
  (for example, a 25% discount for 3 months = 0.75 months of revenue).
- The offer saves a would-be churner with probability `success_rate`.
- A saved customer is worth `value_months` x their monthly charge in future revenue.
- The offer is wasted on customers who would have stayed anyway.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Assumptions:
    offer_months: float = 0.75
    success_rate: float = 0.30
    value_months: float = 12.0


def campaign_value(churned, monthly_charges, targeted, a: Assumptions = Assumptions()) -> float:
    """Realised net value of offering retention to the `targeted` customers."""
    churned = np.asarray(churned, dtype=float)
    charges = np.asarray(monthly_charges, dtype=float)
    targeted = np.asarray(targeted, dtype=bool)
    saved_value = churned * a.success_rate * a.value_months * charges
    cost = a.offer_months * charges
    return float(((saved_value - cost) * targeted).sum())


def expected_value(prob, monthly_charges, a: Assumptions = Assumptions()) -> np.ndarray:
    """Expected net value of targeting each customer, given a churn probability."""
    prob = np.asarray(prob, dtype=float)
    charges = np.asarray(monthly_charges, dtype=float)
    return prob * a.success_rate * a.value_months * charges - a.offer_months * charges


def breakeven_probability(a: Assumptions = Assumptions()) -> float:
    """Target a customer when churn probability exceeds this value.

    The monthly charge cancels out: p x success x value_months > offer_months.
    """
    return a.offer_months / (a.success_rate * a.value_months)


def threshold_curve(churned, prob, monthly_charges, a: Assumptions = Assumptions(),
                    thresholds=np.linspace(0, 1, 101)) -> pd.DataFrame:
    """Realised campaign value and share of customers targeted for each threshold."""
    rows = []
    for t in thresholds:
        targeted = np.asarray(prob) >= t
        rows.append({"threshold": t, "share targeted": targeted.mean(),
                     "net value": campaign_value(churned, monthly_charges, targeted, a)})
    return pd.DataFrame(rows)
