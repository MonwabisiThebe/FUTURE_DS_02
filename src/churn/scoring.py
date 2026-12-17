"""Score customers and build a ranked retention target list."""
import pandas as pd

from .data import ID, features
from .economics import Assumptions, breakeven_probability, expected_value
from .modeling import reason_codes


def target_list(model, customers: pd.DataFrame, a: Assumptions = Assumptions()) -> pd.DataFrame:
    """Rank customers by expected value of a retention offer.

    Only customers whose churn probability is above the break-even point are
    returned, with their top reasons, so a retention team knows who to call and why.
    """
    X = features(customers)
    prob = model.predict_proba(X)[:, 1]
    out = pd.DataFrame({
        ID: customers[ID].values,
        "churn_probability": prob.round(3),
        "monthly_charges": customers["MonthlyCharges"].values,
        "expected_value_of_offer": expected_value(prob, customers["MonthlyCharges"], a).round(2),
        "top_reasons": reason_codes(model, X).values,
        "contract": customers["Contract"].values,
        "tenure_months": customers["tenure"].values,
    })
    out = out[out["churn_probability"] >= breakeven_probability(a)]
    return out.sort_values("expected_value_of_offer", ascending=False).reset_index(drop=True)
