import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn.data import features, load_customers  # noqa: E402
from churn.economics import (Assumptions, breakeven_probability, campaign_value,  # noqa: E402
                             expected_value)
from churn.modeling import attach_train_means, column_contributions, logistic_search  # noqa: E402
from churn.survival import kaplan_meier, survival_at  # noqa: E402


@pytest.fixture(scope="module")
def customers():
    return load_customers()


@pytest.fixture(scope="module")
def fitted(customers):
    X, y = features(customers), customers["Churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    model = logistic_search(X_tr).fit(X_tr, y_tr).best_estimator_
    return attach_train_means(model, X_tr), X_tr, X_te, y_te


# ---------- data -----------------------------------------------------------------

def test_data_is_clean(customers):
    assert len(customers) == 7043
    assert customers["customerID"].is_unique
    assert customers.isna().sum().sum() == 0
    assert set(customers["Churned"].unique()) == {0, 1}


def test_features_exclude_target_and_id(customers):
    X = features(customers)
    assert not {"customerID", "Churn", "Churned"} & set(X.columns)


# ---------- model ----------------------------------------------------------------

def test_model_beats_chance_and_is_calibrated(fitted):
    model, _, X_te, y_te = fitted
    p = model.predict_proba(X_te)[:, 1]
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y_te, p) > 0.8
    # mean predicted probability should be close to the actual churn rate
    assert abs(p.mean() - y_te.mean()) < 0.03


def test_contributions_reconstruct_log_odds(fitted):
    """Column contributions + the average customer's log-odds = each customer's log-odds."""
    model, X_tr, X_te, _ = fitted
    lr = model.named_steps["model"]
    baseline = lr.intercept_[0] + model.train_means_ @ lr.coef_[0]
    reconstructed = baseline + column_contributions(model, X_te.head(50)).sum(axis=1)
    p = model.predict_proba(X_te.head(50))[:, 1]
    assert np.allclose(reconstructed, np.log(p / (1 - p)))


# ---------- economics ------------------------------------------------------------

def test_breakeven_probability_formula():
    a = Assumptions(offer_months=0.75, success_rate=0.3, value_months=12)
    assert breakeven_probability(a) == pytest.approx(0.75 / 3.6)
    # at the break-even probability the expected value is zero for any charge
    assert np.allclose(expected_value([breakeven_probability(a)] * 2, [20, 100], a), 0)


def test_targeting_nobody_is_worth_zero():
    assert campaign_value([1, 0], [50, 50], [False, False]) == 0


# ---------- survival -------------------------------------------------------------

def test_kaplan_meier_without_events_stays_at_one():
    curve = kaplan_meier([1, 2, 3], [0, 0, 0])
    assert (curve["survival"] == 1).all()


def test_kaplan_meier_simple_case():
    # 4 customers; one churns at month 1, others censored later
    curve = kaplan_meier([1, 2, 3, 4], [1, 0, 0, 0])
    assert survival_at(curve, 1) == pytest.approx(0.75)
    assert survival_at(curve, 4) == pytest.approx(0.75)
