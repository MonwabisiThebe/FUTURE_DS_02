"""Train, evaluate and select the churn model, size the retention campaign, and
produce a ranked list of active customers to target.

Usage (from the repository root):
    python scripts/run_pipeline.py
Outputs: reports/metrics.json, reports/retention_targets.csv, models/churn_model.joblib
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn.data import features, load_customers  # noqa: E402
from churn.economics import (Assumptions, breakeven_probability,  # noqa: E402
                             campaign_value)
from churn.modeling import (attach_train_means, boosting_search, evaluate,  # noqa: E402
                            logistic_search)
from churn.scoring import target_list  # noqa: E402


def main():
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    df = load_customers()
    X, y = features(df), df["Churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    # 1. Model selection with 5-fold CV on the training set, then one test-set check
    searches = {"Logistic regression": logistic_search(X_tr), "Gradient boosting": boosting_search(X_tr)}
    results = {}
    for name, search in searches.items():
        search.fit(X_tr, y_tr)
        results[name] = {"cv_roc_auc": round(search.best_score_, 4),
                         "best_params": search.best_params_,
                         **{k: round(v, 4) for k, v in evaluate(search.best_estimator_, X_te, y_te).items()}}
    chosen = "Logistic regression"  # as accurate as boosting, calibrated and explainable

    # 2. Campaign economics on the held-out test set
    a = Assumptions()
    model = attach_train_means(searches[chosen].best_estimator_, X_tr)
    prob = model.predict_proba(X_te)[:, 1]
    threshold = breakeven_probability(a)
    economics = {
        "assumptions": a.__dict__,
        "breakeven_probability": round(threshold, 4),
        "test_customers": int(len(y_te)),
        "net_value_target_by_model": round(campaign_value(y_te, X_te["MonthlyCharges"], prob >= threshold, a), 2),
        "net_value_target_everyone": round(campaign_value(y_te, X_te["MonthlyCharges"], np.ones(len(y_te), bool), a), 2),
        "share_targeted_by_model": round(float((prob >= threshold).mean()), 4),
    }

    # 3. Refit on all customers and score the active ones
    final = logistic_search(X).fit(X, y).best_estimator_
    final = attach_train_means(final, X)
    joblib.dump(final, ROOT / "models" / "churn_model.joblib")
    active = df[df["Churned"] == 0]
    targets = target_list(final, active, a)
    targets.to_csv(ROOT / "reports" / "retention_targets.csv", index=False)

    metrics = {"models": results, "chosen_model": chosen, "economics": economics,
               "active_customers": int(len(active)), "active_customers_targeted": int(len(targets))}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
