"""Model definitions, cross-validated selection and per-customer reason codes."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import NUMERIC, categorical_columns

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def logistic_search(X: pd.DataFrame) -> GridSearchCV:
    """Interpretable logistic regression.

    - Uses log(1 + tenure) and the categorical service/contract columns.
    - Leaves out MonthlyCharges and TotalCharges: charges are set by the services
      a customer chooses (and TotalCharges is roughly tenure x monthly charge), so
      they duplicate other inputs and make the coefficients unstable and hard to read.
    - No class weights, so the predicted probabilities stay calibrated, which
      the campaign economics needs.
    """
    log_tenure = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                           ("scale", StandardScaler())])
    prep = ColumnTransformer([
        ("num", log_tenure, ["tenure"]),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical_columns(X)),
    ])  # any other column (the charges) is dropped
    pipe = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=5000))])
    return GridSearchCV(pipe, {"model__C": [0.03, 0.1, 0.3, 1, 3]}, cv=CV, scoring="roc_auc")


def boosting_search(X: pd.DataFrame) -> GridSearchCV:
    """Gradient boosting on every feature, including the charges."""
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns(X)),
    ])
    pipe = Pipeline([("prep", prep), ("model", HistGradientBoostingClassifier(random_state=42))])
    grid = {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3],
            "model__max_iter": [100, 300]}
    return GridSearchCV(pipe, grid, cv=CV, scoring="roc_auc")


def evaluate(model, X, y) -> dict:
    p = model.predict_proba(X)[:, 1]
    return {"ROC-AUC": roc_auc_score(y, p),
            "PR-AUC": average_precision_score(y, p),
            "Brier score": brier_score_loss(y, p)}


# ---------- reason codes ---------------------------------------------------------

def attach_train_means(model: Pipeline, X_train: pd.DataFrame) -> Pipeline:
    """Store the average transformed training row (the 'average customer')."""
    Z = model.named_steps["prep"].transform(X_train)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    model.train_means_ = Z.mean(axis=0)
    return model


def column_contributions(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Log-odds contribution of each original column, relative to the average customer.

    For a fitted logistic pipeline, contribution of transformed feature j is
    coef_j x (z_j - mean z_j). One-hot columns are summed back to their source
    column, so each column gets a single contribution.
    """
    prep, lr = model.named_steps["prep"], model.named_steps["model"]
    Z = prep.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    contrib = (Z - model.train_means_) * lr.coef_[0]
    names = prep.get_feature_names_out()
    source = []
    for n in names:
        kind, rest = n.split("__", 1)
        source.append(rest if kind == "num" else next(c for c in X.columns
                                                      if rest == c or rest.startswith(c + "_")))
    return pd.DataFrame(contrib, index=X.index, columns=names).T.groupby(source).sum().T


def _describe(column: str, value) -> str:
    if column == "tenure":
        return f"tenure {value:.0f} month" + ("" if value == 1 else "s")
    if column == "SeniorCitizen":
        return "senior citizen" if value == 1 else "not a senior citizen"
    return f"{column}: {value}"


def reason_codes(model: Pipeline, X: pd.DataFrame, top: int = 3) -> pd.Series:
    """The `top` columns pushing each customer's churn risk up the most."""
    contrib = column_contributions(model, X)
    reasons = []
    for idx, row in contrib.iterrows():
        up = row[row > 0].sort_values(ascending=False).head(top)
        reasons.append("; ".join(_describe(c, X.at[idx, c]) for c in up.index))
    return pd.Series(reasons, index=X.index, name="top_reasons")
