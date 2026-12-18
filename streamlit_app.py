"""Interactive dashboard: churn overview, customer risk lookup and a retention campaign planner.

Run locally:  streamlit run streamlit_app.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from churn.data import features, load_customers  # noqa: E402
from churn.economics import (Assumptions, breakeven_probability, campaign_value,  # noqa: E402
                             expected_value, threshold_curve)
from churn.modeling import attach_train_means, column_contributions, logistic_search  # noqa: E402
from churn.scoring import target_list  # noqa: E402
from churn.survival import kaplan_meier, survival_at  # noqa: E402

BLUE, RED, GREY = "#5A7DA0", "#C55A5A", "#B0B0B0"
PALETTE = [RED, "#E3A857", BLUE, "#8FB996", "#8E7CC3"]

st.set_page_config(page_title="Churn & Retention Dashboard", layout="wide")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


# ---------- data and models (cached) ------------------------------------------------

@st.cache_data
def get_customers() -> pd.DataFrame:
    return load_customers()


@st.cache_resource
def get_models():
    """Model for evaluation (trained on 75%) and model for scoring (trained on everyone)."""
    df = get_customers()
    X, y = features(df), df["Churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    eval_model = attach_train_means(logistic_search(X_tr).fit(X_tr, y_tr).best_estimator_, X_tr)
    final = attach_train_means(logistic_search(X).fit(X, y).best_estimator_, X)
    return eval_model, final, X_te, y_te


df = get_customers()
eval_model, final_model, X_test, y_test = get_models()
active = df[df["Churned"] == 0].copy()
active["churn_probability"] = final_model.predict_proba(features(active))[:, 1]

st.sidebar.title("Churn & retention")
page = st.sidebar.radio("Page", ["Churn overview", "Customer risk lookup", "Campaign planner"])
st.sidebar.caption("Data: IBM Telco Customer Churn (7,043 customers). "
                   "Model: calibrated logistic regression, test ROC-AUC 0.85.")
st.sidebar.markdown("[Source code on GitHub](https://github.com/MonwabisiThebe/FUTURE_DS_02)")


# ---------- page 1: churn overview -----------------------------------------------------

if page == "Churn overview":
    st.title("Churn overview")
    churned, stayed = df[df["Churned"] == 1], df[df["Churned"] == 0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers", f"{len(df):,}")
    k2.metric("Churn rate", f"{df['Churned'].mean():.1%}")
    k3.metric("Avg tenure: churned vs stayed", f"{churned['tenure'].mean():.0f} vs {stayed['tenure'].mean():.0f} months")
    k4.metric("Avg monthly charge: churned vs stayed",
              f"${churned['MonthlyCharges'].mean():.0f} vs ${stayed['MonthlyCharges'].mean():.0f}")

    segment_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity",
                    "PaperlessBilling", "SeniorCitizen", "Dependents"]
    segment = st.selectbox("Break down by", segment_cols)

    left, right = st.columns(2)
    with left:
        st.subheader(f"Churn rate by {segment}")
        rates = (df.groupby(segment)["Churned"].agg(["mean", "size"])
                   .sort_values("mean", ascending=False))
        fig, ax = plt.subplots(figsize=(7, 0.6 * len(rates) + 1.5))
        ax.barh(rates.index.astype(str), rates["mean"] * 100,
                color=[RED if r > df["Churned"].mean() else BLUE for r in rates["mean"]])
        ax.axvline(df["Churned"].mean() * 100, color="black", linestyle="--", linewidth=1)
        ax.invert_yaxis()
        for i, (r, n) in enumerate(zip(rates["mean"], rates["size"])):
            ax.text(r * 100, i, f" {r:.0%} (n={n:,})", va="center")
        ax.set_xlim(0, rates["mean"].max() * 130)
        ax.set_xlabel("Churn rate (%)  ·  dashed line = overall rate")
        fig.tight_layout()
        st.pyplot(fig)
    with right:
        st.subheader(f"How long customers stay, by {segment}")
        fig, ax = plt.subplots(figsize=(7, 4))
        rows = {}
        # same order as the bar chart: highest churn first, drawn in red
        for value, color in zip(rates.index, PALETTE):
            g = df[df[segment] == value]
            curve = kaplan_meier(g["tenure"], g["Churned"])
            plot = pd.concat([pd.DataFrame({"month": [0], "survival": [1.0]}),
                              curve[["month", "survival"]]])
            ax.step(plot["month"], plot["survival"] * 100, where="post", color=color,
                    linewidth=2, label=str(value))
            rows[str(value)] = {"Active after 12 months %": round(survival_at(curve, 12) * 100, 1),
                                "Active after 36 months %": round(survival_at(curve, 36) * 100, 1)}
        ax.set_ylim(0, 102)
        ax.set_xlabel("Months since joining")
        ax.set_ylabel("Still active (%)")
        ax.legend(fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        st.dataframe(pd.DataFrame(rows).T)
        st.caption("Kaplan–Meier estimate: customers who are still active are treated as censored.")


# ---------- page 2: customer risk lookup ------------------------------------------------

elif page == "Customer risk lookup":
    st.title("Customer risk lookup")
    st.markdown("Pick an active customer to see their churn risk, the reasons behind it, and how "
                "a contract change would affect it.")
    ranked = active.sort_values("churn_probability", ascending=False)
    labels = [f"{cid}  ·  {p:.0%} risk" for cid, p in zip(ranked["customerID"], ranked["churn_probability"])]
    choice = st.selectbox("Customer (sorted from highest risk)", labels)
    customer = ranked.iloc[labels.index(choice)]
    row = features(ranked.iloc[[labels.index(choice)]])

    p = float(customer["churn_probability"])
    band = "High" if p >= 0.5 else "Medium" if p >= breakeven_probability() else "Low"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Churn probability", f"{p:.0%}")
    k2.metric("Risk band", band)
    k3.metric("Tenure", f"{customer['tenure']} month" + ("" if customer["tenure"] == 1 else "s"))
    k4.metric("Monthly charge", f"${customer['MonthlyCharges']:.2f}")

    left, right = st.columns(2)
    with left:
        st.subheader("What drives this customer's risk")
        contrib = column_contributions(final_model, row).iloc[0].sort_values()
        contrib = pd.concat([contrib.head(4), contrib.tail(5)]).drop_duplicates()
        fig, ax = plt.subplots(figsize=(7, 4))
        labels_ = [f"{c} = {row.iloc[0][c]}" for c in contrib.index]
        ax.barh(labels_, contrib.values, color=[RED if v > 0 else BLUE for v in contrib.values])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Effect on churn log-odds vs the average customer (red raises risk)")
        fig.tight_layout()
        st.pyplot(fig)
    with right:
        st.subheader("What-if: change the contract")
        rows = []
        for contract in ["Month-to-month", "One year", "Two year"]:
            alt = row.copy()
            alt["Contract"] = contract
            rows.append({"Contract": contract,
                         "Churn probability %": round(final_model.predict_proba(alt)[0, 1] * 100, 1)})
        what_if = pd.DataFrame(rows).set_index("Contract")
        st.dataframe(what_if.style.format("{:.0f}%"))
        current = customer["Contract"]
        best = what_if["Churn probability %"].idxmin()
        if best != current:
            st.success(f"Moving from **{current}** to **{best}** would lower this customer's estimated "
                       f"churn risk from {p:.0%} to {what_if.loc[best].iloc[0]:.0f}%.")
        else:
            st.info("This customer is already on the lowest-risk contract.")
        st.caption("The model shows association, not proven cause: a contract change is a reasonable "
                   "offer to test, not a guaranteed outcome.")

    with st.expander("Full customer profile"):
        st.dataframe(customer.drop(labels=["Churn", "Churned"], errors="ignore").astype(str).to_frame("Value"))


# ---------- page 3: campaign planner ---------------------------------------------------

else:
    st.title("Retention campaign planner")
    st.markdown("Set the campaign economics. The dashboard picks who to target (customers whose "
                "churn probability is above the break-even point) and estimates what it is worth.")
    c1, c2, c3 = st.columns(3)
    offer = c1.slider("Offer cost (months of the customer's charge)", 0.25, 3.0, 0.75, step=0.25)
    success = c2.slider("Success rate (share of churners the offer keeps, %)", 5, 80, 30, step=5)
    value = c3.slider("Value of a saved customer (months of revenue)", 3, 36, 12, step=3)
    a = Assumptions(offer_months=offer, success_rate=success / 100, value_months=value)
    t = breakeven_probability(a)

    targeted = active[active["churn_probability"] >= t]
    exp_value = expected_value(targeted["churn_probability"], targeted["MonthlyCharges"], a).sum()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Break-even churn probability", f"{min(t, 1):.0%}")
    k2.metric("Active customers to target", f"{len(targeted):,} of {len(active):,}")
    k3.metric("Expected campaign value", f"${exp_value:,.0f}")
    k4.metric("Offer budget", f"${(a.offer_months * targeted['MonthlyCharges']).sum():,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Check on held-out customers")
        prob_test = eval_model.predict_proba(X_test)[:, 1]
        charges = X_test["MonthlyCharges"]
        strategies = {"Target by model": prob_test >= t,
                      "Target everyone": np.ones(len(y_test), bool),
                      "Target top 20% by risk": prob_test >= np.quantile(prob_test, 0.8)}
        realised = pd.DataFrame({name: {"Targeted": int(m.sum()),
                                        "Net value ($)": round(campaign_value(y_test, charges, m, a))}
                                 for name, m in strategies.items()}).T
        st.dataframe(realised.style.format({"Targeted": "{:,}", "Net value ($)": "${:,.0f}"}))
        st.caption(f"Realised value on {len(y_test):,} test customers the model never saw in training, "
                   "using their actual churn outcomes.")
    with right:
        st.subheader("Value by targeting threshold (test set)")
        curve = threshold_curve(y_test, prob_test, charges, a)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(curve["threshold"], curve["net value"] / 1000, color=BLUE, linewidth=2.5)
        ax.axvline(min(t, 1), color=RED, linestyle="--", label=f"Break-even rule (p = {min(t, 1):.2f})")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Target customers with churn probability above...")
        ax.set_ylabel("Net value ($ thousands)")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Target list")
    targets = target_list(final_model, df[df["Churned"] == 0], a)
    st.dataframe(targets.head(200).style.format({"churn_probability": "{:.0%}",
                                                 "monthly_charges": "${:.2f}",
                                                 "expected_value_of_offer": "${:.2f}"}),
                 hide_index=True)
    st.download_button("Download full target list (CSV)", targets.to_csv(index=False).encode(),
                       file_name="retention_targets.csv", mime="text/csv")
