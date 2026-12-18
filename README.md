# Customer Churn Prediction & Retention Strategy

An end-to-end churn project on 7,043 telecom customers (IBM Telco dataset). It goes from understanding churn to a calibrated, explainable model, and then to a **profit-based decision about which customers to target with retention offers**, ending in a ranked call list with reasons for each customer.

> Started as a churn analysis during my Future Interns Data Science & Analytics internship (April–May 2026) and extended afterwards into survival analysis, model selection, campaign economics and a tested Python package.

## Results at a glance

| Question | Result |
| --- | --- |
| How big is churn? | 26.5% of customers (1,869 of 7,043) |
| How long do customers stay? | Only **70%** of month-to-month customers are still active after 12 months; one- and two-year customers stay over **97%** after 24 months (Kaplan–Meier) |
| How well can churn be predicted? | Logistic regression, test **ROC-AUC 0.851**, PR-AUC 0.664, well calibrated (Brier 0.134); slightly better than gradient boosting |
| Who should get a retention offer? | Customers above the **break-even churn probability of 0.21** |
| What is model targeting worth? | **\$61.8k** net value on 1,761 test customers, against \$38.4k for offering everyone (+61%), and never worse in any of 9 stress-tested scenarios |
| Output | `reports/retention_targets.csv`: 1,724 active customers ranked by expected value, each with their top 3 reasons |

![Campaign value by threshold](reports/figures/campaign_value_curve.png)

## Interactive dashboard

`streamlit_app.py` puts the model in the hands of a retention team:

- **Churn overview:** churn rate and Kaplan–Meier survival curves broken down by contract, internet service, payment method, support and more.
- **Customer risk lookup:** pick any active customer to see their churn probability, what drives it, and a **what-if** showing how a contract change would move their risk.
- **Campaign planner:** set the offer cost, success rate and customer value with sliders. The dashboard recomputes the break-even probability, who to target, the expected value and the budget, checks the strategy on held-out customers, and lets you download the target list as a CSV.

```bash
streamlit run streamlit_app.py
```

## Approach

### 1. Churn analysis ([notebook 1](notebooks/01_churn_analysis.ipynb))
- Churn rates by contract, tenure, internet service, payment method, tech support and billing (rates, not counts).
- **Survival analysis:** Kaplan–Meier curves (implemented from scratch in `src/churn/survival.py`) handle customers who are still active properly, instead of just averaging their tenure.

![Survival by contract](reports/figures/survival_by_contract.png)

### 2. Churn model ([notebook 2](notebooks/02_churn_model.ipynb))
- 75/25 stratified split. Hyperparameters tuned with 5-fold cross-validation on the training set only; the test set is used once.
- **Logistic regression** on log(1 + tenure) and the categorical columns. The charge columns are left out because they duplicate the services chosen, and removing them *raised* CV ROC-AUC from 0.845 to 0.850 and made the coefficients readable.
- Compared with **gradient boosting** on every feature. Both are calibrated, and logistic regression is chosen as equally accurate and explainable.
- **Reason codes:** each customer's log-odds are split into per-column contributions relative to the average customer. A unit test checks that they add up exactly to the prediction.

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Brier score |
| --- | --- | --- | --- | --- |
| **Logistic regression** | 0.850 | **0.851** | **0.664** | **0.134** |
| Gradient boosting | 0.848 | 0.846 | 0.656 | 0.135 |

![Model evaluation](reports/figures/model_evaluation.png)

### 3. Retention strategy ([notebook 3](notebooks/03_retention_strategy.ipynb))
- **Assumptions**, all adjustable in `src/churn/economics.py`: an offer costs 0.75 × the monthly charge, it saves 30% of would-be churners, and a saved customer is worth 12 months of revenue.
- **Decision rule:** target when p × 0.30 × 12 > 0.75, i.e. **p > 0.21**. The theoretical threshold matches the best threshold found on the test set (0.19), which confirms that the probabilities are calibrated.
- **Stress test:** across success rates of 20–40% and customer values of 6–24 months, model targeting beats or matches targeting everyone in every case, and stays positive where blanket campaigns lose money.

## Recommendations

1. **Target by expected value:** offer retention to customers above the break-even probability, not a fixed "top X%".
2. **Lead with contract upgrades:** 89% of targeted customers are on month-to-month contracts.
3. **Run the first campaign as a randomised test** to measure the real offer success rate.
4. **Re-score customers monthly** with the pipeline.

## Repository structure

```
FUTURE_DS_02/
├── data/WA_Fn-UseC_-Telco-Customer-Churn.csv
├── src/churn/
│   ├── data.py          # loading and cleaning
│   ├── modeling.py      # model searches, evaluation, reason codes
│   ├── survival.py      # Kaplan–Meier from scratch
│   ├── economics.py     # campaign value, break-even probability
│   └── scoring.py       # ranked retention target list
├── notebooks/
│   ├── 01_churn_analysis.ipynb      # segments + survival (internship work, extended)
│   ├── 02_churn_model.ipynb
│   └── 03_retention_strategy.ipynb
├── streamlit_app.py                 # interactive dashboard
├── scripts/run_pipeline.py          # train, select, evaluate, size campaign, score customers
├── tests/                           # data, calibration, reason codes, economics, survival, dashboard
├── reports/                         # metrics.json, retention_targets.csv, figures
├── requirements.txt                 # runtime (also used by Streamlit Community Cloud)
└── requirements-dev.txt             # + pytest, jupyter
```

## How to run

```bash
pip install -r requirements-dev.txt
python -m pytest tests            # 11 tests (3 dashboard tests need Streamlit)
python scripts/run_pipeline.py    # writes reports/ and models/
streamlit run streamlit_app.py    # dashboard
jupyter notebook notebooks/       # run the notebooks in order
```

## Limitations

- The data is a single snapshot: the model learns who *has* churned, not who will churn next month. A production version would use monthly snapshots and validate forward in time.
- Offer cost, success rate and customer value are assumptions, which is why they are stress-tested. Real values should come from finance and a pilot campaign.
- The model finds associations, not causes.

## Tools

Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit · pytest · Jupyter

## Author

**Monwabisi Thebe** · BSc Computer Science & Mathematics, University of Fort Hare
[GitHub](https://github.com/MonwabisiThebe) · [LinkedIn](https://www.linkedin.com/in/monwabisi-thebe)
