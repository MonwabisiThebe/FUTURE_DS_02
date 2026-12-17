# Customer Retention & Churn Analysis

Analysis of 7,043 telecom customers to find out who leaves, why, and who is most at risk, plus a churn prediction model that ranks customers by risk so a retention team knows where to act first.

**Headline finding:** 26.5% of customers churned. A logistic regression model ranks churn risk with a ROC-AUC of 0.84. The 20% of customers it rates riskiest churn at 66% and contain half of all churners.

![Churn rate by customer segment](figures/churn_rates_by_segment.png)

## Key findings

| Segment | Churn rate |
| --- | --- |
| All customers | 26.5% (1,869 of 7,043) |
| Month-to-month vs two-year contract | 43% vs 3% |
| First year (0–12 months) vs 49–72 months | 47% vs 10% |
| Fibre optic vs DSL | 42% vs 19% |
| Electronic cheque vs automatic card payment | 45% vs 15% |
| No tech support vs tech support | 42% vs 15% |

Churned customers stayed 18 months on average (vs 38 for those who stayed) and paid more per month ($74 vs $61).

## Churn prediction model

| Model | Test ROC-AUC | 5-fold CV ROC-AUC |
| --- | --- | --- |
| Logistic regression (class-weighted) | 0.842 | 0.845 ± 0.013 |
| Gradient boosting | 0.844 | 0.846 ± 0.011 |

- Both models perform about the same, so **logistic regression was chosen** because it is simpler and easier to explain.
- At a 0.5 threshold it catches **78% of churners** (recall), with precision of 0.51.
- Permutation importance shows the main drivers are **tenure, internet service, contract type and monthly charges**.
- **Targeting:** the top 20% of customers by predicted risk churn at 66% and contain 50% of all churners in the test set.

| ROC curve | Churn drivers |
| --- | --- |
| ![ROC curve](figures/roc_curve.png) | ![Churn drivers](figures/churn_drivers.png) |

## Recommendations

1. **Move month-to-month customers onto contracts** with discounts or perks; two-year customers churn at only 3%.
2. **Invest in the first year:** improve onboarding, since nearly half of first-year customers leave.
3. **Investigate fibre optic quality and pricing:** fibre churn is more than double DSL's.
4. **Push automatic payments** over electronic cheques.
5. **Bundle tech support** into high-risk plans.
6. **Score customers monthly** and target the riskiest 20% with retention offers.

## Method

1. **Cleaning:** the 11 blank `TotalCharges` values all belong to customers with 0 months of tenure, so they were set to 0 instead of being dropped.
2. **Segment analysis:** churn *rates* by contract, tenure, internet service, payment method, tech support and billing. Rates are used rather than counts, which mislead when groups differ in size.
3. **Modelling:** stratified 80/20 train/test split; logistic regression (scaled numeric features, one-hot categoricals, balanced class weights) compared with gradient boosting; evaluated with test ROC-AUC and 5-fold cross-validation.
4. **Interpretation:** permutation importance on the test set and churn rate by risk decile.

## Repository structure

```
FUTURE_DS_02/
├── TASK2.ipynb                                   # full analysis and models (runs top to bottom)
├── data/WA_Fn-UseC_-Telco-Customer-Churn.csv     # IBM Telco Customer Churn dataset
├── figures/                                      # charts saved by the notebook
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook TASK2.ipynb
```

## Limitations

- The data is a single snapshot, so the model identifies who *has* churned rather than forecasting churn over time.
- Findings are associations, not causes.
- The 0.5 threshold is a default; in practice it should be set from the cost of a retention offer versus a lost customer.

## Tools

Python, Pandas, scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Author

**Monwabisi Thebe** · Data Science & Analytics Intern, Future Interns (April–May 2026)
[GitHub](https://github.com/MonwabisiThebe) · [LinkedIn](https://www.linkedin.com/in/monwabisi-thebe)
