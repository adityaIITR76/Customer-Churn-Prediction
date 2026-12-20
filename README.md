# Customer Churn Prediction

Predicting which telecom customers are likely to leave, and what makes them leave. The project explores the IBM Telco Customer Churn dataset, handles missing values and class imbalance, and compares several classifiers.

![Churn distribution]([images/01_churn_distribution.png](https://github.com/adityaIITR76/Customer-Churn-Prediction/blob/main/01_churn_distribution.png))

## Key findings

- **26.5% of customers churned** (1,869 of 7,043). The classes are imbalanced, so accuracy alone is a misleading metric.
- **Contract type is the strongest signal.** Month-to-month customers churn at 42.7%, versus 11.3% on one-year and 2.8% on two-year contracts.
- **Newer customers leave most.** Churn is about 54% in the first six months and falls to about 8% after five years.
- **Electronic check payers churn most** (45.3%), compared with 15–19% for the other payment methods.
- **Fiber optic customers churn at 41.9%** versus 19.0% on DSL. Customers without online security or tech support churn at about 42%, compared with about 15% for those who have them.
- **Paperless billing customers churn at twice the rate** (33.6% vs 16.3%).

## Dataset

The [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset has 7,043 customers and 21 columns, covering demographics, account information, services subscribed, and billing.

- **Target:** `Churn` (Yes / No)
- **Missing values:** `TotalCharges` is blank for 11 customers who have a tenure of 0. These are filled with the column mean (≈ 2,283.30).

Place the CSV in `data/` before running the notebook or script.

## Method

1. **Cleaning:** convert `TotalCharges` to numeric, impute missing values, and map `SeniorCitizen` to Yes / No for readability.
2. **Exploratory analysis:** churn rates by contract, payment method, services, tenure, and charges.
3. **Encoding and scaling:** label-encode categorical columns and standardise `tenure`, `MonthlyCharges`, and `TotalCharges`. `StreamingTV` is dropped because it is highly correlated with `StreamingMovies`.
4. **Split:** 70% train / 30% test, stratified on `Churn`.
5. **Imbalance handling:** random undersampling and SMOTE-NC, each swept over several minority/majority ratios.
6. **Models:** K-Nearest Neighbours (Manhattan distance, k tuned from 1 to 50), Support Vector Classifier, and a shallow Decision Tree.

## Results

All scores are on the 30% held-out test set.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN (k=44) | 0.792 | 0.610 | 0.599 | 0.604 |
| SVC (baseline) | **0.795** | **0.649** | 0.494 | 0.561 |
| SVC + undersampling (1:1) | 0.721 | 0.485 | **0.815** | **0.608** |
| Decision tree (depth 2) | 0.723 | 0.486 | 0.731 | 0.584 |

![Model comparison](images/07_model_comparison.png)

The baseline SVC has the highest accuracy but misses half of the churners (recall 0.49). Undersampling trades accuracy for recall, catching 81% of churners at the cost of more false alarms. For a retention campaign, where contacting a customer is cheap and losing one is expensive, recall is usually the more useful metric.

### Effect of resampling ratio

![Resampling sweeps](images/08_resampling_sweeps.png)

Raising the minority/majority ratio increases recall and lowers precision. The best F1 comes from undersampling at a 0.75 ratio (0.615), with SMOTE-NC at the same ratio close behind (0.611).

### What the simple tree learns

![Decision tree](images/09_decision_tree.png)

A depth-2 tree splits first on **contract type**, then on **online security** for month-to-month customers and **monthly charges** for the rest. It is easy to read and a useful sanity check for the more complex models.

## Repository structure

```
.
├── CustomerChurn.ipynb   # full analysis notebook
├── data/                 # place the Telco CSV here (not committed)
├── images/               # charts used in this README
├── scripts/
│   └── make_charts.py    # regenerates every chart in images/
└── README.md
