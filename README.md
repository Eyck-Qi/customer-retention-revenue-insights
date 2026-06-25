# Customer Retention & Revenue Insights

Portfolio data project built in Zerve for a Data Analyst / Data Scientist assignment.

This project analyzes customer churn and monthly recurring revenue risk using the public IBM Telco Customer Churn dataset. The goal is to move from raw customer records to a practical retention recommendation: identify which customer segments create the largest churn and revenue risk, then recommend targeted actions.

## Project Links

- Zerve notebook: https://app.zerve.ai/notebook/11990d12-011c-4693-a9dd-cd2acb7fab6f?left_sidebar=collapsed
- Data source: https://github.com/IBM/telco-customer-churn-on-icp4d

## Business Question

Which customer segments drive the highest churn rate, and how much monthly recurring revenue is at risk if those customers leave?

## Dataset

The analysis uses the IBM Telco Customer Churn dataset, which contains 7,043 customer records and features such as:

- Customer tenure
- Contract type
- Monthly charges and total charges
- Internet service type
- Online security and tech support add-ons
- Payment method
- Churn status

This dataset is relevant because it supports both business analytics and data science work: customer segmentation, revenue-risk analysis, visualization, and churn-risk modeling.

## Workflow

The Zerve project is organized into a clean multi-step workflow:

1. Load and clean the customer dataset.
2. Convert `TotalCharges` to numeric values and impute missing records.
3. Engineer analysis features, including `ChurnFlag`, `TenureBand`, `ContractType`, and `MonthlyRevenueAtRisk`.
4. Create SQL-style grouped summaries by contract type and contract-tenure segment.
5. Build a logistic regression churn-risk model.
6. Evaluate the model with ROC-AUC and a classification report.
7. Create visualizations for churn rate and revenue-at-risk segments.
8. Summarize findings into a retention playbook.

## Key Results

- Overall churn rate: 26.5%.
- Total monthly recurring revenue: about $456K.
- Monthly revenue at risk: about $139K, or 30.5% of total MRR.
- Month-to-month customers account for 86.9% of monthly revenue at risk.
- The highest-risk segment is month-to-month customers in their first 0-6 months, with a 55.2% churn rate and about $49.7K monthly revenue at risk.
- The churn-risk model achieved a holdout ROC-AUC of 0.843.

## Recommendation

The primary retention opportunity is early-tenure month-to-month customers. A practical retention plan should focus on:

- Structured onboarding during the first 30/60/90 days.
- Security or tech-support bundles for high-risk customers.
- Annual-plan conversion offers before customers enter the 6-12 month tenure window.
- Loyalty or upgrade offers for mid-tenure month-to-month customers.

## Caveats

This is a static snapshot dataset, so it does not support full time-to-event or survival analysis. In a production setting, support-ticket history, pricing changes, product usage, and competitor offer data would likely improve churn-risk modeling.

## Run Locally

```bash
pip install -r requirements.txt
python src/customer_retention_analysis.py
```

