"""
Customer Retention & Revenue Insights

Small Zerve-ready data workflow for the HackerEarth Data Analyst/Data Scientist
assignment. The project uses the IBM Telco Customer Churn dataset to clean
real-world customer data, analyze churn and revenue patterns, and build a
simple churn-risk model.
"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd


DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def load_and_clean():
    df = pd.read_csv(DATA_URL)
    df.columns = [c.strip() for c in df.columns]
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    df["MonthlyRevenueAtRisk"] = df["MonthlyCharges"] * df["ChurnFlag"]
    df["TenureBand"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6", "7-12", "13-24", "25-48", "49-72"],
    )
    df["ContractType"] = df["Contract"].str.replace(" contract", "", regex=False)
    median_total = df["TotalCharges"].median()
    df["TotalCharges"] = df["TotalCharges"].fillna(median_total)
    return df


def sql_style_analysis(df):
    contract_summary = (
        df.groupby("ContractType")
        .agg(
            customers=("customerID", "count"),
            churn_rate=("ChurnFlag", "mean"),
            avg_monthly_charge=("MonthlyCharges", "mean"),
            monthly_revenue_at_risk=("MonthlyRevenueAtRisk", "sum"),
        )
        .sort_values("monthly_revenue_at_risk", ascending=False)
    )
    contract_summary["churn_rate"] = (contract_summary["churn_rate"] * 100).round(1)
    contract_summary["avg_monthly_charge"] = contract_summary["avg_monthly_charge"].round(2)
    contract_summary["monthly_revenue_at_risk"] = contract_summary["monthly_revenue_at_risk"].round(0)

    segment_summary = (
        df.groupby(["ContractType", "TenureBand"], observed=True)
        .agg(
            customers=("customerID", "count"),
            churn_rate=("ChurnFlag", "mean"),
            avg_monthly_charge=("MonthlyCharges", "mean"),
        )
        .reset_index()
    )
    segment_summary["churn_rate"] = (segment_summary["churn_rate"] * 100).round(1)
    segment_summary["avg_monthly_charge"] = segment_summary["avg_monthly_charge"].round(2)
    segment_summary = segment_summary.sort_values(["churn_rate", "customers"], ascending=[False, False])
    return contract_summary, segment_summary


def build_model(df):
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except Exception as exc:
        return None, f"Model skipped because sklearn is unavailable: {exc}"

    feature_cols = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "OnlineSecurity",
        "TechSupport",
        "PaperlessBilling",
    ]
    X = df[feature_cols]
    y = df["ChurnFlag"]
    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_features = [c for c in feature_cols if c not in numeric_features]

    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)

    scored = X_test.copy()
    scored["actual_churn"] = y_test.values
    scored["predicted_churn_risk"] = proba
    scored["monthly_revenue"] = df.loc[X_test.index, "MonthlyCharges"].values
    top_risk = (
        scored.sort_values("predicted_churn_risk", ascending=False)
        .head(10)[["tenure", "MonthlyCharges", "Contract", "InternetService", "PaymentMethod", "predicted_churn_risk"]]
    )
    return {"auc": auc, "top_risk": top_risk}, None


def make_visuals(df, contract_summary):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        return f"Visuals skipped because matplotlib is unavailable: {exc}"

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    contract_summary["churn_rate"].sort_values().plot(kind="barh", ax=axes[0], color="#4C78A8")
    axes[0].set_title("Churn rate by contract type")
    axes[0].set_xlabel("Churn rate (%)")
    axes[0].set_ylabel("")

    monthly_risk = (
        df.groupby(["ContractType", "TenureBand"], observed=True)["MonthlyRevenueAtRisk"]
        .sum()
        .reset_index()
        .sort_values("MonthlyRevenueAtRisk", ascending=False)
        .head(8)
    )
    monthly_risk["segment"] = monthly_risk["ContractType"].astype(str) + " / " + monthly_risk["TenureBand"].astype(str)
    axes[1].barh(monthly_risk["segment"], monthly_risk["MonthlyRevenueAtRisk"], color="#F58518")
    axes[1].invert_yaxis()
    axes[1].set_title("Top monthly revenue-at-risk segments")
    axes[1].set_xlabel("Monthly revenue at risk ($)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.show()
    return None


def main():
    df = load_and_clean()
    contract_summary, segment_summary = sql_style_analysis(df)
    print("Dataset:", df.shape[0], "customers x", df.shape[1], "columns")
    print("Overall churn rate:", f"{df['ChurnFlag'].mean() * 100:.1f}%")
    print("Total monthly revenue at risk:", f"${df['MonthlyRevenueAtRisk'].sum():,.0f}")

    print("\nContract-level retention and revenue risk")
    display(contract_summary) if "display" in globals() else print(contract_summary)

    print("\nHighest-risk customer segments")
    display(segment_summary.head(10)) if "display" in globals() else print(segment_summary.head(10))

    model_result, model_error = build_model(df)
    if model_error:
        print("\n", model_error)
    else:
        print("\nChurn model ROC-AUC:", f"{model_result['auc']:.3f}")
        print("Top predicted churn-risk customers in the holdout set")
        display(model_result["top_risk"]) if "display" in globals() else print(model_result["top_risk"])

    visual_error = make_visuals(df, contract_summary)
    if visual_error:
        print("\n", visual_error)

    print(
        "\nFinal insight: Month-to-month customers are the core retention opportunity. "
        "They combine the highest churn rate with the largest monthly revenue at risk, "
        "especially in early-tenure segments. A practical next action is to target these "
        "customers with onboarding support, security/tech-support bundles, and annual-plan "
        "conversion offers before they reach the 6-12 month window."
    )


main()
