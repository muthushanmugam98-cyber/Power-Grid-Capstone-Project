"""
PowerGrid Utilities Corporation - Grid Failure Prediction Pipeline
Domain 7 Capstone Project | Prof. Babji Srinivasan (IITM - JARO Batch 02)
Author: Muthu Shanmugam L (Group 19)

Usage:
    python src/powergrid_pipeline.py --data data/PowerGrid_Utility_Intelligence.csv
"""

import argparse
import os
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def resolve_data_path(csv_path: str) -> str:
    if os.path.exists(csv_path):
        return csv_path
    for fallback in ["../data/PowerGrid_Utility_Intelligence.csv", "PowerGrid_Utility_Intelligence.csv"]:
        if os.path.exists(fallback):
            return fallback
    raise FileNotFoundError(
        f"Dataset not found at '{csv_path}'. Place PowerGrid_Utility_Intelligence.csv in data/ and retry."
    )


def load_and_clean_data(csv_path: str):
    """Load raw dataset, remove duplicates, fix casing, impute missing values, and drop legacy IDs."""
    path = resolve_data_path(csv_path)
    df = pd.read_csv(path)
    print(f"Loaded raw data: {df.shape[0]:,} rows x {df.shape[1]} columns")

    df = df.drop_duplicates().copy()
    df["asset_type"] = df["asset_type"].str.strip().str.title()

    for col in ["oil_quality_score", "inspection_score"]:
        df[col] = df[col].fillna(df[col].median())

    rev_cap = df["estimated_revenue_loss"].quantile(0.99)
    df["revenue_loss_capped"] = df["estimated_revenue_loss"].clip(upper=rev_cap)

    legacy_cols = [
        "asset_id", "legacy_asset_code", "grid_cluster_id",
        "monitoring_batch_id", "administrative_reference"
    ]
    df_model = df.drop(columns=legacy_cols)
    print(f"Cleaned data ready: {df_model.shape[0]:,} rows x {df_model.shape[1]} columns")
    return df, df_model


def select_significant_features(df_model: pd.DataFrame):
    """Use Welch's t-test and Pearson correlation to keep statistically significant operational drivers."""
    exclude = ["grid_failure_flag", "estimated_revenue_loss", "revenue_loss_capped", "regulatory_penalty_cost"]
    num_cols = [c for c in df_model.select_dtypes(include="number").columns if c not in exclude]

    selected = []
    for col in num_cols:
        g0 = df_model[df_model["grid_failure_flag"] == 0][col]
        g1 = df_model[df_model["grid_failure_flag"] == 1][col]
        _, p_val = stats.ttest_ind(g1, g0, equal_var=False)
        corr = abs(df_model[col].corr(df_model["grid_failure_flag"]))
        if p_val < 0.001 and corr >= 0.05:
            selected.append(col)

    print(f"Selected {len(selected)} significant risk features: {selected}")
    return selected


def train_and_evaluate(df: pd.DataFrame, df_model: pd.DataFrame, features: list, out_dir: str = "outputs"):
    """Train 3 beginner-friendly models, compare metrics, and rank high-risk assets by expected financial risk."""
    X = df_model[features]
    y = df_model["grid_failure_flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "Decision Tree (depth=6)": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42
        )
    }

    print("\n--- Model Comparison (20% Holdout Test Set) ---")
    best_model = None
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        print(
            f"{name:25s} | Acc={accuracy_score(y_test, preds):.4f} "
            f"| Prec={precision_score(y_test, preds):.4f} "
            f"| Rec={recall_score(y_test, preds):.4f} "
            f"| F1={f1_score(y_test, preds):.4f} "
            f"| AUC={roc_auc_score(y_test, probs):.4f}"
        )
        if name == "Gradient Boosting":
            best_model = model

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_auc = cross_val_score(best_model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"\nGradient Boosting 3-Fold CV ROC-AUC: {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})")

    test_probs = best_model.predict_proba(X_test)[:, 1]
    risk_df = df.loc[X_test.index, [
        "asset_id", "asset_type", "substation_region", "customers_served",
        "revenue_loss_capped", "regulatory_penalty_cost", "grid_failure_flag"
    ]].copy()
    risk_df["failure_probability"] = test_probs
    risk_df["total_financial_exposure"] = risk_df["revenue_loss_capped"] + risk_df["regulatory_penalty_cost"]
    risk_df["expected_financial_risk"] = test_probs * risk_df["total_financial_exposure"]
    risk_df["risk_tier"] = pd.cut(
        risk_df["failure_probability"],
        bins=[-0.01, 0.40, 0.70, 1.01],
        labels=["Low Risk (<40%)", "Medium Risk (40-70%)", "High Risk (>=70%)"]
    )

    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "top50_high_risk_assets.csv")
    top50 = risk_df.sort_values("expected_financial_risk", ascending=False).head(50)
    top50.to_csv(out_csv, index=False)
    print(f"Saved top 50 priority assets to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PowerGrid Failure Prediction Pipeline")
    parser.add_argument("--data", default="data/PowerGrid_Utility_Intelligence.csv", help="Path to raw CSV dataset")
    parser.add_argument("--out", default="outputs", help="Output directory")
    args = parser.parse_args()

    raw_df, cleaned_df = load_and_clean_data(args.data)
    sig_feats = select_significant_features(cleaned_df)
    train_and_evaluate(raw_df, cleaned_df, sig_feats, out_dir=args.out)
