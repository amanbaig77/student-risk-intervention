from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed_students.csv"
REPORT_DIR = BASE_DIR / "reports"


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

sns.set_theme(style="whitegrid")

NUMERIC_FEATURES = [
    "attendance",
    "assignment_avg",
    "quiz_avg",
    "internal_marks",
    "previous_cgpa",
    "previous_semester_marks",
    "study_hours",
    "class_participation",
    "late_submissions",
    "backlogs",
    "subjects_failed",
    "recent_test_score",
    "performance_trend",
]


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("=" * 70)
    print("DATASET LOADED")
    print("=" * 70)
    print(f"Shape: {df.shape}")

    return df


# ---------------------------------------------------------
# Basic report
# ---------------------------------------------------------

def basic_report(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("BASIC DATA REPORT")
    print("=" * 70)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nDuplicate student IDs:")
    print(df["student_id"].duplicated().sum())


# ---------------------------------------------------------
# Statistical summary
# ---------------------------------------------------------

def statistical_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("STATISTICAL SUMMARY")
    print("=" * 70)

    summary = df[NUMERIC_FEATURES].describe().T

    summary["median"] = df[NUMERIC_FEATURES].median()

    print(summary.round(2))


# ---------------------------------------------------------
# Target distribution
# ---------------------------------------------------------

def target_analysis(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("TARGET ANALYSIS")
    print("=" * 70)

    counts = df["at_risk"].value_counts().sort_index()

    percentages = (
        df["at_risk"]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
    )

    target_report = pd.DataFrame({
        "count": counts,
        "percentage": percentages.round(2),
    })

    print(target_report)

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="at_risk"
    )

    plt.title("Student Risk Distribution")
    plt.xlabel("At Risk (0 = No, 1 = Yes)")
    plt.ylabel("Number of Students")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "risk_distribution.png",
        dpi=150
    )

    plt.show()
    plt.close()


# ---------------------------------------------------------
# Distribution plots
# ---------------------------------------------------------

def plot_distributions(df: pd.DataFrame) -> None:

    for feature in NUMERIC_FEATURES:

        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=feature,
            kde=True
        )

        plt.title(
            f"Distribution of {feature}"
        )

        plt.xlabel(feature)
        plt.ylabel("Number of Students")

        plt.tight_layout()

        filename = (
            f"distribution_{feature}.png"
        )

        plt.savefig(
            REPORT_DIR / filename,
            dpi=150
        )

        plt.show()
        plt.close()


# ---------------------------------------------------------
# Box plots
# ---------------------------------------------------------

def plot_boxplots(df: pd.DataFrame) -> None:

    for feature in NUMERIC_FEATURES:

        plt.figure(figsize=(8, 4))

        sns.boxplot(
            x=df[feature]
        )

        plt.title(
            f"Box Plot - {feature}"
        )

        plt.xlabel(feature)

        plt.tight_layout()

        filename = (
            f"boxplot_{feature}.png"
        )

        plt.savefig(
            REPORT_DIR / filename,
            dpi=150
        )

        plt.show()
        plt.close()


# ---------------------------------------------------------
# IQR outlier analysis
# ---------------------------------------------------------

def calculate_iqr_outliers(
    df: pd.DataFrame
) -> pd.DataFrame:

    results = []

    for feature in NUMERIC_FEATURES:

        q1 = df[feature].quantile(0.25)
        q3 = df[feature].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[
            (df[feature] < lower_bound)
            | (df[feature] > upper_bound)
        ]

        outlier_count = len(outliers)

        outlier_percentage = (
            outlier_count / len(df)
        ) * 100

        results.append({
            "feature": feature,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": outlier_count,
            "outlier_percentage": outlier_percentage,
        })

    result_df = pd.DataFrame(results)

    return result_df


def outlier_analysis(df: pd.DataFrame) -> None:

    print("\n" + "=" * 70)
    print("OUTLIER ANALYSIS - IQR METHOD")
    print("=" * 70)

    results = calculate_iqr_outliers(df)

    print(
        results.round(2).to_string(index=False)
    )

    results.to_csv(
        REPORT_DIR / "outlier_report.csv",
        index=False
    )


# ---------------------------------------------------------
# Correlation analysis
# ---------------------------------------------------------

def correlation_analysis(df: pd.DataFrame) -> None:

    print("\n" + "=" * 70)
    print("CORRELATION WITH TARGET")
    print("=" * 70)

    correlations = (
        df[NUMERIC_FEATURES + ["at_risk"]]
        .corr()["at_risk"]
        .drop("at_risk")
        .sort_values(
            key=lambda x: x.abs(),
            ascending=False
        )
    )

    print(
        correlations.round(3)
    )

    plt.figure(figsize=(12, 9))

    correlation_matrix = (
        df[NUMERIC_FEATURES + ["at_risk"]]
        .corr()
    )

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title(
        "Feature Correlation Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "correlation_matrix.png",
        dpi=150
    )

    plt.show()
    plt.close()


# ---------------------------------------------------------
# Risk vs important features
# ---------------------------------------------------------

def risk_relationship_analysis(
    df: pd.DataFrame
) -> None:

    important_features = [
        "attendance",
        "previous_cgpa",
        "quiz_avg",
        "internal_marks",
        "performance_trend",
        "backlogs",
    ]

    for feature in important_features:

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x="at_risk",
            y=feature
        )

        plt.title(
            f"{feature} vs Student Risk"
        )

        plt.xlabel(
            "At Risk (0 = No, 1 = Yes)"
        )

        plt.ylabel(feature)

        plt.tight_layout()

        filename = (
            f"risk_vs_{feature}.png"
        )

        plt.savefig(
            REPORT_DIR / filename,
            dpi=150
        )

        plt.show()
        plt.close()


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    basic_report(df)

    statistical_summary(df)

    target_analysis(df)

    outlier_analysis(df)

    correlation_analysis(df)

    risk_relationship_analysis(df)

    print("\n" + "=" * 70)
    print("EDA COMPLETED")
    print("=" * 70)

    print(
        f"\nReports saved in: {REPORT_DIR}"
    )


if __name__ == "__main__":
    main()