from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "students.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed_students.csv"


# ---------------------------------------------------------
# Expected columns
# ---------------------------------------------------------

EXPECTED_COLUMNS = [
    "student_id",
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
    "at_risk",
]


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    """Load the raw student dataset."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}"
        )

    df = pd.read_csv(path)

    print(f"Loaded dataset: {path}")
    print(f"Initial shape: {df.shape}")

    return df


# ---------------------------------------------------------
# Validate columns
# ---------------------------------------------------------

def validate_columns(df: pd.DataFrame) -> None:
    """Check whether the dataset contains the expected columns."""

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    print("Column validation: PASSED")


# ---------------------------------------------------------
# Clean column names
# ---------------------------------------------------------

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names."""

    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    return df


# ---------------------------------------------------------
# Convert numerical columns
# ---------------------------------------------------------

def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert expected numerical columns to numeric values."""

    df = df.copy()

    numeric_columns = [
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
        "at_risk",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    return df


# ---------------------------------------------------------
# Handle missing values
# ---------------------------------------------------------

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values.

    Numerical academic features use median imputation.
    Student IDs are removed if missing.
    """

    df = df.copy()

    # Remove rows without a student ID
    df = df.dropna(subset=["student_id"])

    numeric_features = [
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

    for column in numeric_features:
        df[column] = df[column].fillna(
            df[column].median()
        )

    # Target should never be missing
    df = df.dropna(subset=["at_risk"])

    return df


# ---------------------------------------------------------
# Remove duplicates
# ---------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate student records."""

    df = df.copy()

    before = len(df)

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    # A student should have only one record
    df = df.drop_duplicates(
        subset=["student_id"],
        keep="first"
    )

    after = len(df)

    print(
        f"Removed duplicate rows: {before - after}"
    )

    return df


# ---------------------------------------------------------
# Handle invalid values
# ---------------------------------------------------------

def handle_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clip values to realistic ranges."""

    df = df.copy()

    # Percentage-based features
    percentage_columns = [
        "attendance",
        "assignment_avg",
        "quiz_avg",
        "internal_marks",
        "previous_semester_marks",
        "class_participation",
        "recent_test_score",
    ]

    for column in percentage_columns:
        df[column] = df[column].clip(0, 100)

    # CGPA
    df["previous_cgpa"] = df["previous_cgpa"].clip(
        0,
        10
    )

    # Study hours per day
    df["study_hours"] = df["study_hours"].clip(
        0,
        24
    )

    # Count-based features cannot be negative
    count_columns = [
        "late_submissions",
        "backlogs",
        "subjects_failed",
    ]

    for column in count_columns:
        df[column] = df[column].clip(
            lower=0
        )

    # Binary target
    df["at_risk"] = df["at_risk"].clip(
        0,
        1
    ).round().astype(int)

    return df


# ---------------------------------------------------------
# Final validation
# ---------------------------------------------------------

def validate_clean_data(df: pd.DataFrame) -> None:
    """Perform final validation checks."""

    if df.empty:
        raise ValueError(
            "Dataset is empty after preprocessing."
        )

    if df["student_id"].duplicated().any():
        raise ValueError(
            "Duplicate student IDs remain."
        )

    if df["at_risk"].isna().any():
        raise ValueError(
            "Target contains missing values."
        )

    if not df["at_risk"].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    if df.isnull().sum().sum() > 0:
        raise ValueError(
            "Missing values remain after preprocessing."
        )

    print("Final validation: PASSED")


# ---------------------------------------------------------
# Save processed data
# ---------------------------------------------------------

def save_data(
    df: pd.DataFrame,
    path: Path
) -> None:
    """Save the processed dataset."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        path,
        index=False
    )

    print(f"Processed dataset saved to: {path}")


# ---------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------

def main() -> None:

    print("=" * 60)
    print("STUDENT RISK DATA PREPROCESSING")
    print("=" * 60)

    # 1. Load
    df = load_data(
        RAW_DATA_PATH
    )

    # 2. Clean column names
    df = clean_column_names(df)

    # 3. Validate columns
    validate_columns(df)

    # 4. Convert numerical columns
    df = convert_numeric_columns(df)

    # 5. Handle missing values
    df = handle_missing_values(df)

    # 6. Remove duplicates
    df = remove_duplicates(df)

    # 7. Handle invalid values
    df = handle_invalid_values(df)

    # 8. Final validation
    validate_clean_data(df)

    # 9. Save
    save_data(
        df,
        PROCESSED_DATA_PATH
    )

    print("\nFinal shape:", df.shape)

    print("\nTarget distribution:")
    print(
        df["at_risk"].value_counts()
    )

    print("\nMissing values:")
    print(
        df.isnull().sum().sum()
    )

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()