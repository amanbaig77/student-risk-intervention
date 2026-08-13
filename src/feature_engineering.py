from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "processed_students.csv"
OUTPUT_PATH = BASE_DIR / "data" / "model_dataset.csv"


# ---------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived academic and behavioral features.

    Important:
    All engineered features use information available from
    the student's existing academic history.
    """

    df = df.copy()

    # -----------------------------------------------------
    # 1. Average assessment performance
    # -----------------------------------------------------

    df["assessment_average"] = (
        df[
            [
                "assignment_avg",
                "quiz_avg",
                "internal_marks",
                "recent_test_score",
            ]
        ].mean(axis=1)
    )

    # -----------------------------------------------------
    # 2. Performance change
    # -----------------------------------------------------

    df["performance_change"] = (
        df["recent_test_score"]
        - (
            df["recent_test_score"]
            - df["performance_trend"]
        )
    )

    # The above simplifies to performance_trend,
    # but keeping the explicit calculation demonstrates
    # how the feature is conceptually derived.

    df["performance_change"] = (
        df["performance_trend"]
    )

    # -----------------------------------------------------
    # 3. Attendance gap
    # -----------------------------------------------------

    # 75% is used as a reference attendance level.
    attendance_target = 75

    df["attendance_gap"] = (
        df["attendance"] - attendance_target
    )

    # -----------------------------------------------------
    # 4. Academic strength
    # -----------------------------------------------------

    # Normalize CGPA to a 0-100 style scale.
    cgpa_percentage = (
        df["previous_cgpa"] / 10
    ) * 100

    df["academic_strength"] = (
        df[
            [
                "previous_semester_marks",
                "assessment_average",
            ]
        ].mean(axis=1) * 0.7
        + cgpa_percentage * 0.3
    )

    # -----------------------------------------------------
    # 5. Submission consistency
    # -----------------------------------------------------

    # Higher late submissions = lower consistency.
    df["submission_consistency"] = (
        1 / (1 + df["late_submissions"])
    )

    # -----------------------------------------------------
    # 6. Backlog burden
    # -----------------------------------------------------

    df["backlog_burden"] = (
        df["backlogs"] * 0.6
        + df["subjects_failed"] * 0.4
    )

    # -----------------------------------------------------
    # 7. Recent performance index
    # -----------------------------------------------------

    # A weighted combination where recent performance
    # receives greater importance.
    df["recent_performance_index"] = (
        df["recent_test_score"] * 0.7
        + df["performance_trend"] * 0.3
    )

    # -----------------------------------------------------
    # 8. Engagement score
    # -----------------------------------------------------

    # Study hours are converted into a 0-100 approximate
    # scale using 8 hours/day as the reference maximum.
    study_score = (
        df["study_hours"] / 8 * 100
    ).clip(0, 100)

    df["engagement_score"] = (
        df["attendance"] * 0.4
        + df["class_participation"] * 0.4
        + study_score * 0.2
    )

    return df


# ---------------------------------------------------------
# Validate engineered features
# ---------------------------------------------------------

def validate_features(df: pd.DataFrame) -> None:
    """Validate engineered dataset."""

    engineered_features = [
        "assessment_average",
        "performance_change",
        "attendance_gap",
        "academic_strength",
        "submission_consistency",
        "backlog_burden",
        "recent_performance_index",
        "engagement_score",
    ]

    missing = [
        feature
        for feature in engineered_features
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing engineered features: {missing}"
        )

    if df[engineered_features].isnull().any().any():
        raise ValueError(
            "Engineered features contain missing values."
        )

    print("Feature validation: PASSED")


# ---------------------------------------------------------
# Save dataset
# ---------------------------------------------------------

def save_dataset(
    df: pd.DataFrame,
    path: Path
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        path,
        index=False
    )

    print(
        f"Model dataset saved to: {path}"
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    print("=" * 70)
    print("FEATURE ENGINEERING")
    print("=" * 70)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    print(
        f"Input shape: {df.shape}"
    )

    df = create_features(df)

    validate_features(df)

    save_dataset(
        df,
        OUTPUT_PATH
    )

    print(
        f"Output shape: {df.shape}"
    )

    print("\nNew engineered features:")

    print(
        [
            "assessment_average",
            "performance_change",
            "attendance_gap",
            "academic_strength",
            "submission_consistency",
            "backlog_burden",
            "recent_performance_index",
            "engagement_score",
        ]
    )

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()