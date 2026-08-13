from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# PROJECT PATH
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_PATH = BASE_DIR / "data" / "students.csv"


# =========================================================
# CONFIGURATION
# =========================================================

RANDOM_STATE = 42
N_STUDENTS = 5000

np.random.seed(RANDOM_STATE)


# =========================================================
# GENERATE DATA
# =========================================================

def generate_dataset():

    # -----------------------------------------------------
    # Student ID
    # -----------------------------------------------------

    student_id = [
        f"STU{10000 + i}"
        for i in range(N_STUDENTS)
    ]

    # -----------------------------------------------------
    # Academic features
    # -----------------------------------------------------

    attendance = np.clip(
        np.random.normal(75, 12, N_STUDENTS),
        40,
        100
    )

    assignment_avg = np.clip(
        np.random.normal(70, 15, N_STUDENTS),
        20,
        100
    )

    quiz_avg = np.clip(
        np.random.normal(68, 16, N_STUDENTS),
        15,
        100
    )

    internal_marks = np.clip(
        np.random.normal(68, 14, N_STUDENTS),
        20,
        100
    )

    previous_cgpa = np.clip(
        np.random.normal(7.0, 1.2, N_STUDENTS),
        4.0,
        10.0
    )

    previous_semester_marks = np.clip(
        np.random.normal(70, 14, N_STUDENTS),
        25,
        100
    )

    # -----------------------------------------------------
    # Engagement
    # -----------------------------------------------------

    study_hours = np.clip(
        np.random.normal(4, 1.8, N_STUDENTS),
        0.5,
        10
    )

    class_participation = np.clip(
        np.random.normal(70, 18, N_STUDENTS),
        10,
        100
    )

    # -----------------------------------------------------
    # Behavioral features
    # -----------------------------------------------------

    late_submissions = np.clip(
        np.random.poisson(2, N_STUDENTS),
        0,
        10
    )

    backlogs = np.clip(
        np.random.poisson(0.6, N_STUDENTS),
        0,
        5
    )

    subjects_failed = np.clip(
        np.random.poisson(0.4, N_STUDENTS),
        0,
        4
    )

    # -----------------------------------------------------
    # Recent performance
    # -----------------------------------------------------

    recent_test_score = np.clip(
        np.random.normal(68, 17, N_STUDENTS),
        10,
        100
    )

    # Performance trend:
    #
    # positive = improvement
    # negative = decline
    #

    performance_trend = np.clip(
        np.random.normal(0, 8, N_STUDENTS),
        -30,
        30
    )

    # =====================================================
    # RISK SCORE
    # =====================================================
    #
    # Higher score = higher academic risk.
    #
    # IMPORTANT:
    # This hidden score is ONLY used to generate the target.
    # It is NOT given directly to the ML model.
    #
    # The formula intentionally reflects meaningful
    # academic/behavioral relationships.
    # =====================================================

    risk_score = (

        # Attendance
        (100 - attendance) * 0.30

        # Assignment performance
        + (100 - assignment_avg) * 0.10

        # Quiz performance
        + (100 - quiz_avg) * 0.12

        # Internal marks
        + (100 - internal_marks) * 0.12

        # Previous CGPA
        + (10 - previous_cgpa) * 4.0

        # Previous semester performance
        + (100 - previous_semester_marks) * 0.10

        # Recent test performance
        + (100 - recent_test_score) * 0.12

        # Performance decline
        + np.maximum(-performance_trend, 0) * 0.80

        # Low study hours
        + np.maximum(4 - study_hours, 0) * 2.0

        # Low participation
        + np.maximum(60 - class_participation, 0) * 0.10

        # Late submissions
        + late_submissions * 1.5

        # Backlogs
        + backlogs * 7

        # Failed subjects
        + subjects_failed * 8

        # Positive performance improvement reduces risk
        - np.maximum(performance_trend, 0) * 0.20

    )

    # -----------------------------------------------------
    # Small amount of realistic noise
    # -----------------------------------------------------

    risk_score += np.random.normal(
        0,
        2.5,
        N_STUDENTS
    )

    # =====================================================
    # BALANCED TARGET
    # =====================================================
    #
    # Approximately 45% of students are classified as
    # at-risk.
    #
    # This avoids the previous strong class imbalance.
    # =====================================================

    threshold = np.quantile(
        risk_score,
        0.55
    )

    at_risk = (
        risk_score >= threshold
    ).astype(int)

    # =====================================================
    # DATAFRAME
    # =====================================================

    df = pd.DataFrame({

        "student_id": student_id,

        "attendance": np.round(
            attendance,
            2
        ),

        "assignment_avg": np.round(
            assignment_avg,
            2
        ),

        "quiz_avg": np.round(
            quiz_avg,
            2
        ),

        "internal_marks": np.round(
            internal_marks,
            2
        ),

        "previous_cgpa": np.round(
            previous_cgpa,
            2
        ),

        "previous_semester_marks": np.round(
            previous_semester_marks,
            2
        ),

        "study_hours": np.round(
            study_hours,
            2
        ),

        "class_participation": np.round(
            class_participation,
            2
        ),

        "late_submissions": late_submissions,

        "backlogs": backlogs,

        "subjects_failed": subjects_failed,

        "recent_test_score": np.round(
            recent_test_score,
            2
        ),

        "performance_trend": np.round(
            performance_trend,
            2
        ),

        "at_risk": at_risk
    })

    return df


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)
    print("STUDENT RISK DATA GENERATION")
    print("=" * 70)

    df = generate_dataset()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nDataset shape: {df.shape}"
    )

    print("\nTarget distribution:")

    print(
        df["at_risk"].value_counts()
    )

    print("\nTarget percentage:")

    print(
        df["at_risk"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nAverage values by risk class:")

    print(
        df.groupby("at_risk")[
            [
                "attendance",
                "assignment_avg",
                "quiz_avg",
                "internal_marks",
                "previous_cgpa",
                "study_hours",
                "backlogs",
                "subjects_failed",
                "recent_test_score",
                "performance_trend"
            ]
        ].mean().round(2)
    )

    print(
        f"\nDataset saved to:\n{OUTPUT_PATH}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()