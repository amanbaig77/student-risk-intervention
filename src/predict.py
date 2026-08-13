from pathlib import Path

import joblib
import pandas as pd


# =========================================================
# PATH
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "best_model.joblib"
)


# =========================================================
# LOAD MODEL
# =========================================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Trained model not found. "
            "Run: python src/train.py"
        )

    return joblib.load(
        MODEL_PATH
    )


# =========================================================
# FEATURE CREATION
# =========================================================

def prepare_student(student):

    df = pd.DataFrame(
        [student]
    )

    # Assessment average
    df["assessment_average"] = (
        df[
            [
                "assignment_avg",
                "quiz_avg",
                "internal_marks",
                "recent_test_score"
            ]
        ].mean(axis=1)
    )

    # Performance change
    df["performance_change"] = (
        df["performance_trend"]
    )

    # Attendance gap
    df["attendance_gap"] = (
        df["attendance"] - 75
    )

    # Academic strength
    cgpa_percentage = (
        df["previous_cgpa"] / 10
    ) * 100

    df["academic_strength"] = (
        df[
            [
                "previous_semester_marks",
                "assessment_average"
            ]
        ].mean(axis=1) * 0.7
        + cgpa_percentage * 0.3
    )

    # Submission consistency
    df["submission_consistency"] = (
        1 / (
            1 + df["late_submissions"]
        )
    )

    # Backlog burden
    df["backlog_burden"] = (
        df["backlogs"] * 0.6
        + df["subjects_failed"] * 0.4
    )

    # Recent performance
    df["recent_performance_index"] = (
        df["recent_test_score"] * 0.7
        + df["performance_trend"] * 0.3
    )

    # Engagement
    study_score = (
        df["study_hours"] / 8 * 100
    ).clip(0, 100)

    df["engagement_score"] = (
        df["attendance"] * 0.4
        + df["class_participation"] * 0.4
        + study_score * 0.2
    )

    return df


# =========================================================
# PREDICT
# =========================================================

def predict_student(student):

    model = load_model()

    df = prepare_student(
        student
    )

    # Remove ID if present
    df = df.drop(
        columns=["student_id"],
        errors="ignore"
    )

    prediction = model.predict(
        df
    )[0]

    probability = model.predict_proba(
        df
    )[0][1]

    return {
        "prediction": int(prediction),
        "risk_probability": float(
            probability
        )
    }


# =========================================================
# DEMO
# =========================================================

if __name__ == "__main__":

    student = {

        "student_id": "DEMO001",

        "attendance": 55,

        "assignment_avg": 52,

        "quiz_avg": 48,

        "internal_marks": 50,

        "previous_cgpa": 5.8,

        "previous_semester_marks": 55,

        "study_hours": 2,

        "class_participation": 40,

        "late_submissions": 6,

        "backlogs": 2,

        "subjects_failed": 1,

        "recent_test_score": 45,

        "performance_trend": -15
    }

    result = predict_student(
        student
    )

    print("\nPrediction:")
    print(result)