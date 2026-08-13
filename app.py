from pathlib import Path
import sys

import streamlit as st


# =========================================================
# PROJECT PATH
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

SRC_DIR = BASE_DIR / "src"

sys.path.append(
    str(SRC_DIR)
)


from predict import predict_student
from intervention import generate_intervention


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Student Risk & Intervention",
    page_icon="🎓",
    layout="wide"
)


# =========================================================
# TITLE
# =========================================================

st.title(
    "🎓 Student Risk & Intervention System"
)

st.write(
    """
    An ML-based early-warning system that estimates
    student academic risk and recommends targeted
    intervention strategies.
    """
)


st.divider()


# =========================================================
# INPUT FORM
# =========================================================

st.subheader(
    "Student Information"
)

col1, col2, col3 = st.columns(3)


with col1:

    attendance = st.number_input(
        "Attendance (%)",
        min_value=0.0,
        max_value=100.0,
        value=75.0
    )

    assignment_avg = st.number_input(
        "Assignment Average",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

    quiz_avg = st.number_input(
        "Quiz Average",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

    internal_marks = st.number_input(
        "Internal Marks",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )


with col2:

    previous_cgpa = st.number_input(
        "Previous CGPA",
        min_value=0.0,
        max_value=10.0,
        value=7.0
    )

    previous_semester_marks = st.number_input(
        "Previous Semester Marks",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

    recent_test_score = st.number_input(
        "Recent Test Score",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

    performance_trend = st.number_input(
        "Performance Trend",
        min_value=-100.0,
        max_value=100.0,
        value=0.0
    )


with col3:

    study_hours = st.number_input(
        "Study Hours / Day",
        min_value=0.0,
        max_value=24.0,
        value=4.0
    )

    class_participation = st.number_input(
        "Class Participation",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

    late_submissions = st.number_input(
        "Late Submissions",
        min_value=0,
        max_value=50,
        value=2
    )

    backlogs = st.number_input(
        "Backlogs",
        min_value=0,
        max_value=20,
        value=0
    )

    subjects_failed = st.number_input(
        "Subjects Failed",
        min_value=0,
        max_value=20,
        value=0
    )


# =========================================================
# PREDICTION
# =========================================================

if st.button(
    "🔍 Predict Student Risk",
    type="primary"
):

    student = {

        "student_id": "WEB_USER",

        "attendance": attendance,

        "assignment_avg": assignment_avg,

        "quiz_avg": quiz_avg,

        "internal_marks": internal_marks,

        "previous_cgpa": previous_cgpa,

        "previous_semester_marks":
            previous_semester_marks,

        "study_hours": study_hours,

        "class_participation":
            class_participation,

        "late_submissions":
            late_submissions,

        "backlogs": backlogs,

        "subjects_failed":
            subjects_failed,

        "recent_test_score":
            recent_test_score,

        "performance_trend":
            performance_trend
    }

    try:

        result = predict_student(
            student
        )

        probability = result[
            "risk_probability"
        ]

        intervention = generate_intervention(
            student,
            probability
        )

        st.divider()

        st.subheader(
            "Prediction Result"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Risk Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Risk Level",
                intervention["risk_level"]
            )

        st.progress(
            probability
        )

        st.subheader(
            "Recommended Intervention"
        )

        for recommendation in intervention[
            "recommendations"
        ]:

            st.info(
                recommendation
            )

    except FileNotFoundError:

        st.error(
            """
            Model not found.

            Please train the model first:

            `python src/train.py`
            """
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )