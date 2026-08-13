def generate_intervention(student, risk_probability):

    recommendations = []

    # -----------------------------------------------------
    # Risk level
    # -----------------------------------------------------

    if risk_probability >= 0.70:

        risk_level = "HIGH"

    elif risk_probability >= 0.40:

        risk_level = "MEDIUM"

    else:

        risk_level = "LOW"

    # -----------------------------------------------------
    # Attendance
    # -----------------------------------------------------

    if student["attendance"] < 75:

        recommendations.append(
            "Attendance is below the recommended level. "
            "Schedule attendance monitoring and advisor follow-up."
        )

    # -----------------------------------------------------
    # Academic performance
    # -----------------------------------------------------

    if student["quiz_avg"] < 50:

        recommendations.append(
            "Quiz performance is low. "
            "Recommend targeted practice and weekly academic support."
        )

    if student["assignment_avg"] < 50:

        recommendations.append(
            "Assignment performance is low. "
            "Recommend assignment review and additional mentoring."
        )

    # -----------------------------------------------------
    # Performance trend
    # -----------------------------------------------------

    if student["performance_trend"] < -10:

        recommendations.append(
            "Recent academic performance is declining. "
            "Schedule an early faculty/advisor intervention."
        )

    # -----------------------------------------------------
    # Backlogs
    # -----------------------------------------------------

    if student["backlogs"] > 0:

        recommendations.append(
            "Student has academic backlogs. "
            "Create a backlog-clearing study plan."
        )

    # -----------------------------------------------------
    # Failed subjects
    # -----------------------------------------------------

    if student["subjects_failed"] > 0:

        recommendations.append(
            "Previous subject failures detected. "
            "Provide focused remedial support."
        )

    # -----------------------------------------------------
    # Late submissions
    # -----------------------------------------------------

    if student["late_submissions"] >= 4:

        recommendations.append(
            "Frequent late submissions detected. "
            "Set assignment reminders and progress checkpoints."
        )

    # -----------------------------------------------------
    # Engagement
    # -----------------------------------------------------

    if (
        student["class_participation"] < 50
        or student["study_hours"] < 2
    ):

        recommendations.append(
            "Low engagement detected. "
            "Recommend mentoring and study-planning support."
        )

    # -----------------------------------------------------
    # Default
    # -----------------------------------------------------

    if not recommendations:

        recommendations.append(
            "No immediate intervention required. "
            "Continue regular academic monitoring."
        )

    return {
        "risk_level": risk_level,
        "risk_probability": round(
            risk_probability * 100,
            2
        ),
        "recommendations": recommendations
    }