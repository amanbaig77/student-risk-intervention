import numpy as np
import pandas as pd

# Reproducibility
np.random.seed(42)

# Number of students
n_students = 5000

# Student IDs
student_ids = [f"STU{10000 + i}" for i in range(n_students)]

# Basic academic features
attendance = np.clip(
    np.random.normal(75, 12, n_students),
    40,
    100
)

assignment_avg = np.clip(
    np.random.normal(68, 15, n_students),
    20,
    100
)

quiz_avg = np.clip(
    np.random.normal(65, 16, n_students),
    15,
    100
)

internal_marks = np.clip(
    np.random.normal(67, 14, n_students),
    20,
    100
)

previous_cgpa = np.clip(
    np.random.normal(7.0, 1.2, n_students),
    4.0,
    10.0
)

previous_semester_marks = np.clip(
    np.random.normal(68, 14, n_students),
    25,
    100
)

study_hours = np.clip(
    np.random.normal(3.5, 1.5, n_students),
    0.5,
    10
)

class_participation = np.clip(
    np.random.normal(70, 18, n_students),
    10,
    100
)

late_submissions = np.random.poisson(2, n_students)

backlogs = np.random.poisson(0.7, n_students)
backlogs = np.clip(backlogs, 0, 5)

subjects_failed = np.random.poisson(0.5, n_students)
subjects_failed = np.clip(subjects_failed, 0, 4)

recent_test_score = np.clip(
    np.random.normal(65, 18, n_students),
    10,
    100
)

# Create performance trend
previous_test_score = np.clip(
    recent_test_score + np.random.normal(3, 10, n_students),
    10,
    100
)

performance_trend = recent_test_score - previous_test_score

# Create a hidden risk score.
# This is used ONLY to generate a realistic historical outcome.
risk_score = (
    (100 - attendance) * 0.25
    + (100 - assignment_avg) * 0.10
    + (100 - quiz_avg) * 0.15
    + (100 - internal_marks) * 0.15
    + (10 - previous_cgpa) * 3
    + backlogs * 5
    + subjects_failed * 6
    + late_submissions * 1.5
    + np.maximum(-performance_trend, 0) * 0.8
    - study_hours * 2
)

# Add randomness so the problem isn't perfectly predictable
risk_score += np.random.normal(0, 5, n_students)

# Convert hidden risk score into probability
risk_probability = 1 / (1 + np.exp(-(risk_score - 20) / 10))

# Historical outcome
at_risk = np.random.binomial(1, risk_probability)

# Create dataframe
df = pd.DataFrame({
    "student_id": student_ids,
    "attendance": np.round(attendance, 2),
    "assignment_avg": np.round(assignment_avg, 2),
    "quiz_avg": np.round(quiz_avg, 2),
    "internal_marks": np.round(internal_marks, 2),
    "previous_cgpa": np.round(previous_cgpa, 2),
    "previous_semester_marks": np.round(previous_semester_marks, 2),
    "study_hours": np.round(study_hours, 2),
    "class_participation": np.round(class_participation, 2),
    "late_submissions": late_submissions,
    "backlogs": backlogs,
    "subjects_failed": subjects_failed,
    "recent_test_score": np.round(recent_test_score, 2),
    "performance_trend": np.round(performance_trend, 2),
    "at_risk": at_risk
})

# Save dataset
df.to_csv("data/students.csv", index=False)

print("Dataset created successfully!")
print(f"Number of students: {len(df)}")
print(f"Number of columns: {len(df.columns)}")
print("\nFirst 5 rows:")
print(df.head())