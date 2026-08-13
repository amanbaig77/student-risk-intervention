from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "model_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"
FEATURES_PATH = MODEL_DIR / "model_features.json"
MODEL_RESULTS_PATH = REPORT_DIR / "model_comparison.csv"
CONFUSION_MATRIX_PATH = REPORT_DIR / "confusion_matrix.png"


# =========================================================
# CONFIGURATION
# =========================================================

TARGET = "at_risk"

ID_COLUMNS = [
    "student_id"
]

RANDOM_STATE = 42
TEST_SIZE = 0.20


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# =========================================================
# PREPARE X AND Y
# =========================================================

def prepare_data(df):

    X = df.drop(
        columns=ID_COLUMNS + [TARGET]
    )

    y = df[TARGET]

    return X, y


# =========================================================
# CREATE MODELS
# =========================================================

def create_models():

    models = {

        "Logistic Regression": Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "Decision Tree": Pipeline([
            (
                "model",
                DecisionTreeClassifier(
                    max_depth=6,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "Random Forest": Pipeline([
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]),

        "KNN": Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                KNeighborsClassifier(
                    n_neighbors=15
                )
            )
        ]),

        "SVM": Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ])
    }

    return models


# =========================================================
# CROSS VALIDATION
# =========================================================

def cross_validate_models(models, X_train, y_train):

    print("\n" + "=" * 70)
    print("5-FOLD CROSS VALIDATION")
    print("=" * 70)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []

    for name, pipeline in models.items():

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=[
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc"
            ],
            n_jobs=-1
        )

        result = {
            "model": name,
            "cv_accuracy": scores[
                "test_accuracy"
            ].mean(),

            "cv_precision": scores[
                "test_precision"
            ].mean(),

            "cv_recall": scores[
                "test_recall"
            ].mean(),

            "cv_f1": scores[
                "test_f1"
            ].mean(),

            "cv_roc_auc": scores[
                "test_roc_auc"
            ].mean()
        }

        results.append(result)

        print(
            f"\n{name}"
        )

        print(
            f"Accuracy : {result['cv_accuracy']:.4f}"
        )

        print(
            f"Precision: {result['cv_precision']:.4f}"
        )

        print(
            f"Recall   : {result['cv_recall']:.4f}"
        )

        print(
            f"F1       : {result['cv_f1']:.4f}"
        )

        print(
            f"ROC-AUC  : {result['cv_roc_auc']:.4f}"
        )

    results_df = pd.DataFrame(results)

    return results_df


# =========================================================
# TEST SET EVALUATION
# =========================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name
):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    metrics = {
        "model": model_name,

        "test_accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "test_precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "test_recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "test_f1": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "test_roc_auc": roc_auc_score(
            y_test,
            probabilities
        )
    }

    print("\n" + "=" * 70)
    print("FINAL TEST SET EVALUATION")
    print("=" * 70)

    for key, value in metrics.items():

        if key != "model":

            print(
                f"{key}: {value:.4f}"
            )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Not At Risk",
                "At Risk"
            ],
            zero_division=0
        )
    )

    return metrics, predictions


# =========================================================
# SAVE CONFUSION MATRIX
# =========================================================

def save_confusion_matrix(
    y_test,
    predictions
):

    import matplotlib.pyplot as plt
    import seaborn as sns

    matrix = confusion_matrix(
        y_test,
        predictions
    )

    plt.figure(
        figsize=(7, 5)
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Not At Risk",
            "At Risk"
        ],
        yticklabels=[
            "Not At Risk",
            "At Risk"
        ]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.title(
        "Student Risk Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        CONFUSION_MATRIX_PATH,
        dpi=150
    )

    plt.close()


# =========================================================
# MAIN
# =========================================================

def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("STUDENT RISK ML TRAINING PIPELINE")
    print("=" * 70)

    # -----------------------------------------------------
    # Load
    # -----------------------------------------------------

    df = load_data()

    # -----------------------------------------------------
    # Prepare X/y
    # -----------------------------------------------------

    X, y = prepare_data(df)

    print(
        f"\nFeature matrix shape: {X.shape}"
    )

    print(
        f"Target shape: {y.shape}"
    )

    # -----------------------------------------------------
    # Train/Test Split
    # -----------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print(
        f"\nTraining samples: {len(X_train)}"
    )

    print(
        f"Testing samples: {len(X_test)}"
    )

    # -----------------------------------------------------
    # Models
    # -----------------------------------------------------

    models = create_models()

    # -----------------------------------------------------
    # Cross validation
    # -----------------------------------------------------

    cv_results = cross_validate_models(
        models,
        X_train,
        y_train
    )

    # -----------------------------------------------------
    # Select best model using CV F1
    # -----------------------------------------------------

    best_model_name = (
        cv_results
        .sort_values(
            "cv_f1",
            ascending=False
        )
        .iloc[0]["model"]
    )

    print(
        f"\nBest model according to CV F1: "
        f"{best_model_name}"
    )

    # -----------------------------------------------------
    # Train best model
    # -----------------------------------------------------

    best_model = models[
        best_model_name
    ]

    best_model.fit(
        X_train,
        y_train
    )

    # -----------------------------------------------------
    # Evaluate on untouched test set
    # -----------------------------------------------------

    test_metrics, predictions = evaluate_model(
        best_model,
        X_test,
        y_test,
        best_model_name
    )

    # -----------------------------------------------------
    # Save confusion matrix
    # -----------------------------------------------------

    save_confusion_matrix(
        y_test,
        predictions
    )

    # -----------------------------------------------------
    # Save model
    # -----------------------------------------------------

    joblib.dump(
        best_model,
        BEST_MODEL_PATH
    )

    # -----------------------------------------------------
    # Save feature names
    # -----------------------------------------------------

    feature_names = X.columns.tolist()

    with open(
        FEATURES_PATH,
        "w"
    ) as file:

        json.dump(
            feature_names,
            file,
            indent=4
        )

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    cv_results["selected_model"] = (
        cv_results["model"]
        == best_model_name
    )

    for key, value in test_metrics.items():

        if key != "model":

            cv_results.loc[
                cv_results["model"]
                == best_model_name,
                key
            ] = value

    cv_results.to_csv(
        MODEL_RESULTS_PATH,
        index=False
    )

    # -----------------------------------------------------
    # Final output
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETED")
    print("=" * 70)

    print(
        f"\nSaved model:"
        f"\n{BEST_MODEL_PATH}"
    )

    print(
        f"\nSaved features:"
        f"\n{FEATURES_PATH}"
    )

    print(
        f"\nSaved results:"
        f"\n{MODEL_RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()