from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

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
    classification_report
)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "model_dataset.csv"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
)

REPORT_DIR = (
    BASE_DIR
    / "reports"
)

BEST_MODEL_PATH = (
    MODEL_DIR
    / "best_model.joblib"
)

FEATURES_PATH = (
    MODEL_DIR
    / "model_features.json"
)

MODEL_RESULTS_PATH = (
    REPORT_DIR
    / "model_comparison.csv"
)

CONFUSION_MATRIX_PATH = (
    REPORT_DIR
    / "confusion_matrix.png"
)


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
            f"Dataset not found: {DATA_PATH}\n"
            "Run the preprocessing and feature engineering "
            "steps first."
        )

    df = pd.read_csv(
        DATA_PATH
    )

    print(
        f"Dataset shape: {df.shape}"
    )

    return df


# =========================================================
# PREPARE X / Y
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

        # -------------------------------------------------
        # 1. Logistic Regression
        # -------------------------------------------------

        "Logistic Regression": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]),

        # -------------------------------------------------
        # 2. Decision Tree
        # -------------------------------------------------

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

        # -------------------------------------------------
        # 3. Random Forest
        # -------------------------------------------------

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

        # -------------------------------------------------
        # 4. KNN
        # -------------------------------------------------

        "KNN": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                KNeighborsClassifier(
                    n_neighbors=15,
                    weights="distance"
                )
            )
        ]),

        # -------------------------------------------------
        # 5. SVM
        # -------------------------------------------------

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

def cross_validate_models(
    models,
    X_train,
    y_train
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        "5-FOLD STRATIFIED CROSS-VALIDATION"
    )

    print(
        "=" * 70
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []

    for name, pipeline in models.items():

        print(
            f"\nEvaluating: {name}"
        )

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

            "cv_accuracy":
                scores[
                    "test_accuracy"
                ].mean(),

            "cv_precision":
                scores[
                    "test_precision"
                ].mean(),

            "cv_recall":
                scores[
                    "test_recall"
                ].mean(),

            "cv_f1":
                scores[
                    "test_f1"
                ].mean(),

            "cv_roc_auc":
                scores[
                    "test_roc_auc"
                ].mean()
        }

        results.append(
            result
        )

        print(
            f"Accuracy : "
            f"{result['cv_accuracy']:.4f}"
        )

        print(
            f"Precision: "
            f"{result['cv_precision']:.4f}"
        )

        print(
            f"Recall   : "
            f"{result['cv_recall']:.4f}"
        )

        print(
            f"F1       : "
            f"{result['cv_f1']:.4f}"
        )

        print(
            f"ROC-AUC  : "
            f"{result['cv_roc_auc']:.4f}"
        )

    return pd.DataFrame(
        results
    )


# =========================================================
# TEST SET EVALUATION
# =========================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name
):

    predictions = model.predict(
        X_test
    )

    probabilities = (
        model.predict_proba(
            X_test
        )[:, 1]
    )

    metrics = {

        "model":
            model_name,

        "test_accuracy":
            accuracy_score(
                y_test,
                predictions
            ),

        "test_precision":
            precision_score(
                y_test,
                predictions,
                zero_division=0
            ),

        "test_recall":
            recall_score(
                y_test,
                predictions,
                zero_division=0
            ),

        "test_f1":
            f1_score(
                y_test,
                predictions,
                zero_division=0
            ),

        "test_roc_auc":
            roc_auc_score(
                y_test,
                probabilities
            )
    }

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FINAL TEST SET EVALUATION"
    )

    print(
        "=" * 70
    )

    print(
        f"Model     : {model_name}"
    )

    for key, value in metrics.items():

        if key != "model":

            print(
                f"{key}: {value:.4f}"
            )

    print(
        "\nClassification Report:"
    )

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
# CONFUSION MATRIX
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

    plt.xlabel(
        "Predicted"
    )

    plt.ylabel(
        "Actual"
    )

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

    print(
        "=" * 70
    )

    print(
        "STUDENT RISK ML TRAINING PIPELINE"
    )

    print(
        "=" * 70
    )

    # -----------------------------------------------------
    # Load
    # -----------------------------------------------------

    df = load_data()

    # -----------------------------------------------------
    # Target distribution
    # -----------------------------------------------------

    print(
        "\nTarget distribution:"
    )

    print(
        df[TARGET].value_counts()
    )

    print(
        "\nTarget percentage:"
    )

    print(
        df[TARGET]
        .value_counts(
            normalize=True
        )
        .mul(100)
        .round(2)
    )

    # -----------------------------------------------------
    # Prepare data
    # -----------------------------------------------------

    X, y = prepare_data(
        df
    )

    print(
        f"\nFeature matrix shape: {X.shape}"
    )

    print(
        f"Target shape: {y.shape}"
    )

    # -----------------------------------------------------
    # Train/test split
    # -----------------------------------------------------

    X_train, X_test, y_train, y_test = (
        train_test_split(

            X,

            y,

            test_size=TEST_SIZE,

            stratify=y,

            random_state=RANDOM_STATE
        )
    )

    print(
        f"\nTraining samples: "
        f"{len(X_train)}"
    )

    print(
        f"Testing samples: "
        f"{len(X_test)}"
    )

    # -----------------------------------------------------
    # Models
    # -----------------------------------------------------

    models = create_models()

    # -----------------------------------------------------
    # Cross validation
    # -----------------------------------------------------

    cv_results = (
        cross_validate_models(
            models,
            X_train,
            y_train
        )
    )

    # -----------------------------------------------------
    # Select model
    #
    # F1 is used because this is an early-warning
    # classification problem where both precision and
    # recall matter.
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
        "\n"
        + "=" * 70
    )

    print(
        "MODEL SELECTION"
    )

    print(
        "=" * 70
    )

    print(
        f"Selected model: "
        f"{best_model_name}"
    )

    # -----------------------------------------------------
    # Train selected model
    # -----------------------------------------------------

    best_model = models[
        best_model_name
    ]

    best_model.fit(
        X_train,
        y_train
    )

    # -----------------------------------------------------
    # Test evaluation
    # -----------------------------------------------------

    test_metrics, predictions = (
        evaluate_model(

            best_model,

            X_test,

            y_test,

            best_model_name
        )
    )

    # -----------------------------------------------------
    # Confusion matrix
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

    print(
        f"\nModel saved to:"
    )

    print(
        BEST_MODEL_PATH
    )

    # -----------------------------------------------------
    # Save feature names
    # -----------------------------------------------------

    feature_names = (
        X.columns.tolist()
    )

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
    # Merge CV + test results
    # -----------------------------------------------------

    cv_results[
        "selected_model"
    ] = (
        cv_results["model"]
        == best_model_name
    )

    for key, value in test_metrics.items():

        if key == "model":
            continue

        cv_results.loc[
            cv_results["model"]
            == best_model_name,
            key
        ] = value

    # -----------------------------------------------------
    # Save comparison
    # -----------------------------------------------------

    cv_results.to_csv(
        MODEL_RESULTS_PATH,
        index=False
    )

    print(
        "\nModel comparison saved to:"
    )

    print(
        MODEL_RESULTS_PATH
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "TRAINING COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()