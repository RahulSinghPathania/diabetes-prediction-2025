from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes.csv"
MODEL_PATH = BASE_DIR / "diabetes_model.pkl"

FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


def create_model():
    return RandomForestClassifier(
        n_estimators=100,
        random_state=2,
        n_jobs=-1,
    )


def main():
    dataset = pd.read_csv(DATA_PATH)
    if dataset.columns.tolist() != FEATURE_NAMES + ["Outcome"]:
        raise ValueError("diabetes.csv does not have the expected feature columns.")
    if not dataset["Outcome"].isin([0, 1]).all():
        raise ValueError("Outcome must contain only binary labels 0 and 1.")

    features = dataset[FEATURE_NAMES]
    target = dataset["Outcome"]

    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    evaluation_model = create_model().fit(train_features, train_target)
    predictions = evaluation_model.predict(test_features)
    print(f"Holdout accuracy: {accuracy_score(test_target, predictions):.3f}")
    print(
        "Holdout balanced accuracy: "
        f"{balanced_accuracy_score(test_target, predictions):.3f}"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        create_model(),
        features,
        target,
        cv=cv,
        scoring="accuracy",
    )
    print(
        f"Mean 5-fold accuracy: {cv_scores.mean():.3f} "
        f"(std {cv_scores.std():.3f})"
    )

    final_model = create_model().fit(features, target)
    joblib.dump(final_model, MODEL_PATH)
    print(f"Trained final model on all {len(dataset)} rows: {MODEL_PATH}")


if __name__ == "__main__":
    main()
