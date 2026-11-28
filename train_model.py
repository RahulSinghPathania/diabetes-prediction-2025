import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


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

TARGET = "Outcome"
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def train():
    data = pd.read_csv("diabetes.csv")

    X = data[FEATURE_NAMES].copy()
    y = data[TARGET]

    # In the Pima dataset, these zeros encode missing measurements.
    X[ZERO_IS_MISSING] = X[ZERO_IS_MISSING].replace(0, pd.NA)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "medical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                ZERO_IS_MISSING,
            ),
        ],
        remainder="passthrough",
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    model.fit(X_train, y_train)
    joblib.dump(model, "diabetes_model.pkl")

    accuracy = model.score(X_test, y_test)
    print(f"Model saved to diabetes_model.pkl — test accuracy: {accuracy:.3%}")


if __name__ == "__main__":
    train()
