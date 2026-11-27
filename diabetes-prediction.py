
# ============================================================
# DIABETES PREDICTION SYSTEM - MACHINE LEARNING MODEL TRAINING
# ============================================================

# 1. IMPORT LIBRARIES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")


# ============================================================
# 2. LOAD DATASET
# ============================================================

diabetes_dataset = pd.read_csv("diabetes.csv")

print("First 5 rows of dataset:")
print(diabetes_dataset.head())

print("\nDataset Information:")
print(diabetes_dataset.info())

print("\nDataset Shape:")
print(diabetes_dataset.shape)

print("\nMissing Values:")
print(diabetes_dataset.isnull().sum())


# ============================================================
# 3. DATA VISUALIZATION
# ============================================================

# Distribution of Diabetes Outcomes

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

outcome_counts = (
    diabetes_dataset["Outcome"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

plt.bar(
    ["Non-Diabetic", "Diabetic"],
    outcome_counts.values,
    color=["#2ecc71", "#e74c3c"]
)

plt.title(
    "Distribution of Diabetes Outcomes",
    fontsize=14,
    fontweight="bold"
)

plt.ylabel("Count")


# Pie Chart

plt.subplot(1, 2, 2)

plt.pie(
    outcome_counts.values,
    labels=["Non-Diabetic", "Diabetic"],
    autopct="%1.1f%%",
    colors=["#2ecc71", "#e74c3c"],
    startangle=90
)

plt.title(
    "Percentage Distribution",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()
plt.show()


# ============================================================
# 4. FEATURE CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(10, 8))

correlation = diabetes_dataset.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    center=0,
    square=True,
    linewidth=1,
    fmt=".2f"
)

plt.title(
    "Feature Correlation Heatmap",
    fontsize=14,
    pad=20,
    fontweight="bold"
)

plt.tight_layout()
plt.show()


# ============================================================
# 5. FEATURE DISTRIBUTION VISUALIZATION
# ============================================================

features = diabetes_dataset.columns.drop("Outcome")

fig, axes = plt.subplots(3, 3, figsize=(15, 12))

axes = axes.flatten()

for idx, feature in enumerate(features):

    for outcome in [0, 1]:

        data = diabetes_dataset[
            diabetes_dataset["Outcome"] == outcome
        ][feature]

        axes[idx].hist(
            data,
            alpha=0.6,
            bins=20,
            label=f"Outcome {outcome}",
            color=["#2ecc71", "#e74c3c"][outcome]
        )

    axes[idx].set_title(
        feature,
        fontweight="bold"
    )

    axes[idx].set_xlabel("Value")
    axes[idx].set_ylabel("Frequency")
    axes[idx].legend()

# Hide unused subplot if there are fewer than 9 features
for idx in range(len(features), len(axes)):
    axes[idx].set_visible(False)

plt.tight_layout()
plt.show()


# ============================================================
# 6. SEPARATE FEATURES AND TARGET
# ============================================================

X = diabetes_dataset.drop(columns="Outcome")

Y = diabetes_dataset["Outcome"]

print("\nIndependent Variables (X):")
print(X.head())

print("\nDependent Variable (Y):")
print(Y.head())


# ============================================================
# 7. SPLIT DATASET INTO TRAINING AND TESTING DATA
# ============================================================

x_train, x_test, y_train, y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)

print("\nTraining Data Shape:", x_train.shape)
print("Testing Data Shape:", x_test.shape)


# ============================================================
# 8. CREATE MACHINE LEARNING MODELS
# ============================================================

# SVM Pipeline
# StandardScaler is fitted only on training data.

svm_classifier = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="linear",
        probability=True,
        random_state=2
    ))
])


# Random Forest Pipeline

rf_classifier = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=2
    ))
])


# ============================================================
# 9. TRAIN SVM CLASSIFIER
# ============================================================

print("\nTraining SVM Classifier...")

svm_classifier.fit(x_train, y_train)

svm_train_prediction = svm_classifier.predict(x_train)

svm_test_prediction = svm_classifier.predict(x_test)


# SVM Evaluation

svm_accuracy = accuracy_score(
    y_test,
    svm_test_prediction
)

svm_precision = precision_score(
    y_test,
    svm_test_prediction,
    zero_division=0
)

svm_recall = recall_score(
    y_test,
    svm_test_prediction,
    zero_division=0
)

svm_f1 = f1_score(
    y_test,
    svm_test_prediction,
    zero_division=0
)

print("\n========== SVM RESULTS ==========")

print("Training Accuracy:",
      accuracy_score(y_train, svm_train_prediction))

print("Testing Accuracy:", svm_accuracy)

print("Precision:", svm_precision)

print("Recall:", svm_recall)

print("F1 Score:", svm_f1)


# SVM Confusion Matrix

cm_svm = confusion_matrix(
    y_test,
    svm_test_prediction
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm_svm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Non-Diabetic", "Diabetic"],
    yticklabels=["Non-Diabetic", "Diabetic"]
)

plt.title(
    "Confusion Matrix for SVM Classifier",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()


# ============================================================
# 10. TRAIN RANDOM FOREST CLASSIFIER
# ============================================================

print("\nTraining Random Forest Classifier...")

rf_classifier.fit(x_train, y_train)

rf_train_prediction = rf_classifier.predict(x_train)

rf_test_prediction = rf_classifier.predict(x_test)


# Random Forest Evaluation

rf_accuracy = accuracy_score(
    y_test,
    rf_test_prediction
)

rf_precision = precision_score(
    y_test,
    rf_test_prediction,
    zero_division=0
)

rf_recall = recall_score(
    y_test,
    rf_test_prediction,
    zero_division=0
)

rf_f1 = f1_score(
    y_test,
    rf_test_prediction,
    zero_division=0
)

print("\n========== RANDOM FOREST RESULTS ==========")

print("Training Accuracy:",
      accuracy_score(y_train, rf_train_prediction))

print("Testing Accuracy:", rf_accuracy)

print("Precision:", rf_precision)

print("Recall:", rf_recall)

print("F1 Score:", rf_f1)


# Random Forest Confusion Matrix

cm_rf = confusion_matrix(
    y_test,
    rf_test_prediction
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm_rf,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Non-Diabetic", "Diabetic"],
    yticklabels=["Non-Diabetic", "Diabetic"]
)

plt.title(
    "Confusion Matrix for Random Forest Classifier",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()


# ============================================================
# 11. CLASSIFICATION REPORTS
# ============================================================

print("\nSVM Classification Report:")

print(
    classification_report(
        y_test,
        svm_test_prediction,
        zero_division=0
    )
)


print("\nRandom Forest Classification Report:")

print(
    classification_report(
        y_test,
        rf_test_prediction,
        zero_division=0
    )
)


# ============================================================
# 12. COMPARE BOTH MODELS
# ============================================================

comparison = pd.DataFrame({
    "Model": ["SVM", "Random Forest"],
    "Accuracy": [svm_accuracy, rf_accuracy],
    "Precision": [svm_precision, rf_precision],
    "Recall": [svm_recall, rf_recall],
    "F1 Score": [svm_f1, rf_f1]
})

print("\n========== MODEL COMPARISON ==========")

print(comparison)


# Model Comparison Visualization

comparison.set_index("Model").plot(
    kind="bar",
    figsize=(11, 6),
    colormap="viridis"
)

plt.title(
    "Performance Comparison of SVM and Random Forest",
    fontsize=14,
    fontweight="bold"
)

plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# ============================================================
# 13. SAVE TRAINED RANDOM FOREST MODEL
# ============================================================

# The pipeline contains both StandardScaler and Random Forest.
# Therefore, raw patient inputs can be passed directly to it.

joblib.dump(
    rf_classifier,
    "diabetes_model.pkl"
)

print("\nModel successfully saved as diabetes_model.pkl")


# ============================================================
# 14. TEST MODEL WITH SAMPLE PATIENT DATA
# ============================================================

input_data = (
    5,       # Pregnancies
    166,     # Glucose
    72,      # Blood Pressure
    19,      # Skin Thickness
    175,     # Insulin
    25.8,    # BMI
    0.587,   # Diabetes Pedigree Function
    51       # Age
)

input_data_as_numpy_array = np.asarray(input_data)

input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

# No manual scaling needed because the saved pipeline
# automatically applies StandardScaler.

prediction = rf_classifier.predict(input_data_reshaped)

print("\n========== SAMPLE PREDICTION ==========")

if prediction[0] == 0:
    print("The person is predicted as NOT DIABETIC.")
else:
    print("The person is predicted as DIABETIC.")


# Prediction Probability

probability = rf_classifier.predict_proba(
    input_data_reshaped
)[0]

print("\nPrediction Probabilities:")

for class_label, class_probability in zip(
    rf_classifier.classes_,
    probability
):
    print(
        f"Class {class_label}: "
        f"{class_probability * 100:.2f}%"
    )

print("\nDiabetes Prediction Training Completed!")

        
