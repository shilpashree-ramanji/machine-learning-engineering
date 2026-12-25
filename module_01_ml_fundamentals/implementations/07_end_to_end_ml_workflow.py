
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. CREATE CUSTOMER CHURN DATASET
# --------------------------------------------------

X, y = make_classification(
    n_samples=2000,
    n_features=6,
    n_informative=4,
    n_redundant=1,
    n_classes=2,
    weights=[0.75, 0.25],
    random_state=42
)

feature_names = [
    "age",
    "monthly_spend",
    "tenure_months",
    "support_calls",
    "usage_frequency",
    "engagement_score"
]

df = pd.DataFrame(X, columns=feature_names)
df["churn"] = y

print("\n========== DATASET ==========")
print(df.head())

print("\nDataset shape:", df.shape)


# --------------------------------------------------
# 2. DATA EXPLORATION
# --------------------------------------------------

print("\n========== DATA INFORMATION ==========")
print(df.info())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== CHURN DISTRIBUTION ==========")
print(df["churn"].value_counts())


# --------------------------------------------------
# 3. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

X = df.drop(columns=["churn"])
y = df["churn"]


# --------------------------------------------------
# 4. TRAIN-VALIDATION-TEST SPLIT
# --------------------------------------------------

# First: 80% development data and 20% test data

X_development, X_test, y_development, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second: Divide development data into 75% train and 25% validation

X_train, X_validation, y_train, y_validation = train_test_split(
    X_development,
    y_development,
    test_size=0.25,
    random_state=42,
    stratify=y_development
)

print("\n========== DATA SPLIT ==========")
print("Training:", len(X_train))
print("Validation:", len(X_validation))
print("Testing:", len(X_test))


# --------------------------------------------------
# 5. BUILD MACHINE LEARNING PIPELINE
# --------------------------------------------------

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])


# --------------------------------------------------
# 6. HYPERPARAMETER TUNING
# --------------------------------------------------

param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__solver": ["lbfgs"]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\n========== HYPERPARAMETER TUNING ==========")
print("Best parameters:", grid_search.best_params_)
print("Best cross-validation F1:", grid_search.best_score_)


# --------------------------------------------------
# 7. VALIDATION EVALUATION
# --------------------------------------------------

validation_predictions = best_model.predict(X_validation)

validation_accuracy = accuracy_score(
    y_validation,
    validation_predictions
)

validation_f1 = f1_score(
    y_validation,
    validation_predictions
)

print("\n========== VALIDATION RESULTS ==========")
print("Validation Accuracy:", validation_accuracy)
print("Validation F1 Score:", validation_f1)


# --------------------------------------------------
# 8. FINAL TEST EVALUATION
# --------------------------------------------------

test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

test_precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")
print("Accuracy:", test_accuracy)
print("Precision:", test_precision)
print("Recall:", test_recall)
print("F1 Score:", test_f1)

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_test, test_predictions))


# --------------------------------------------------
# 9. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, test_predictions)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

plt.figure(figsize=(6, 5))

plt.imshow(cm, interpolation="nearest")
plt.title("Customer Churn Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["No Churn", "Churn"])
plt.yticks([0, 1], ["No Churn", "Churn"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 10. SAVE TRAINED MODEL
# --------------------------------------------------

model_path = "customer_churn_model.joblib"

joblib.dump(best_model, model_path)

print("\nModel saved successfully:", model_path)


# --------------------------------------------------
# 11. LOAD TRAINED MODEL
# --------------------------------------------------

loaded_model = joblib.load(model_path)

print("Model loaded successfully!")


# --------------------------------------------------
# 12. PREDICT FOR A NEW CUSTOMER
# --------------------------------------------------

new_customer = pd.DataFrame(
    [[35, 75, 24, 2, 8, 6]],
    columns=feature_names
)

prediction = loaded_model.predict(new_customer)

prediction_probability = loaded_model.predict_proba(
    new_customer
)

print("\n========== NEW CUSTOMER PREDICTION ==========")

if prediction[0] == 1:
    print("Prediction: Customer may churn")
else:
    print("Prediction: Customer is likely to stay")

print("Churn probability:", prediction_probability[0][1])


# --------------------------------------------------
# 13. BASIC MODEL MONITORING
# --------------------------------------------------

print("\n========== MODEL MONITORING ==========")

print("Test samples evaluated:", len(X_test))
print("Test accuracy:", test_accuracy)
print("Test F1 score:", test_f1)

print("""
Production monitoring considerations:
1. Monitor changes in incoming feature distributions.
2. Track prediction distributions.
3. Collect actual customer outcomes when available.
4. Monitor model performance after labels arrive.
5. Retrain when justified by measured degradation.
6. Track model versions and training data.
""")


# --------------------------------------------------
# 14. FINAL SUMMARY
# --------------------------------------------------

print("\n========== END-TO-END WORKFLOW SUMMARY ==========")

print("1. Dataset created")
print("2. Data explored")
print("3. Features and target separated")
print("4. Dataset split")
print("5. Preprocessing pipeline created")
print("6. Model trained")
print("7. Hyperparameters tuned using cross-validation")
print("8. Model evaluated")
print("9. Model saved")
print("10. Model loaded")
print("11. New prediction generated")

print("\nImplementation 07 completed successfully!")
