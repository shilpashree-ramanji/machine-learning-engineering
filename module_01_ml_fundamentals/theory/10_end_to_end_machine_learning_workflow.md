# Lesson 10 — End-to-End Machine Learning Workflow

## 1. Introduction

Building a machine learning model involves more than selecting an algorithm and calling `fit()`.

A complete ML workflow includes:

1. Understanding the business problem.
2. Collecting and loading data.
3. Exploring and understanding the dataset.
4. Cleaning and preprocessing data.
5. Splitting data into training and testing sets.
6. Building a machine learning pipeline.
7. Training the model.
8. Evaluating model performance.
9. Tuning hyperparameters.
10. Saving the trained model.
11. Loading the model for inference.
12. Monitoring model performance.

This lesson demonstrates how these components work together in a practical machine learning project.

---

## 2. Problem Definition

Let's build a customer churn prediction model.

### Business Problem

A telecom company wants to identify customers who are likely to leave its services.

Customer churn prediction helps the business:
- Identify customers at risk of leaving.
- Improve customer retention.
- Design targeted marketing campaigns.
- Reduce customer acquisition costs.

### Machine Learning Problem

We will build a binary classification model.

The model predicts whether a customer will churn.

Target:

| Value | Meaning |
|---|---|
| 0 | Customer will not churn |
| 1 | Customer will churn |

### Input Features

We will use:
- Customer tenure
- Monthly charges
- Total charges
- Support calls
- Contract type

### Expected Output

```text
Input: Customer information

Output:
Churn Prediction = 1
Churn Probability = 0.82
```

The probability is an example of the type of output a classification model can provide.

---

## 3. Step 1 — Load the Dataset

Machine learning projects commonly use data stored in:
- CSV files
- Parquet files
- SQL databases
- Data warehouses
- Data lakes
- APIs

For this exercise, we will generate a synthetic classification dataset using Scikit-learn.

A synthetic dataset allows us to focus on the ML workflow without needing an external data source.

```python
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=2000,
    n_features=5,
    n_informative=4,
    n_redundant=1,
    n_classes=2,
    random_state=42
)

print("Features shape:", X.shape)
print("Target shape:", y.shape)
```

Expected shapes:

```text
Features shape: (2000, 5)
Target shape: (2000,)
```

We have:
- 2,000 samples.
- 5 input features.
- 1 binary target.

---

## 4. Step 2 — Explore the Dataset

Before training a model, we should understand the dataset.

Common activities include:
- Inspecting dataset dimensions.
- Checking missing values.
- Understanding feature distributions.
- Examining target class distribution.
- Identifying unusual values.

Example:

```python
import pandas as pd

feature_names = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "support_calls",
    "contract_type"
]

df = pd.DataFrame(X, columns=feature_names)
df["churn"] = y

print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

print(df["churn"].value_counts())
```

Note: These are synthetic numerical features. The names represent illustrative customer characteristics, not actual telecom records or real-world measurements.

EDA helps us understand whether the data needs additional preprocessing.

---

## 5. Step 3 — Split the Dataset

We must separate training data from test data before fitting preprocessing transformations.

For this project, we will use an 80/20 split.

| Dataset | Percentage |
|---|---:|
| Training | 80% |
| Testing | 20% |

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
```

Expected output:

```text
Training data: (1600, 5)
Testing data: (400, 5)
```

### Why stratify?

Stratified splitting attempts to preserve the proportion of each target class in the training and test datasets.

This is particularly useful for classification problems.

---

## 6. Step 4 — Data Preprocessing

Machine learning algorithms may perform better when numerical features are on comparable scales.

For example:

- Customer tenure may range from 1 to 72.
- Monthly charges may range from 10 to 150.
- Total charges may range from 100 to 10,000.

Standardization transforms numerical features using:

\[
z=\frac{x-\mu}{\sigma}
\]

Where:

- `x` = Original feature value.
- `μ` = Mean of the feature.
- `σ` = Standard deviation.
- `z` = Standardized value.

Scikit-learn provides `StandardScaler` for this purpose.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

### Important: fit_transform vs transform

For training data:

```python
scaler.fit_transform(X_train)
```

The scaler learns the mean and standard deviation from training data and transforms it.

For test data:

```python
scaler.transform(X_test)
```

The same learned statistics are applied to test data.

We must not fit the scaler independently on the test dataset because this can introduce data leakage.

---

## 7. Step 5 — Build a Machine Learning Model

Now we select an algorithm.

Since our objective is binary classification, we can use Logistic Regression.

Logistic Regression estimates the probability of a sample belonging to a particular class.

The logistic function is:

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

The output is a probability between 0 and 1.

A classification threshold is then used to assign a predicted class.

### Create the Model

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)
```

The `max_iter` parameter controls the maximum number of optimization iterations.

---

## 8. Step 6 — Train the Model

Training allows the algorithm to learn patterns from the training data.

```python
model.fit(X_train_scaled, y_train)
```

During training:
1. The model receives training features.
2. It calculates predictions.
3. A loss function measures prediction errors.
4. The optimization algorithm updates model parameters.
5. Training continues until the optimization process stops.

After training, the model has learned its parameters.

---

## 9. Step 7 — Make Predictions

Once training is complete, the model can predict outcomes for unseen data.

### Predict Classes

```python
y_pred = model.predict(X_test_scaled)

print(y_pred[:10])
```

The output contains predicted classes:

```text
[0 1 0 0 1 0 1 0 0 1]
```

### Predict Probabilities

```python
y_prob = model.predict_proba(X_test_scaled)

print(y_prob[:5])
```

Each row contains the estimated probabilities for both classes.

For example:

```text
[[0.85 0.15]
 [0.20 0.80]]
```

The first row represents:
- Probability of class 0 = 0.85
- Probability of class 1 = 0.15

The second row represents:
- Probability of class 0 = 0.20
- Probability of class 1 = 0.80

---

## 10. Step 8 — Evaluate Model Performance

After generating predictions, we evaluate how well the model performs.

### Accuracy

Accuracy measures the proportion of correct predictions.

\[
Accuracy=\frac{Correct\ Predictions}{Total\ Predictions}
\]

### Precision

Precision measures how many predicted positive cases are actually positive.

\[
Precision=\frac{TP}{TP+FP}
\]

### Recall

Recall measures how many actual positive cases the model correctly identifies.

\[
Recall=\frac{TP}{TP+FN}
\]

### F1-Score

F1-score is the harmonic mean of precision and recall.

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

### Implementation

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred))

print("Recall:", recall_score(y_test, y_pred))

print("F1 Score:", f1_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
```

### Understanding the Confusion Matrix

For binary classification:

| | Predicted Negative | Predicted Positive |
|---|---|---|
| Actual Negative | True Negative (TN) | False Positive (FP) |
| Actual Positive | False Negative (FN) | True Positive (TP) |

In a customer churn use case:
- True Positive: A customer who churns is correctly identified.
- True Negative: A customer who stays is correctly identified.
- False Positive: A customer is predicted to churn but stays.
- False Negative: A customer churns but the model predicts they will stay.

The cost of false positives and false negatives should influence how we choose the classification threshold and evaluation metrics.

---

## 11. Step 9 — Hyperparameter Tuning

A model's performance can depend on its hyperparameter configuration.

For Logistic Regression, examples include:
- Regularization strength (`C`).
- Regularization type (`penalty`).
- Solver.

We can use Grid Search to evaluate different configurations.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression

param_grid = {
    "C": [0.01, 0.1, 1, 10, 100]
}

grid_search = GridSearchCV(
    estimator=LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation Score:", grid_search.best_score_)
```

Grid Search:
1. Tries the specified hyperparameter combinations.
2. Evaluates each using cross-validation.
3. Identifies the best-performing configuration.

The test dataset must remain separate from this tuning process.

After selecting the best configuration, we can evaluate the selected model on the test dataset.

---

## 12. Step 10 — Build a Complete Scikit-learn Pipeline

So far, we have performed preprocessing and model training as separate steps.

In production ML engineering, it is better to combine preprocessing and model training into a single pipeline.

A Scikit-learn Pipeline:
- Keeps preprocessing and training together.
- Helps prevent data leakage.
- Ensures consistent transformations.
- Simplifies model deployment.
- Makes the workflow easier to reproduce.

### Implementation

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
```

The pipeline automatically:
1. Fits the scaler using training data.
2. Transforms training data.
3. Trains Logistic Regression.
4. Applies the same scaler to test data.
5. Generates predictions.

We do not need to manually scale the test dataset.

### Important

The pipeline should be fitted using training data only.

For a workflow involving hyperparameter tuning, the entire pipeline can be passed into GridSearchCV so that preprocessing is fitted independently within each cross-validation fold.

---

## 13. Step 11 — Save the Trained Model

After selecting and evaluating a model, we may need to save it for future predictions.

Scikit-learn models can be persisted using Joblib.

```python
import joblib

joblib.dump(
    pipeline,
    "customer_churn_model.pkl"
)

print("Model saved successfully!")
```

The saved artifact contains:
- The fitted StandardScaler.
- The trained Logistic Regression model.
- The preprocessing and prediction workflow.

This is important because inference must use the same preprocessing logic used during training.

---

## 14. Step 12 — Load the Model and Make Predictions

In a production environment, we do not want to retrain the model every time a prediction is requested.

Instead, we load the saved model.

```python
import joblib
import numpy as np

loaded_model = joblib.load(
    "customer_churn_model.pkl"
)

# New customer data
new_customer = np.array([
    [12, 85, 1200, 5, 1]
])

prediction = loaded_model.predict(new_customer)

probability = loaded_model.predict_proba(new_customer)

print("Churn Prediction:", prediction[0])

print("Churn Probability:", probability[0][1])
```

The prediction uses the loaded pipeline, which automatically performs preprocessing before generating the output.

The input must follow the same feature order and schema used during training.

Note: The feature values are synthetic and illustrative.

---

## 15. Step 13 — Model Monitoring

Deploying a model does not mean the work is complete.

A production model must be monitored.

Important monitoring areas include:

### Data Quality

- Missing values.
- Invalid values.
- Schema changes.
- Unexpected feature distributions.

### Model Performance

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Business outcomes.

### Data Drift

Detect changes in the distribution of production input data compared with training data.

### Concept Drift

Detect changes in the relationship between input features and the target.

### Operational Monitoring

- Prediction latency.
- API failures.
- Throughput.
- Resource utilization.

When model performance degrades, retraining or other corrective action may be required.

---

## 16. Complete End-to-End ML Workflow

```text
              Business Problem
                     |
                     v
               Data Collection
                     |
                     v
                 Data Loading
                     |
                     v
              Exploratory Data Analysis
                     |
                     v
                Data Splitting
                     |
                     v
              Preprocessing Pipeline
                     |
                     v
                Model Training
                     |
                     v
              Hyperparameter Tuning
                     |
                     v
                Model Evaluation
                     |
                     v
                Model Selection
                     |
                     v
                Model Saving
                     |
                     v
               Model Deployment
                     |
                     v
              Model Inference
                     |
                     v
              Model Monitoring
                     |
                     v
                Retraining
```

This workflow represents a simplified production-oriented ML development process.

---

## 17. Connection to Data Engineering and Azure

The complete ML workflow has strong connections to Data Engineering.

| ML Activity | Possible Technology |
|---|---|
| Data Ingestion | Azure Data Factory |
| Data Storage | Azure Data Lake Storage |
| Data Processing | Azure Databricks, PySpark |
| Feature Engineering | PySpark, Pandas |
| Model Development | Scikit-learn |
| Experiment Tracking | MLflow |
| Model Packaging | Joblib, Docker |
| Model Serving | FastAPI, Azure Machine Learning |
| Monitoring | Azure Monitor, MLflow |

### Example Production Architecture

1. Azure Data Factory ingests customer data.
2. Azure Databricks processes and cleans the data.
3. Prepared datasets are stored in Delta Lake.
4. An ML training workflow reads the prepared dataset.
5. Scikit-learn trains the model.
6. MLflow tracks experiments and model versions.
7. The selected model is deployed through an API or batch scoring workflow.
8. Predictions are consumed by business applications.
9. Monitoring pipelines track data and model performance.

This is where Data Engineering and ML Engineering work together.

---

## 18. Key Takeaways

1. A complete ML project starts with a clearly defined business problem.
2. Data must be explored and prepared before model training.
3. Training and testing datasets must remain separate.
4. Preprocessing should be fitted using training data only.
5. Scikit-learn Pipelines combine preprocessing and model training.
6. Model performance must be evaluated using appropriate metrics.
7. Hyperparameter tuning should use validation data or cross-validation.
8. The test dataset should be reserved for final evaluation.
9. Joblib can be used to save and load trained Scikit-learn models.
10. A loaded pipeline can make predictions without manually repeating preprocessing.
11. Production models require monitoring and maintenance.
12. Data Engineering provides the foundation for scalable ML systems.

---

## 19. Knowledge Check

**Q1.** Why do we split a dataset into training and testing subsets?

**Q2.** Why should preprocessing be fitted only on training data?

**Q3.** What is the purpose of a Scikit-learn Pipeline?

**Q4.** Why do we save a trained model using Joblib?

**Q5.** What is the difference between model training and model inference?

**Q6.** Why is model monitoring necessary after deployment?

---

## 20. Practical Project — Customer Churn Prediction

Build the complete customer churn classification workflow using Scikit-learn.

### Requirements

1. Generate a synthetic classification dataset.
2. Explore the dataset using Pandas.
3. Split the dataset into training and testing subsets.
4. Create a Scikit-learn Pipeline.
5. Apply StandardScaler.
6. Train Logistic Regression.
7. Evaluate using accuracy, precision, recall and F1-score.
8. Tune the `C` hyperparameter using GridSearchCV.
9. Save the selected pipeline using Joblib.
10. Load the saved pipeline.
11. Generate predictions for new customer records.

### Expected Project Structure

```text
module_01_ml_fundamentals/
│
├── theory/
│   └── 10_end_to_end_machine_learning_workflow.md
│
└── implementations/
    └── 07_end_to_end_ml_workflow.py
```

### Additional Challenge

Extend the project by:

- Comparing Logistic Regression with Random Forest.
- Tracking experiments using MLflow.
- Exposing the saved model through a FastAPI endpoint.
- Creating a simple prediction API.

---

**End of Lesson 10 — End-to-End Machine Learning Workflow**

**End of Module 01 — Machine Learning Fundamentals**