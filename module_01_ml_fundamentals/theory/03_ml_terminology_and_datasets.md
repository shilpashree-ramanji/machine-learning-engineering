# Lesson 03 — Machine Learning Terminology and Datasets

## 1. Introduction

Before building machine learning models, it is important to understand how data is represented, organized and used during the learning process.

Machine learning models learn from datasets. Understanding dataset structure and terminology helps us prepare data correctly, train models effectively and evaluate their performance.

This lesson covers:

- Dataset
- Samples and observations
- Features and targets
- Feature vectors
- Labels
- Training, validation and test datasets
- Structured and unstructured data
- Data representation using Python and NumPy

---

## 2. What is a Dataset?

A dataset is a collection of data used to train, validate or test a machine learning model.

A typical tabular dataset contains:
- Rows representing individual observations.
- Columns representing variables or features.
- A target column in supervised learning problems.

### Example: Customer Loan Dataset

| Customer ID | Age | Salary (₹) | Credit Score | Loan Default |
|---|---:|---:|---:|---|
| C001 | 25 | 30000 | 650 | No |
| C002 | 35 | 60000 | 720 | No |
| C003 | 45 | 25000 | 580 | Yes |
| C004 | 29 | 45000 | 690 | No |
| C005 | 50 | 20000 | 550 | Yes |

In this dataset:
- Each row represents one customer.
- Each column represents an attribute.
- Age, salary and credit score are potential input features.
- Loan Default is the target variable.
- Customer ID is an identifier, not normally a useful predictive feature.

---

## 3. Samples and Observations

A sample is one individual record or observation in a dataset.

For example:

| Customer ID | Age | Salary | Loan Default |
|---|---:|---:|---|
| C001 | 25 | 30000 | No |

This row represents one sample.

If a dataset contains 10,000 customer records, it has 10,000 samples.

Other commonly used terms include:
- Observation
- Record
- Instance
- Data point

These terms are often used interchangeably depending on the context.

---

## 4. Features (X)

Features are the input variables used by a machine learning model to learn patterns and make predictions.

For the customer loan dataset, possible features are:

- Age
- Salary
- Credit Score

Features are commonly represented by the symbol `X`.

For a dataset with three features:

\[
X =
\begin{bmatrix}
25 & 30000 & 650 \\
35 & 60000 & 720 \\
45 & 25000 & 580 \\
29 & 45000 & 690 \\
50 & 20000 & 550
\end{bmatrix}
\]

The shape of this feature matrix is:

\[
X.shape = (5,3)
\]

This means:
- 5 samples
- 3 features

### Important

An identifier such as Customer ID should not automatically be treated as a predictive feature.

A feature should provide useful information for the prediction task. Feature selection and feature engineering help determine which variables are appropriate.

---

## 5. Target Variable (y)

The target variable is the value that a supervised machine learning model attempts to predict.

It is commonly represented by `y`.

For the customer loan dataset:

\[
y = [0,0,1,0,1]
\]

Here:
- `0` = No loan default
- `1` = Loan default

The model learns the relationship between the input features and target values.

### Feature vs Target

| Feature (X) | Target (y) |
|---|---|
| Age | Loan Default |
| Salary | Loan Default |
| Credit Score | Loan Default |

The same variable may be a feature in one problem and a target in another, depending on the objective.

---

## 6. Feature Vector

A feature vector is a collection of feature values representing a single sample.

For example, customer C001 has:

\[
X_1 = [25,30000,650]
\]

This is one feature vector containing:
- Age = 25
- Salary = 30000
- Credit Score = 650

For a dataset containing five samples and three features:

\[
X \in \mathbb{R}^{5 \times 3}
\]

This represents a matrix with five rows and three columns.

---

## 7. Labels

A label is the known output or category associated with a sample in supervised learning.

Examples:
- Spam / Not Spam
- Fraud / Not Fraud
- Default / No Default
- Cat / Dog

In classification, labels generally represent categories.

In regression, the target is a continuous numerical value.

The terms target and label are sometimes used interchangeably, although label is more commonly associated with classification.

---

## 8. Training, Validation and Test Datasets

A dataset is commonly divided into three subsets.

### 8.1 Training Dataset

The training dataset is used to train the model.

The algorithm learns model parameters by identifying patterns in this data.

### 8.2 Validation Dataset

The validation dataset is used during model development to:
- Compare different models.
- Tune hyperparameters.
- Select the best model.
- Monitor overfitting.

### 8.3 Test Dataset

The test dataset is reserved for final evaluation.

It helps estimate how well the selected model performs on unseen data.

### Example

Suppose we have 10,000 customer records.

| Dataset | Percentage | Number of Records |
|---|---:|---:|
| Training | 70% | 7,000 |
| Validation | 15% | 1,500 |
| Testing | 15% | 1,500 |
| Total | 100% | 10,000 |

The exact split depends on dataset size, problem type and validation strategy.

### Important Rules

- Do not train the model using the test dataset.
- Do not repeatedly tune the model based on test performance.
- Perform preprocessing using training data and apply the learned transformations to validation and test data.
- For classification, stratified splitting can preserve class proportions.
- For time-series data, use chronological splitting rather than randomly shuffling future and past observations.

---

## 9. Types of Data Used in Machine Learning

### 9.1 Structured Data

Structured data follows a defined schema and is commonly stored in rows and columns.

Examples:
- SQL tables
- CSV files
- Excel spreadsheets
- Relational databases

Example:

| Employee ID | Department | Salary |
|---|---|---:|
| E001 | Engineering | 90000 |
| E002 | Finance | 75000 |

Structured data is commonly used in traditional machine learning workflows.

### 9.2 Unstructured Data

Unstructured data does not follow a fixed tabular schema.

Examples:
- Text documents
- Images
- Audio recordings
- Videos
- PDFs

Unstructured data is widely used in deep learning and Generative AI applications.

### 9.3 Semi-Structured Data

Semi-structured data does not follow a strict relational table format but contains organizational elements such as keys, tags or metadata.

Examples:
- JSON
- XML
- Log files
- Event records

Example JSON:

```json
{
  "customer_id": "C001",
  "age": 25,
  "salary": 30000,
  "default": false
}
```

---

## 10. Representing Machine Learning Data Using Python

Machine learning libraries commonly represent datasets using NumPy arrays or Pandas DataFrames.

### Example 1: Using NumPy

```python
import numpy as np

# Input features
X = np.array([
    [25, 30000, 650],
    [35, 60000, 720],
    [45, 25000, 580],
    [29, 45000, 690],
    [50, 20000, 550]
])

# Target variable
y = np.array([0, 0, 1, 0, 1])

print("Features:")
print(X)

print("Target:")
print(y)

print("Dataset shape:", X.shape)
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
```

Expected output:

```text
Dataset shape: (5, 3)
Number of samples: 5
Number of features: 3
```

### Example 2: Using Pandas

```python
import pandas as pd

data = {
    "age": [25, 35, 45, 29, 50],
    "salary": [30000, 60000, 25000, 45000, 20000],
    "credit_score": [650, 720, 580, 690, 550],
    "loan_default": [0, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df[["age", "salary", "credit_score"]]
y = df["loan_default"]

print(df)
print("Features shape:", X.shape)
print("Target shape:", y.shape)
```

Expected shapes:

```text
Features shape: (5, 3)
Target shape: (5,)
```

---

## 11. Understanding Dataset Dimensions

Dataset dimensions help us understand the structure of machine learning input data.

For a feature matrix:

\[
X \in \mathbb{R}^{m \times n}
\]

Where:
- `m` = Number of samples.
- `n` = Number of features.

For example:

\[
X.shape = (1000,5)
\]

This means:
- 1,000 observations.
- 5 input features.

The target array for a single-output supervised learning problem generally contains one target value per sample:

\[
y.shape = (1000,)
\]

Understanding shapes is important because machine learning algorithms expect data in specific formats.

---

## 12. Connection to Data Engineering

Machine learning datasets are often built using data engineering pipelines.

A typical flow:

1. Extract raw data from source systems.
2. Validate and clean the data.
3. Transform raw records into model-ready features.
4. Separate features and target.
5. Create training, validation and test datasets.
6. Make the prepared datasets available to the ML training process.

### Example Using an Azure Data Platform

| Data Engineering Component | ML Data Preparation Activity |
|---|---|
| Azure Data Factory | Ingest source data |
| Azure Databricks | Clean and transform datasets |
| PySpark | Feature preparation at scale |
| Delta Lake | Store prepared datasets |
| MLflow | Track experiments and model versions |

This is where data engineering and machine learning engineering connect.

---

## 13. Key Takeaways

1. A dataset is a collection of samples or observations.
2. Each row generally represents one sample.
3. Features (`X`) are input variables.
4. Target (`y`) is the output a supervised model predicts.
5. A feature vector represents one sample's feature values.
6. Labels represent known outputs, particularly in classification.
7. Training data is used to learn model parameters.
8. Validation data supports model selection and tuning.
9. Test data is reserved for final evaluation.
10. Machine learning can use structured, semi-structured and unstructured data.
11. NumPy arrays and Pandas DataFrames are common ways to represent ML datasets.
12. Dataset shape is commonly represented as `(number of samples, number of features)`.

---

## 14. Knowledge Check

**Q1.** In a customer loan default dataset, which of the following is an example of a feature?

**Q2.** A dataset contains 500 records and 6 input features. What is the shape of its feature matrix?

**Q3.** What is the primary purpose of a validation dataset?

**Q4.** Which dataset should be reserved for final model evaluation?

**Q5.** What is the difference between a feature and a target?

---

## 15. Practical Exercise

Create a small customer loan dataset using NumPy.

Requirements:

1. Create a feature matrix with 5 samples and 3 features.
2. Create a target array with 5 labels.
3. Print the feature matrix.
4. Print the target array.
5. Display the dataset shape.
6. Display the number of samples.
7. Display the number of features.
8. Create a Pandas DataFrame containing the same dataset.

**Expected outcome:** You should be comfortable identifying features, targets, samples and dataset dimensions before moving into model training.

---

**End of Lesson 03 — Machine Learning Terminology and Datasets**