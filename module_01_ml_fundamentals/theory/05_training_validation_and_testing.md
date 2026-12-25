# Lesson 05 — Training, Validation and Testing

## 1. Introduction

A machine learning model must learn from historical data and then demonstrate that it can make reliable predictions on unseen data.

If we train and evaluate a model using exactly the same data, we cannot reliably determine whether it has learned general patterns or simply memorized the training examples.

To address this, datasets are divided into three subsets:

1. Training Dataset
2. Validation Dataset
3. Test Dataset

Each subset has a different purpose in the machine learning development process.

---

## 2. Why Do We Split a Dataset?

Consider a customer churn prediction problem.

We have historical customer data containing:
- Customer age
- Monthly charges
- Contract type
- Tenure
- Whether the customer churned

Our objective is to train a model that predicts whether a customer will leave the company.

If we train the model using all available records and evaluate it using the same records, the evaluation may be misleading.

The model may have memorized patterns specific to the training data.

Instead, we divide the dataset so that the model can be evaluated on records it has not seen during training.

This helps us estimate how well the model generalizes to new data.

---

## 3. Training Dataset

The training dataset is used to teach the model.

During training:
- The model receives input features.
- It generates predictions.
- The predictions are compared with actual targets.
- A loss function measures prediction error.
- An optimization algorithm updates model parameters.

The model learns its parameters using the training data.

Example:

Suppose we have 10,000 customer records.

If we use a 70% training split:

\[
Training\ Samples = 10000 \times 0.70 = 7000
\]

The model learns from these 7,000 records.

---

## 4. Validation Dataset

The validation dataset is used during model development.

It helps us:
- Compare different algorithms.
- Tune hyperparameters.
- Select the best-performing model.
- Monitor overfitting.
- Decide when to stop training.

### Example

Suppose we train three models:

| Model | Validation Accuracy |
|---|---:|
| Logistic Regression | 82% |
| Decision Tree | 78% |
| Random Forest | 88% |

Based on validation performance, Random Forest appears to be the best candidate.

However, validation accuracy alone does not establish the final performance of the model.

The selected model must still be evaluated using the test dataset.

### Important

The validation dataset should not be used to directly update model parameters in the ordinary training process.

Instead, it guides model selection and hyperparameter tuning.

---

## 5. Test Dataset

The test dataset is reserved for final model evaluation.

It provides an estimate of how well the selected model performs on unseen data.

The test dataset should:
- Remain separate from model training.
- Not be repeatedly used for hyperparameter tuning.
- Be evaluated after model selection is complete.

Example:

| Metric | Result |
|---|---:|
| Training Accuracy | 96% |
| Validation Accuracy | 89% |
| Test Accuracy | 88% |

The test accuracy provides an estimate of the model's generalization performance.

A large gap between training and test performance may indicate overfitting.

---

## 6. Common Dataset Splitting Ratios

There is no single mandatory splitting ratio.

The appropriate ratio depends on:
- Dataset size.
- Problem complexity.
- Model selection requirements.
- Class distribution.
- Validation strategy.

Common approaches include:

### 70 / 15 / 15

| Dataset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

### 80 / 10 / 10

| Dataset | Percentage |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Testing | 10% |

### 80 / 20

| Dataset | Percentage |
|---|---:|
| Training | 80% |
| Testing | 20% |

An 80/20 split is often used for simpler workflows where model selection is handled through cross-validation on the training portion.

---

## 7. Understanding Data Leakage

Data leakage occurs when information that would not legitimately be available at prediction time influences model training or evaluation.

Leakage can make a model appear more accurate during development than it will be in production.

### Example 1: Preprocessing Before Splitting

Suppose we standardize the entire dataset before splitting it into training and test sets.

The mean and standard deviation calculated during standardization include information from the test dataset.

This allows information from the test set to influence preprocessing.

Correct approach:
1. Split the dataset.
2. Fit preprocessing transformations using training data only.
3. Apply the fitted transformations to validation and test data.

### Example 2: Target Leakage

Suppose we are building a loan default prediction model.

One feature contains the date on which the loan was eventually declared default.

If that information is not available when the prediction is made, using it as an input feature introduces target leakage.

### Example 3: Time-Based Leakage

Suppose we predict customer churn for January.

Using information from February to train or evaluate the model would introduce future information into the prediction process.

For time-dependent problems, data must be split chronologically.

---

## 8. Stratified Splitting

In classification problems, some classes may occur much less frequently than others.

Example:

| Class | Records |
|---|---:|
| No Fraud | 9,900 |
| Fraud | 100 |
| Total | 10,000 |

A random split may produce training and test datasets with different class proportions.

Stratified splitting attempts to preserve the original class distribution in each subset.

This is especially useful for imbalanced classification problems.

In Scikit-learn, we can use:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
```

---

## 9. Implementing Train-Test Split Using Scikit-learn

We can use Scikit-learn to split a dataset into training and testing subsets.

```python
import numpy as np

from sklearn.model_selection import train_test_split

# Input features
X = np.array([
    [25, 30000, 650],
    [35, 60000, 720],
    [45, 25000, 580],
    [29, 45000, 690],
    [50, 20000, 550],
    [32, 50000, 710],
    [41, 35000, 620],
    [27, 40000, 680],
    [55, 18000, 530],
    [38, 55000, 730]
])

# Target variable
y = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training targets:", y_train.shape)
print("Testing targets:", y_test.shape)
```

Expected shapes:

```text
Training features: (8, 3)
Testing features: (2, 3)

Training targets: (8,)
Testing targets: (2,)
```

The `random_state` parameter makes the split reproducible.

The `stratify` parameter attempts to preserve class proportions.

Note: With very small datasets, stratified splitting may be limited by the number of samples in each class.

---

## 10. Understanding Cross-Validation

When the dataset is small, a single train-validation split may produce an unreliable estimate of model performance.

Cross-validation helps evaluate a model across multiple splits.

### K-Fold Cross-Validation

In K-Fold Cross-Validation:

1. Divide the dataset into K approximately equal-sized folds.
2. Train the model using K-1 folds.
3. Evaluate it using the remaining fold.
4. Repeat until each fold has been used for validation.
5. Calculate the average evaluation score.

Example: 5-Fold Cross-Validation

| Iteration | Training Folds | Validation Fold |
|---|---|---|
| 1 | 2, 3, 4, 5 | 1 |
| 2 | 1, 3, 4, 5 | 2 |
| 3 | 1, 2, 4, 5 | 3 |
| 4 | 1, 2, 3, 5 | 4 |
| 5 | 1, 2, 3, 4 | 5 |

Each fold is used for validation exactly once.

Cross-validation is commonly used for model selection and hyperparameter tuning.

The final test dataset should remain untouched until final evaluation.

For time-series data, use time-aware validation strategies instead of ordinary shuffled K-Fold.

---

## 11. The Complete Dataset Workflow

A typical supervised machine learning workflow:

1. Collect the dataset.
2. Identify input features and target.
3. Split the dataset into training, validation and test subsets.
4. Fit preprocessing transformations on training data.
5. Train the model.
6. Evaluate candidate models using validation data.
7. Tune hyperparameters.
8. Select the final model.
9. Evaluate the selected model on the test dataset.
10. Prepare the model for deployment.

### Workflow Diagram

```text
                 Original Dataset
                        |
                        |
                 Dataset Splitting
                        |
          +-------------+-------------+
          |             |             |
       Training     Validation       Test
          |             |             |
     Train Model    Tune Model    Final Evaluation
          |             |             |
          +-------------+             |
                        |             |
                 Select Final Model   |
                        |             |
                        +-------------+
                              |
                       Final Performance
```

---

## 12. Connection to Production ML Engineering

Dataset splitting and evaluation are not only academic concepts.

They are essential in production ML systems.

Consider an ML workflow built on Azure:

| Component | Responsibility |
|---|---|
| Azure Data Factory | Ingest source data |
| Azure Databricks | Prepare datasets |
| PySpark | Process large-scale data |
| Delta Lake | Store prepared datasets |
| MLflow | Track experiments and metrics |
| Azure Machine Learning | Manage model training and deployment |

A reliable ML engineering workflow must ensure that:
- Training and evaluation datasets are separated correctly.
- Data leakage is prevented.
- Experiments are reproducible.
- Model performance is measured consistently.
- Production data follows the same preprocessing logic used during training.

---

## 13. Key Takeaways

1. Training data is used to learn model parameters.
2. Validation data supports model selection and hyperparameter tuning.
3. Test data is reserved for final evaluation.
4. Evaluating a model on training data alone can produce misleading results.
5. Data leakage can lead to unrealistic performance estimates.
6. Preprocessing transformations should be fitted using training data only.
7. Stratified splitting helps preserve class distributions.
8. Cross-validation evaluates model performance across multiple splits.
9. Time-series data requires chronological or time-aware splitting.
10. A reliable ML workflow must evaluate performance on unseen data.

---

## 14. Knowledge Check

**Q1.** Which dataset is used to train the model?

**Q2.** Which dataset is used for hyperparameter tuning and model selection?

**Q3.** Which dataset should be reserved for final evaluation?

**Q4.** What is data leakage?

**Q5.** Why is stratified splitting useful for classification?

---

## 15. Practical Exercise

Create a dataset containing at least 1,000 samples.

Requirements:

1. Separate input features and target.
2. Split the data into training and testing subsets.
3. Use an 80/20 split.
4. Set `random_state=42`.
5. Print the shapes of all resulting arrays.
6. For a classification dataset, use stratified splitting.
7. Compare the class distributions before and after splitting.

### Additional Challenge

Create a 5-fold cross-validation experiment using Scikit-learn.

Observe:
- The score from each fold.
- The average score.
- Whether performance changes significantly between folds.

---

**End of Lesson 05 — Training, Validation and Testing**