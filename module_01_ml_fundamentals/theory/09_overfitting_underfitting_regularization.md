# Lesson 09 — Overfitting, Underfitting and Regularization

## 1. Introduction

A machine learning model should learn meaningful patterns from training data and perform well on unseen data.

However, two common problems can affect model performance:

1. Underfitting
2. Overfitting

Regularization is one of the techniques used to control model complexity and reduce overfitting.

This lesson covers:
- Underfitting
- Overfitting
- Bias and variance
- Regularization
- L1 Regularization (Lasso)
- L2 Regularization (Ridge)
- Early stopping
- Data leakage

---

## 2. What Is Underfitting?

Underfitting occurs when a machine learning model is too simple to capture the underlying patterns in the training data.

The model fails to learn important relationships.

### Example

Suppose house prices have a nonlinear relationship with house size and other property characteristics.

If we use a model that is too simple to represent this relationship, it may consistently produce inaccurate predictions.

### Characteristics

- High training error.
- High validation error.
- High bias.
- Model complexity is insufficient.
- Poor performance on both training and unseen data.

### Possible Solutions

1. Increase model complexity.
2. Add useful features.
3. Improve feature engineering.
4. Reduce excessive regularization.
5. Train the model sufficiently.

---

## 3. What Is Overfitting?

Overfitting occurs when a model learns the training data too closely, including noise and random variations.

The model performs very well on training data but poorly on unseen data.

### Example

Imagine training a very deep Decision Tree on a small customer dataset.

The model may memorize individual customer records rather than learning general patterns.

When new customers are introduced, its predictions may be inaccurate.

### Characteristics

- Very low training error.
- High validation error.
- High variance.
- Excessive model complexity relative to the available data.
- Poor generalization.

### Possible Solutions

1. Reduce model complexity.
2. Apply regularization.
3. Increase the amount of representative training data.
4. Use cross-validation.
5. Apply early stopping where supported.
6. Remove irrelevant or leakage-prone features.

---

## 4. Underfitting vs Overfitting

| Aspect | Underfitting | Overfitting |
|---|---|---|
| Model Complexity | Too low | Often too high |
| Training Error | High | Low |
| Validation Error | High | High |
| Bias | High | Often low |
| Variance | Often low | High |
| Generalization | Poor | Poor |
| Main Problem | Fails to learn patterns | Learns training noise |

### Ideal Model

A well-performing model should:
- Learn the important relationships in the data.
- Avoid memorizing random noise.
- Have low training error.
- Have low validation error.
- Generalize well to new observations.

---

## 5. Understanding Regularization

Regularization is a technique used to control model complexity by adding a penalty to the model's objective function.

It discourages overly complex models and can reduce overfitting.

### Standard Loss Function

For Linear Regression, Mean Squared Error is:

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

The model attempts to minimize this loss.

### Regularized Objective

Regularization adds a penalty term:

\[
Regularized\ Loss = MSE + \lambda \times Penalty
\]

Where:
- `MSE` = Prediction error.
- `λ` = Regularization strength.
- `Penalty` = A measure related to model coefficients.

The model now balances prediction accuracy with coefficient size.

A larger regularization strength generally applies a stronger penalty.

---

## 6. L1 Regularization — Lasso

L1 Regularization is also called Lasso Regression.

It adds the absolute values of model coefficients to the loss function.

### Mathematical Representation

\[
L1\ Loss = MSE + \lambda\sum_{j=1}^{p}|w_j|
\]

Where:
- `MSE` = Mean Squared Error.
- `λ` = Regularization strength.
- `w_j` = Model coefficient.
- `p` = Number of features.

### Characteristics

1. Penalizes the absolute values of coefficients.
2. Can shrink some coefficients exactly to zero.
3. Can perform implicit feature selection.
4. Produces sparse models in suitable conditions.

### Example

Suppose a model has five coefficients:

Before regularization:

```text
[2.5, 1.8, 0.9, 0.4, 0.2]
```

After applying L1 regularization, an illustrative result could be:

```text
[2.1, 1.2, 0.0, 0.0, 0.0]
```

Some coefficients have become zero.

This means the corresponding features are not contributing to the fitted model through those coefficients.

The exact result depends on the dataset and regularization strength.

### When Is L1 Useful?

- When many features may be irrelevant.
- When feature selection is desirable.
- When a sparse and simpler model is preferred.

---

## 7. L2 Regularization — Ridge

L2 Regularization is also called Ridge Regression.

It adds the squared values of model coefficients to the loss function.

### Mathematical Representation

\[
L2\ Loss = MSE + \lambda\sum_{j=1}^{p}w_j^2
\]

### Characteristics

1. Penalizes squared coefficient values.
2. Shrinks coefficients toward zero.
3. Usually does not make coefficients exactly zero.
4. Helps control large coefficient values.
5. Can improve model stability when features are correlated.

### Example

Before regularization:

```text
[2.5, 1.8, 0.9, 0.4, 0.2]
```

After applying L2 regularization, an illustrative result could be:

```text
[1.9, 1.3, 0.7, 0.3, 0.1]
```

The coefficients become smaller but generally remain nonzero.

### When Is L2 Useful?

- When many features contribute to prediction.
- When large coefficients need to be controlled.
- When reducing sensitivity to correlated features is important.

---

## 8. L1 vs L2 Regularization

| Aspect | L1 (Lasso) | L2 (Ridge) |
|---|---|---|
| Penalty | Absolute coefficient values | Squared coefficient values |
| Effect | Can make coefficients zero | Shrinks coefficients toward zero |
| Feature Selection | Can produce sparse models | Usually retains all features |
| Useful For | Sparse feature selection | Coefficient shrinkage and stability |

### Elastic Net

Elastic Net combines L1 and L2 regularization.

It is useful when we want a combination of:
- Sparse feature selection.
- Coefficient shrinkage.
- More stable behavior with correlated features.

---

## 9. Understanding Regularization Strength (Lambda)

The regularization strength is represented by `λ`.

It controls how strongly the model penalizes large coefficients.

### Low Regularization Strength

- Weak penalty.
- Model coefficients are less restricted.
- Overfitting may remain.

### High Regularization Strength

- Strong penalty.
- Coefficients are pushed toward smaller values.
- The model may become too simple and underfit.

### Suitable Regularization Strength

The objective is to find a value that balances prediction error and model complexity.

The regularization strength is a hyperparameter and should be selected using validation data or cross-validation.

---

## 10. Early Stopping

Early stopping is a technique that stops model training when validation performance stops improving.

It helps prevent unnecessary training and can reduce overfitting.

### Example

Suppose we observe:

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
| 1 | 0.80 | 0.85 |
| 5 | 0.50 | 0.55 |
| 10 | 0.30 | 0.35 |
| 15 | 0.15 | 0.25 |
| 20 | 0.08 | 0.30 |
| 25 | 0.04 | 0.40 |

Training loss continues decreasing.

However, validation loss starts increasing after reaching its minimum.

This suggests that the model may be overfitting.

Early stopping can stop training based on validation performance, often with a patience setting that allows a few epochs without improvement.

---

## 11. Data Leakage

Data leakage occurs when information that would not legitimately be available at prediction time influences model training or evaluation.

It can result in unrealistically good performance during development.

### Example 1: Preprocessing Leakage

Incorrect approach:

1. Standardize the entire dataset.
2. Split the dataset into training and test sets.

The scaling statistics have been calculated using both training and test data.

Correct approach:

1. Split the dataset.
2. Fit the scaler using training data only.
3. Transform training data.
4. Apply the same fitted scaler to test data.

### Example 2: Target Leakage

Suppose we predict whether a customer will default on a loan.

If we use a feature containing the final default status or information generated after default, the model receives information that would not be available at prediction time.

This is target leakage.

### Preventing Data Leakage

- Split data before fitting preprocessing transformations.
- Use Scikit-learn Pipelines.
- Avoid features that reveal future outcomes.
- Use time-aware splitting for time-dependent problems.
- Keep the test dataset separate from model tuning.

---

## 12. Practical Implementation — Ridge and Lasso Regression

We can compare ordinary Linear Regression, Ridge Regression and Lasso Regression using Scikit-learn.

```python
import numpy as np

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

# Generate regression dataset
X, y = make_regression(
    n_samples=1000,
    n_features=20,
    n_informative=10,
    noise=20,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=10),

    "Lasso Regression": Lasso(alpha=0.1, max_iter=10000)
}

for name, estimator in models.items():

    model = make_pipeline(
        StandardScaler(),
        estimator
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_mse = mean_squared_error(
        y_train,
        train_predictions
    )

    test_mse = mean_squared_error(
        y_test,
        test_predictions
    )

    print(f"\n{name}")
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Testing MSE: {test_mse:.4f}")

    # Inspect coefficients
    coefficients = model.named_steps[
        list(model.named_steps.keys())[-1]
    ].coef_

    print("Coefficients:", coefficients)

    if name == "Lasso Regression":
        print(
            "Number of zero coefficients:",
            np.sum(coefficients == 0)
        )
```

### Expected Observations

**Linear Regression**
- Fits the data without an explicit regularization penalty.
- Can produce large coefficients when the data is noisy or features are correlated.

**Ridge Regression**
- Shrinks coefficients.
- May improve stability and test performance.

**Lasso Regression**
- Can shrink some coefficients to exactly zero.
- May perform feature selection.

The actual results depend on the generated dataset and regularization settings.

---

## 13. Connection to Deep Learning and LLMs

Regularization is also important in Deep Learning.

Common techniques include:

### Dropout

Randomly disables selected neurons during training to reduce dependence on particular network pathways.

### Weight Decay

Penalizes large weights during optimization. It is commonly associated with L2-style regularization.

### Early Stopping

Stops training when validation performance no longer improves.

### Data Augmentation

Creates modified training examples to improve robustness and reduce overfitting.

In LLM training, techniques such as weight decay, dropout in applicable architectures and careful data management help control training behavior.

However, LLM generalization also depends heavily on training data quality, model architecture, evaluation and training methodology.

---

## 14. Key Takeaways

1. Underfitting occurs when a model is too simple to learn important patterns.
2. Overfitting occurs when a model learns training data too closely, including noise.
3. Underfitting is commonly associated with high bias.
4. Overfitting is commonly associated with high variance.
5. Regularization controls model complexity by adding a penalty to the training objective.
6. L1 regularization is also called Lasso.
7. L1 can shrink coefficients exactly to zero.
8. L2 regularization is also called Ridge.
9. L2 shrinks coefficients toward zero.
10. Elastic Net combines L1 and L2 penalties.
11. Early stopping uses validation performance to determine when to stop training.
12. Data leakage can produce misleading model performance.
13. Regularization and generalization techniques are important in traditional ML and Deep Learning.

---

## 15. Knowledge Check

**Q1.** A model has high training error and high validation error. What is the likely problem?

**Q2.** Which regularization technique can shrink coefficients exactly to zero?

**Q3.** What is the purpose of early stopping?

**Q4.** What is data leakage?

---

## 16. Practical Exercise

Run the Ridge and Lasso experiment.

Compare:
- Linear Regression.
- Ridge Regression with `alpha=10`.
- Lasso Regression with `alpha=0.1`.

Record:
1. Training MSE.
2. Testing MSE.
3. Learned coefficients.
4. Number of zero coefficients produced by Lasso.
5. Whether regularization improved test performance.

### Additional Challenge

Experiment with different regularization strengths:

**Ridge:**
- `alpha=0.1`
- `alpha=1`
- `alpha=10`
- `alpha=100`

**Lasso:**
- `alpha=0.001`
- `alpha=0.01`
- `alpha=0.1`
- `alpha=1`

Observe how increasing regularization strength changes the coefficients and model performance.

---

**End of Lesson 09 — Overfitting, Underfitting and Regularization**