# Lesson 08 — Bias, Variance and Generalization

## 1. Introduction

A machine learning model should learn meaningful patterns from training data and perform well on unseen data.

However, models can make different types of errors depending on their complexity and how they learn from data.

Three important concepts help us understand model performance:

1. Bias
2. Variance
3. Generalization

Understanding these concepts helps us select appropriate models, control model complexity and reduce overfitting and underfitting.

---

## 2. What Is Bias?

Bias is the error introduced by simplifying assumptions made by a machine learning model.

A model with high bias may be too simple to capture the underlying relationship in the data.

### Example

Suppose the actual relationship between house size and price is nonlinear.

If we use a simple Linear Regression model to represent a highly nonlinear relationship, the model may not capture the pattern accurately.

This is an example of high bias.

### Characteristics of High Bias

- Model is too simple.
- Cannot capture important patterns.
- Training error is high.
- Validation error is also generally high.
- Often associated with underfitting.

### Example

Suppose a model produces:

| Metric | Error |
|---|---:|
| Training Error | High |
| Validation Error | High |

The model performs poorly even on the data used for training.

This suggests that it has not learned the underlying pattern effectively.

---

## 3. What Is Variance?

Variance measures how sensitive a model's learned predictions are to changes in the training data.

A high-variance model may learn patterns specific to the training dataset, including random noise.

It may perform very well on training data but poorly on unseen data.

### Example

Suppose we use a very deep Decision Tree to predict house prices.

The model may learn:
- Actual relationships between house features and prices.
- Unnecessary patterns specific to individual training samples.
- Random noise in the training dataset.

As a result, the model may perform poorly on new house records.

### Characteristics of High Variance

- Model is excessively complex.
- Highly sensitive to training data.
- Training error is low.
- Validation error is high.
- Often associated with overfitting.

### Example

| Metric | Error |
|---|---:|
| Training Error | Low |
| Validation Error | High |

The model has learned the training dataset too closely and does not generalize well.

---

## 4. Understanding Generalization

Generalization is the ability of a trained machine learning model to perform well on new, unseen data drawn from the intended prediction environment.

A model should not simply memorize its training examples.

It should learn patterns that remain useful when it encounters new observations.

### Example

Suppose we train a house price prediction model using historical house records.

After training, we provide a new house record that was not included in the training dataset.

If the model predicts its price accurately, it demonstrates good generalization.

### Good Generalization

A model with good generalization typically has:

- Low training error.
- Low validation error.
- A relatively small gap between training and validation performance.

However, the exact acceptable gap depends on the problem, dataset and evaluation metric.

---

## 5. Understanding the Bias-Variance Tradeoff

Bias and variance are two important sources of model prediction error.

In general:

- Increasing model complexity can reduce bias.
- Increasing model complexity can increase variance.

The objective is to find a suitable balance.

### Example: Polynomial Regression

Consider predicting house prices using house size.

We experiment with three models:

| Model | Complexity | Expected Behavior |
|---|---|---|
| Degree 1 Polynomial | Low | May underfit |
| Degree 3 Polynomial | Moderate | May capture the underlying pattern |
| Degree 15 Polynomial | High | May overfit |

A simple model may fail to capture important relationships.

An excessively complex model may learn noise.

A suitable model should capture the underlying relationship without memorizing the training dataset.

### Bias-Variance Tradeoff

| Model Behavior | Bias | Variance |
|---|---|---|
| Underfitting | High | Often low |
| Good fit | Balanced | Balanced |
| Overfitting | Often low | High |

These are common patterns, not absolute rules for every model.

---

## 6. Training Error vs Validation Error

Comparing training and validation performance helps diagnose model behavior.

| Training Error | Validation Error | Possible Interpretation |
|---|---|---|
| High | High | Underfitting |
| Low | High | Overfitting |
| Low | Low | Good fit |
| High | Low | Unusual; investigate data splits, sampling or evaluation differences |

### Case 1: Underfitting

The model cannot learn the underlying patterns.

Possible solutions:
- Increase model complexity.
- Add useful features.
- Reduce excessive regularization.
- Improve feature representation.

### Case 2: Overfitting

The model learns the training data too closely.

Possible solutions:
- Reduce model complexity.
- Apply regularization.
- Increase training data.
- Use data augmentation where appropriate.
- Apply cross-validation.
- Use early stopping where supported.

### Case 3: Good Generalization

The model performs well on both training and validation data.

This suggests it has learned useful patterns that extend beyond the training examples.

---

## 7. Model Complexity and Learning Behavior

Model complexity affects how well an algorithm can represent relationships in data.

### Low Complexity

Examples:
- Linear Regression for a simple linear relationship.
- Shallow Decision Trees.
- Neural networks with limited capacity.

Possible issue:
- High bias and underfitting.

### High Complexity

Examples:
- Very deep Decision Trees.
- High-degree Polynomial Regression.
- Large neural networks with insufficient regularization or training data.

Possible issue:
- High variance and overfitting.

The goal is not to always choose the simplest or most complex model.

The goal is to choose a model that performs well on unseen data.

---

## 8. The Bias-Variance Decomposition

For a regression problem, under the standard squared-error framework, expected prediction error can be decomposed into:

\[
Expected\ Error =
Bias^2 + Variance + Irreducible\ Noise
\]

Where:

**Bias²**

Error caused by simplifying assumptions in the model.

**Variance**

Error caused by sensitivity to changes in the training dataset.

**Irreducible Noise**

Random variation in the data that cannot be eliminated by the model.

This decomposition is a conceptual framework for understanding prediction error.

It is not a direct formula for every classification or evaluation setting.

---

## 9. Visualizing Underfitting and Overfitting

Imagine fitting different curves to a dataset.

### Underfitting

A simple straight line may fail to capture a curved relationship.

The model misses important patterns.

### Good Fit

A moderately flexible curve captures the underlying relationship.

It avoids fitting unnecessary noise.

### Overfitting

An excessively complex curve passes very close to individual training observations.

It captures noise and may perform poorly on unseen data.

The ideal model captures the underlying signal rather than every fluctuation in the training dataset.

---

## 10. Practical Experiment Using Polynomial Regression

We can use Scikit-learn to compare models with different polynomial degrees.

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Generate nonlinear data
np.random.seed(42)

X = np.linspace(-3, 3, 100).reshape(-1, 1)

y = (
    0.5 * X[:, 0] ** 2
    + X[:, 0]
    + np.random.normal(0, 1, 100)
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

degrees = [1, 3, 15]

for degree in degrees:

    model = make_pipeline(
        PolynomialFeatures(degree=degree),
        LinearRegression()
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

    print(f"Polynomial Degree: {degree}")
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Testing MSE: {test_mse:.4f}")
    print("-" * 40)
```

### Expected Observations

**Degree 1:**
- May not capture the nonlinear relationship.
- Can produce relatively high training and testing errors.
- May demonstrate underfitting.

**Degree 3:**
- Can capture the underlying quadratic relationship.
- May produce lower training and testing errors.
- May generalize better.

**Degree 15:**
- Can fit the training data excessively closely.
- May produce a larger difference between training and testing error.
- May demonstrate overfitting.

Actual results depend on the random data split and noise.

---

## 11. Connection to Deep Learning and LLMs

Bias and variance are also important in Deep Learning.

### Neural Networks

A neural network with insufficient capacity may fail to learn complex patterns.

A network with excessive capacity and insufficient regularization may overfit its training data.

Techniques such as:
- Dropout
- Weight decay
- Data augmentation
- Early stopping
- More representative training data

can help improve generalization.

### Large Language Models

LLMs have enormous numbers of parameters and are trained on large datasets.

However, having more parameters does not automatically guarantee better generalization.

LLM training requires careful consideration of:
- Training data quality.
- Model capacity.
- Data diversity.
- Regularization.
- Evaluation on held-out data.
- Performance on tasks outside the training examples.

Generalization is a central concern in LLM development and evaluation.

---

## 12. Key Takeaways

1. Bias is associated with simplifying assumptions that can prevent a model from learning important patterns.
2. Variance describes sensitivity to changes in training data.
3. High bias is commonly associated with underfitting.
4. High variance is commonly associated with overfitting.
5. Generalization is the ability to perform well on unseen data.
6. Model complexity influences the bias-variance tradeoff.
7. Training and validation errors help diagnose model behavior.
8. The objective is to balance model complexity and generalization.
9. Regularization and early stopping can help control overfitting.
10. Bias-variance considerations apply to traditional ML, Deep Learning and LLMs.

---

## 13. Knowledge Check

**Q1.** What happens when a model has high bias?

**Q2.** What happens when a model has high variance?

**Q3.** What does generalization mean?

**Q4.** What is the typical effect of increasing model complexity?

---

## 14. Practical Exercise

Run the polynomial regression experiment.

Compare:
- Degree 1
- Degree 3
- Degree 15

Record:
1. Training MSE.
2. Testing MSE.
3. Which model appears to underfit.
4. Which model appears to overfit.
5. Which model demonstrates the best generalization.

### Additional Challenge

Plot the predictions of all three polynomial models against the original dataset.

Observe how model complexity changes the fitted curve.

---

**End of Lesson 08 — Bias, Variance and Generalization**