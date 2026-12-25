# Lesson 07 — Parameters vs Hyperparameters

## 1. Introduction

Machine learning models use different values to control how they learn and make predictions.

These values are broadly divided into two categories:

1. Model Parameters
2. Model Hyperparameters

Although the terms sound similar, they serve different purposes.

- **Parameters** are learned automatically by the model during training.
- **Hyperparameters** are configuration values selected before or during the model development process to control how training happens.

Understanding this distinction is important for training, tuning and optimizing machine learning models.

---

## 2. What Are Model Parameters?

Model parameters are internal values that a machine learning algorithm learns from training data.

They determine how the model maps input features to predictions.

The training process adjusts these values to minimize the loss function.

### Example: Linear Regression

A simple Linear Regression model is represented as:

\[
\hat{y}=wx+b
\]

Where:

- `x` = Input feature
- `w` = Weight or coefficient
- `b` = Bias or intercept
- `ŷ` = Predicted output

Here, `w` and `b` are model parameters.

The model learns their values during training.

### Example

Suppose we have:

| House Size (100 sq. ft.) | Price (₹ Lakhs) |
|---:|---:|
| 5 | 25 |
| 8 | 40 |
| 10 | 50 |
| 12 | 60 |
| 15 | 75 |

After training, the model may learn:

\[
w=5,\quad b=0
\]

The learned equation becomes:

\[
\hat{y}=5x+0
\]

For a house size of 18 units:

\[
\hat{y}=5(18)=90
\]

Predicted price = ₹90 Lakhs.

### Examples of Parameters

| Model | Parameters |
|---|---|
| Linear Regression | Coefficients and intercept |
| Logistic Regression | Weights and bias |
| Decision Tree | Split features, thresholds and tree structure |
| Neural Network | Weights and biases |
| Random Forest | Learned parameters and structures of individual trees |

The exact meaning of parameters depends on the algorithm.

---

## 3. What Are Hyperparameters?

Hyperparameters are configuration values that control the model's training process or structure.

They are not typically learned directly by minimizing the training loss.

Instead, they are selected by the developer or tuned through a model selection process.

### Examples

| Hyperparameter | Purpose |
|---|---|
| Learning Rate | Controls the size of parameter updates |
| Number of Epochs | Controls how many times training data is processed |
| Batch Size | Number of samples used per training update |
| Maximum Tree Depth | Controls the maximum depth of a decision tree |
| Number of Estimators | Number of trees in an ensemble |
| Regularization Strength | Controls the penalty applied to model complexity |
| Number of Neighbors (K) | Number of neighbors used by KNN |

### Example: Decision Tree

A Decision Tree can be configured with:

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=10,
    random_state=42
)
```

Here:

- `max_depth=5` controls tree depth.
- `min_samples_split=10` specifies the minimum number of samples required to split an internal node.
- `random_state=42` controls randomness where applicable.

These are hyperparameters.

The model learns its decision structure from the training data.

---

## 4. Parameters vs Hyperparameters

| Aspect | Parameters | Hyperparameters |
|---|---|---|
| Meaning | Internal values learned by the model | Configuration values controlling training or model structure |
| How obtained | Learned during training | Selected or tuned by developers |
| When determined | Updated during training | Usually set before training or selected during model development |
| Purpose | Determine predictions | Control learning behavior or model complexity |
| Examples | Weights, bias, coefficients | Learning rate, batch size, tree depth |

### Simple Analogy

Imagine teaching a student.

- Parameters represent what the student has learned.
- Hyperparameters represent the learning conditions, such as study duration and learning strategy.

The learning conditions influence how effectively the student learns, while the knowledge acquired represents the learned parameters.

---

## 5. Understanding Hyperparameter Tuning

Hyperparameter tuning is the process of finding suitable hyperparameter values that improve model performance.

Different hyperparameter settings can produce different models.

The objective is to find a configuration that performs well on validation data and generalizes to unseen data.

### Example

Suppose we are training a Decision Tree classifier.

We experiment with different values of `max_depth`.

| Max Depth | Training Accuracy | Validation Accuracy |
|---:|---:|---:|
| 2 | 78% | 76% |
| 4 | 86% | 83% |
| 6 | 94% | 87% |
| 10 | 99% | 81% |

Observations:

- A shallow tree may underfit.
- Increasing depth may improve performance initially.
- An excessively deep tree may overfit.
- Depth 6 gives the best validation accuracy in this example.

This illustrates why hyperparameter tuning is important.

---

## 6. Common Hyperparameter Tuning Techniques

### 6.1 Manual Search

Developers manually select values and compare model performance.

Example:

```python
max_depth = 3
max_depth = 5
max_depth = 7
```

This approach is simple but can become inefficient for large search spaces.

### 6.2 Grid Search

Grid Search tests every combination of values specified in a predefined parameter grid.

Example:

```python
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(random_state=42)

param_grid = {
    "max_depth": [3, 5, 7],
    "min_samples_split": [2, 5, 10]
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy"
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best Score:", grid_search.best_score_)
```

Grid Search evaluates all specified combinations using cross-validation.

### 6.3 Random Search

Random Search samples combinations from the specified hyperparameter search space.

It can be more efficient than Grid Search when:
- Many hyperparameters are involved.
- The search space is large.
- Only a limited number of experiments can be run.

Example:

```python
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(random_state=42)

param_distributions = {
    "n_estimators": [50, 100, 200, 300],
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10]
}

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_distributions,
    n_iter=10,
    cv=5,
    scoring="accuracy",
    random_state=42
)

random_search.fit(X_train, y_train)

print("Best Parameters:", random_search.best_params_)
print("Best Score:", random_search.best_score_)
```

### 6.4 Bayesian Optimization

Bayesian Optimization uses information from previous experiments to decide which hyperparameter configuration to evaluate next.

Instead of testing configurations randomly or exhaustively, it attempts to explore promising regions of the search space efficiently.

It is useful when individual model training experiments are expensive.

---

## 7. Why Hyperparameter Tuning Matters

Hyperparameter tuning can help:

1. Improve validation performance.
2. Reduce overfitting.
3. Reduce underfitting.
4. Improve model generalization.
5. Balance model complexity and performance.
6. Reduce unnecessary training costs.

However, tuning does not guarantee improved performance on unseen data.

The test dataset should remain separate from the tuning process.

---

## 8. Parameters and Hyperparameters in Deep Learning

Deep Learning models contain a large number of learned parameters.

For example, a neural network may contain millions or billions of weights and biases.

### Parameters

- Weights
- Biases

These are learned through training using backpropagation and optimization algorithms.

### Hyperparameters

- Learning rate
- Batch size
- Number of epochs
- Number of layers
- Number of neurons per layer
- Optimizer choice
- Dropout rate
- Weight decay

These configuration choices influence how the neural network learns.

### Connection to LLMs

Large Language Models also contain billions of learned parameters.

For example:
- Transformer attention weights
- Feed-forward network weights
- Embedding parameters
- Normalization parameters

LLM training also involves hyperparameters such as:
- Learning rate
- Batch size
- Training steps
- Optimizer
- Weight decay
- Warm-up steps

The learned parameters define the trained model, while hyperparameters influence the training process.

---

## 9. Practical Implementation Using Scikit-learn

Let's compare Decision Tree models with different hyperparameter values.

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Generate dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Experiment with different tree depths
for depth in [2, 4, 6, 10, None]:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    print(f"Max Depth: {depth}")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print("-" * 40)
```

### Expected Observations

- A very shallow tree may underfit.
- Increasing depth can improve training accuracy.
- A very deep tree may memorize training data.
- Test accuracy may decrease when overfitting occurs.

The exact scores depend on the dataset and model configuration.

Note: In a proper model selection workflow, hyperparameters should be selected using validation data or cross-validation. The test set should be used only for final evaluation.

---

## 10. Key Takeaways

1. Parameters are learned automatically during model training.
2. Hyperparameters control the training process or model structure.
3. Weights and biases are examples of model parameters.
4. Learning rate, batch size and tree depth are examples of hyperparameters.
5. Hyperparameter tuning searches for configurations that improve model performance.
6. Grid Search evaluates all specified combinations.
7. Random Search samples configurations from the search space.
8. Bayesian Optimization uses previous experiment results to guide future trials.
9. Hyperparameter tuning should use validation data or cross-validation.
10. The test dataset must remain separate from model tuning.
11. Deep Learning and LLMs also have learned parameters and training hyperparameters.

---

## 11. Knowledge Check

**Q1.** What is the main difference between model parameters and hyperparameters?

**Q2.** In Linear Regression, which values are learned during training?

**Q3.** Is learning rate a parameter or a hyperparameter?

**Q4.** What is the purpose of Grid Search?

**Q5.** Why should we avoid using the test dataset for hyperparameter tuning?

---

## 12. Practical Exercise

Implement a Decision Tree experiment using Scikit-learn.

Requirements:

1. Generate a classification dataset using `make_classification`.
2. Split it into training and testing datasets.
3. Train Decision Trees with different `max_depth` values.
4. Record training accuracy.
5. Record test accuracy.
6. Compare model performance.
7. Identify possible underfitting and overfitting behavior.

### Additional Challenge

Implement `GridSearchCV` to find a suitable combination of:

- `max_depth`
- `min_samples_split`
- `min_samples_leaf`

Compare the selected configuration with your manual experiments.

---

**End of Lesson 07 — Parameters vs Hyperparameters**