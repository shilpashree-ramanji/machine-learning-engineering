# Lesson 01 — Introduction to Machine Learning

## 1. What is Machine Learning?

Machine Learning (ML) is a branch of Artificial Intelligence (AI) that enables computers to learn patterns from data and make predictions or decisions without being explicitly programmed with every individual rule.

Instead of writing rules manually, we provide the machine with:
- Data
- An algorithm
- A learning objective

The algorithm learns patterns from the data and produces a trained model that can make predictions on new, unseen data.

**Example:**

Suppose we want to predict house prices.

Instead of manually writing rules such as:
- If the house is large, increase the price.
- If the location is premium, increase the price.
- If the house is old, decrease the price.

We provide historical house data containing:
- House size
- Number of bedrooms
- Location
- Age of the property
- Actual selling price

A machine learning algorithm learns the relationship between these features and the house price.

Once trained, the model can predict the price of a new house.

---

## 2. Traditional Programming vs Machine Learning

### Traditional Programming

In traditional programming:

**Input + Rules → Output**

A developer writes explicit instructions that determine the output.

Example:
```python
def calculate_area(length, width):
    return length * width

print(calculate_area(10, 5))
```

Output:
```text
50
```

The developer already knows the rule and explicitly writes it.

### Machine Learning

In machine learning:

**Input Data + Expected Outputs → Learning Algorithm → Trained Model**

The algorithm learns the underlying relationship from examples.

For example, given historical house sizes and prices, the model learns how house size relates to price.

| House Size (sq. ft.) | Price (₹ Lakhs) |
|---:|---:|
| 500 | 25 |
| 800 | 40 |
| 1000 | 50 |
| 1200 | 60 |
| 1500 | 75 |

The model learns a relationship between house size and price and uses it to predict prices for new houses.

---

## 3. Core Components of Machine Learning

### 3.1 Data

Data is the foundation of machine learning.

A model learns patterns from the examples provided during training.

Examples:
- Customer transactions
- Product information
- Images
- Medical records
- Sensor readings
- Website activity

### 3.2 Features (X)

Features are the input variables used by a machine learning model to make predictions.

For a house price prediction model, features might include:
- House size
- Number of bedrooms
- Location
- Property age

Features are commonly represented by `X`.

### 3.3 Target (y)

The target is the value that the model attempts to predict.

For house price prediction:

`y = House Price`

The target is also called the label in many supervised learning problems.

### 3.4 Algorithm

An algorithm is the mathematical procedure used to learn patterns from the training data.

Examples:
- Linear Regression
- Decision Trees
- Random Forest
- Logistic Regression
- K-Means Clustering
- Neural Networks

### 3.5 Model

A model is the learned representation produced after an algorithm is trained using data.

For example, Linear Regression learns coefficients that describe the relationship between input features and the target.

### 3.6 Prediction

Once trained, a model can use new input data to generate predictions.

For example:

Input:
```text
House size = 1800 sq. ft.
```

Prediction:
```text
Estimated price = ₹90 Lakhs
```

---

## 4. How Does a Machine Learning Model Work?

A simplified machine learning process:

1. Collect historical data.
2. Identify input features and target values.
3. Select a suitable algorithm.
4. Train the algorithm using the data.
5. The algorithm learns patterns and relationships.
6. The trained model makes predictions on new data.
7. Evaluate how well the model performs.

The goal is not simply to memorize training examples. The model should learn patterns that generalize to unseen data.

---

## 5. Mathematical Representation of Machine Learning

A machine learning model can be represented as:

\[
\hat{y} = f(X;\theta)
\]

Where:

- `X` = Input features
- `f` = Model or mathematical function
- `θ` = Model parameters learned during training
- `ŷ` = Predicted output

For a simple Linear Regression model:

\[
\hat{y} = wx+b
\]

Where:

- `x` = Input feature
- `w` = Weight (coefficient)
- `b` = Bias (intercept)
- `ŷ` = Predicted value

Example:

\[
Price = 0.05 \times Size
\]

If the house size is 1800 sq. ft.:

\[
Price = 0.05 \times 1800 = 90
\]

Predicted house price = ₹90 Lakhs.

The model learns the weight and bias from the training data rather than requiring us to manually define them.

---

## 6. Real-World Applications of Machine Learning

| Industry | Application |
|---|---|
| Banking | Fraud detection and credit risk prediction |
| Healthcare | Disease prediction and medical image analysis |
| E-commerce | Product recommendations |
| Transportation | Demand and traffic prediction |
| Manufacturing | Predictive maintenance |
| Marketing | Customer segmentation and campaign prediction |
| Cybersecurity | Anomaly and threat detection |

### Applications in Data Engineering

Machine learning works closely with data engineering because ML systems depend on reliable data pipelines.

Examples:

- Building pipelines to collect and prepare training data.
- Cleaning and transforming datasets.
- Generating features from raw data.
- Supporting batch and real-time predictions.
- Monitoring data quality and model inputs.

A data engineering platform can provide the data foundation for machine learning systems.

---

## 7. Important Terminology

| Term | Meaning |
|---|---|
| Dataset | Collection of data used for machine learning |
| Sample | One individual record or observation |
| Feature | Input variable used for prediction |
| Target | Output value the model learns to predict |
| Algorithm | Procedure used to learn patterns |
| Model | Trained result of an algorithm |
| Training | Process of learning from data |
| Prediction | Output generated by a trained model |
| Parameters | Values learned by the model |
| Generalization | Ability to perform well on unseen data |

---

## 8. When Should We Use Machine Learning?

Machine learning is useful when:

- A problem involves patterns that are difficult to express through fixed rules.
- Historical data is available.
- The relationships between inputs and outputs can be learned from examples.
- Predictions or decisions need to improve through learning from data.

Machine learning is not always necessary.

For example, calculating the total price of products using quantity multiplied by unit price is a straightforward programming problem. A machine learning model would add unnecessary complexity.

---

## 9. Key Takeaways

1. Machine Learning is a subset of Artificial Intelligence.
2. ML algorithms learn patterns from data instead of relying entirely on manually written rules.
3. Features (`X`) represent model inputs.
4. Targets (`y`) represent the expected outputs in supervised learning.
5. An algorithm learns from data and produces a trained model.
6. A trained model can make predictions on unseen data.
7. Generalization is more important than simply memorizing training data.
8. Good data engineering is an important foundation for reliable ML systems.

---

## 10. Knowledge Check

**Q1. What is the main difference between traditional programming and machine learning?**

**Q2. In a house price prediction problem, identify the features and target.**

**Q3. What is the difference between an ML algorithm and a trained model?**

**Q4. What does the following equation represent?**

\[
\hat{y}=f(X;\theta)
\]

**Q5. Why is machine learning not necessary for every programming problem?**

---

## 11. Practical Exercise

Consider the following dataset:

| Size (sq. ft.) | Price (₹ Lakhs) |
|---:|---:|
| 500 | 25 |
| 800 | 40 |
| 1000 | 50 |
| 1200 | 60 |
| 1500 | 75 |

Identify:

1. The input feature (`X`).
2. The target (`y`).
3. The number of samples.
4. The machine learning problem type.
5. A possible prediction for a house of 1800 sq. ft.

**Expected observation:** House size and price have a linear relationship in this simplified dataset.

---

**End of Lesson 01 — Introduction to Machine Learning**