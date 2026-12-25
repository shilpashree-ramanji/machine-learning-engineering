# Lesson 02 — Types of Machine Learning

## 1. Introduction

Machine Learning algorithms can be categorized based on how they learn from data and the type of feedback they receive.

The four major categories are:

1. Supervised Learning
2. Unsupervised Learning
3. Semi-Supervised Learning
4. Reinforcement Learning

Understanding these categories is important because the type of problem and available data determine which learning approach is appropriate.

---

## 2. Supervised Learning

Supervised Learning is a machine learning approach in which a model learns from labeled data.

Labeled data contains:
- Input features (`X`)
- Expected output or target (`y`)

The model learns the relationship between the input and output using historical examples.

### How it works

1. Provide input data and corresponding labels.
2. The algorithm learns patterns from the examples.
3. The model makes predictions for new inputs.
4. Compare predictions with actual outputs to evaluate performance.

### Example: House Price Prediction

| House Size (sq. ft.) | Actual Price (₹ Lakhs) |
|---:|---:|
| 500 | 25 |
| 800 | 40 |
| 1000 | 50 |
| 1200 | 60 |
| 1500 | 75 |

The model learns how house size relates to house price.

After training, it can predict the price of a house with a size of 1800 sq. ft.

### Types of Supervised Learning

#### 2.1 Regression

Regression predicts a continuous numerical value.

Examples:
- House price prediction
- Sales forecasting
- Temperature prediction
- Revenue prediction

Common algorithms:
- Linear Regression
- Decision Tree Regression
- Random Forest Regression
- Gradient Boosting Regression

Example:

```text
Input: House size = 1800 sq. ft.
Output: Predicted price = ₹90 Lakhs
```

#### 2.2 Classification

Classification predicts a category or class label.

Examples:
- Spam or not spam
- Fraudulent or legitimate transaction
- Customer churn or no churn
- Disease positive or negative

Common algorithms:
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- Naive Bayes

Example:

```text
Input: Email content
Output: Spam
```

### Regression vs Classification

| Aspect | Regression | Classification |
|---|---|---|
| Prediction | Continuous value | Category or class |
| Output | Number | Label |
| Example | House price | Spam detection |
| Common metric | MAE, MSE, RMSE | Accuracy, Precision, Recall, F1 |

---

## 3. Unsupervised Learning

Unsupervised Learning is a machine learning approach in which the model learns from unlabeled data.

The dataset contains input features (`X`) but does not contain known target labels (`y`).

The algorithm identifies hidden patterns, structures, relationships or groups in the data.

### How it works

1. Provide data without labels.
2. The algorithm analyzes similarities and patterns.
3. It identifies groups, structures or relationships.
4. Interpret the discovered patterns.

### Example: Customer Segmentation

Suppose an e-commerce company has customer information:

| Customer | Annual Spending | Purchases per Year |
|---|---:|---:|
| A | 10000 | 5 |
| B | 12000 | 6 |
| C | 80000 | 35 |
| D | 85000 | 40 |
| E | 15000 | 7 |

There are no predefined customer categories.

An unsupervised algorithm can identify groups such as:
- Low-spending customers
- Medium-spending customers
- High-spending customers

The company can use these groups to create targeted marketing campaigns.

### Common Unsupervised Learning Techniques

#### 3.1 Clustering

Clustering groups similar data points together.

Examples:
- Customer segmentation
- Grouping similar products
- Document clustering

Common algorithms:
- K-Means
- Hierarchical Clustering
- DBSCAN

#### 3.2 Dimensionality Reduction

Dimensionality reduction reduces the number of features while preserving important information as much as possible.

Why is it useful?
- Reduces computational complexity.
- Helps visualize high-dimensional data.
- Removes redundant information.
- Can help with noise reduction.

Common algorithms:
- Principal Component Analysis (PCA)
- t-SNE
- UMAP

#### 3.3 Association Rule Learning

Association rule learning identifies relationships between items that frequently occur together.

Example:

Customers who purchase bread and butter may also frequently purchase milk.

Common algorithm:
- Apriori

---

## 4. Semi-Supervised Learning

Semi-Supervised Learning combines labeled and unlabeled data.

It is useful when obtaining labels is expensive, time-consuming or requires domain experts.

### Example: Medical Image Classification

Imagine a hospital has:
- 1,000 medical images labeled by doctors.
- 50,000 additional medical images without labels.

Labeling all images manually would require significant time and expert effort.

A semi-supervised learning approach uses the smaller labeled dataset along with the larger unlabeled dataset to improve learning.

### Key Characteristics

- Uses both labeled and unlabeled data.
- Reduces dependence on manually labeled data.
- Useful when labeling is expensive.
- Can improve learning when unlabeled data is relevant and representative.

---

## 5. Reinforcement Learning

Reinforcement Learning (RL) is a learning approach in which an agent learns by interacting with an environment and receiving rewards or penalties for its actions.

The goal is to learn a strategy that maximizes cumulative reward over time.

### Key Components

| Component | Meaning |
|---|---|
| Agent | The learner or decision-maker |
| Environment | The world in which the agent operates |
| State | Current situation of the environment |
| Action | Decision taken by the agent |
| Reward | Feedback received after an action |
| Policy | Strategy used to select actions |

### How it works

1. The agent observes the current state.
2. It selects an action.
3. The environment responds.
4. The agent receives a reward or penalty.
5. It learns from the feedback.
6. It improves its future decisions.

### Example: Robot Navigation

A robot must learn how to navigate through a room.

- Agent: Robot
- Environment: Room
- State: Robot's current position
- Action: Move left, right, forward or backward
- Reward: Positive reward for reaching the destination; penalty for hitting obstacles

Over repeated interactions, the robot learns a better navigation strategy.

### Applications

- Robotics
- Game-playing systems
- Autonomous decision-making
- Resource allocation
- Recommendation optimization

---

## 6. Comparison of Machine Learning Types

| Learning Type | Data | Learning Objective | Example |
|---|---|---|---|
| Supervised | Labeled | Predict known outputs | House price prediction |
| Unsupervised | Unlabeled | Discover hidden patterns | Customer segmentation |
| Semi-Supervised | Labeled + unlabeled | Learn using limited labels | Medical image classification |
| Reinforcement | Interaction and rewards | Learn optimal actions | Robot navigation |

---

## 7. Connection to Generative AI and LLMs

Modern Generative AI systems use several learning approaches during their development and alignment.

### 7.1 Self-Supervised Learning

Large Language Models commonly use self-supervised learning during pretraining.

The model learns from large amounts of text by creating learning signals from the data itself.

For example, a next-token prediction model learns to predict the next token in a sequence.

Example:

```text
Input: Machine learning is a branch of
Target: Artificial
```

The target is derived from the original text rather than manually labeled by a human.

### 7.2 Supervised Fine-Tuning (SFT)

A pretrained language model can be further trained using curated input-output examples.

Example:

```text
Input: Explain machine learning.

Expected Output: Machine learning enables systems
to learn patterns from data.
```

The model learns to generate responses that follow the provided examples.

### 7.3 Reinforcement Learning from Human Feedback (RLHF)

RLHF is a technique used to align model behavior with human preferences.

At a high level:

1. Humans provide feedback or preferences on model responses.
2. A reward model can learn from those preferences.
3. Reinforcement learning can optimize the language model toward higher-reward responses.

Not every modern LLM uses the exact same alignment pipeline, but RLHF is an important approach in LLM development.

---

## 8. How to Choose the Right Learning Approach

| Problem | Suitable Approach |
|---|---|
| Predict house prices | Supervised — Regression |
| Detect fraudulent transactions using labeled examples | Supervised — Classification |
| Group customers based on behavior | Unsupervised — Clustering |
| Reduce the number of dataset features | Unsupervised — Dimensionality Reduction |
| Learn from a small labeled dataset and many unlabeled examples | Semi-Supervised |
| Train an agent to play a game | Reinforcement Learning |
| Pretrain an LLM using next-token prediction | Self-Supervised Learning |

The choice depends on:
- Problem definition
- Availability of labeled data
- Type of expected output
- Learning objective
- Business requirements

---

## 9. Key Takeaways

1. Supervised Learning uses labeled data.
2. Regression predicts continuous numerical values.
3. Classification predicts discrete classes or categories.
4. Unsupervised Learning discovers patterns in unlabeled data.
5. Clustering groups similar data points.
6. Dimensionality reduction reduces the number of features.
7. Semi-Supervised Learning combines labeled and unlabeled data.
8. Reinforcement Learning learns through actions and rewards.
9. Self-Supervised Learning is widely used for LLM pretraining.
10. SFT and RLHF are important approaches in modern LLM development and alignment.

---

## 10. Knowledge Check

**Q1.** Which machine learning approach is used to predict house prices?

**Q2.** Which approach is commonly used for customer segmentation?

**Q3.** Which learning approach involves an agent receiving rewards and penalties?

**Q4.** A dataset contains a small number of labeled images and a large number of unlabeled images. Which learning approach may be suitable?

**Q5.** What is the difference between regression and classification?

---

## 11. Practical Exercise

For each of the following problems, identify the appropriate learning approach and explain why.

1. Predicting the selling price of a car using historical sales data.
2. Grouping customers based on their purchasing behavior.
3. Detecting spam emails using previously labeled emails.
4. Training a robot to navigate a maze using rewards and penalties.
5. Training a model using a small labeled dataset and a large unlabeled dataset.
6. Training a language model to predict the next token in a text sequence.

**Expected outcome:** You should be able to identify the learning approach based on the available data and the problem's objective.

---

**End of Lesson 02 — Types of Machine Learning**