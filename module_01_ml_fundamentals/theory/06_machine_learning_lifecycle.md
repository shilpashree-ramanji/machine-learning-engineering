# Lesson 06 — Machine Learning Lifecycle

## 1. Introduction

The Machine Learning Lifecycle is a structured process followed to develop, train, evaluate, deploy and maintain machine learning models.

Building an ML model is not just about selecting an algorithm and training it.

A successful ML system requires:
- Understanding the business problem.
- Collecting and preparing data.
- Exploring and transforming data.
- Training and evaluating models.
- Deploying models.
- Monitoring model performance.
- Retraining models when necessary.

The ML lifecycle ensures that machine learning solutions are reliable, scalable and maintainable.

---

## 2. Stages of the Machine Learning Lifecycle

A typical ML lifecycle consists of the following stages:

1. Problem Definition
2. Data Collection
3. Data Cleaning and Preprocessing
4. Exploratory Data Analysis (EDA)
5. Feature Engineering
6. Model Selection and Training
7. Model Evaluation
8. Model Deployment
9. Model Monitoring and Maintenance

---

## 3. Problem Definition

The first step is understanding the business problem and translating it into a machine learning problem.

Before selecting an algorithm, we should identify:

- What business problem are we solving?
- What should the model predict?
- What data is available?
- What is the expected output?
- How will model performance be measured?

### Example: Customer Churn Prediction

A telecom company wants to identify customers who are likely to stop using its services.

Business problem:

Reduce customer churn by identifying customers who are likely to leave.

ML problem:

Build a classification model that predicts whether a customer will churn.

Input features:
- Customer tenure
- Monthly charges
- Contract type
- Payment method
- Service usage

Target:

`Churn = Yes / No`

Evaluation metrics:
- Precision
- Recall
- F1-score
- ROC-AUC

The business objective determines how we evaluate the model. For example, if missing a customer who is about to churn is expensive, recall may be particularly important.

---

## 4. Data Collection

Once the problem is defined, we identify and collect relevant data.

Data may come from:

- Relational databases
- Data warehouses
- Data lakes
- APIs
- CSV and Excel files
- Application logs
- Streaming platforms
- External data providers

### Example

For customer churn prediction, data may be collected from:
- Customer management systems
- Billing systems
- Subscription platforms
- Customer support applications

The collected data becomes the foundation for model development.

### Connection to Data Engineering

Data Engineering plays a major role in this stage.

Technologies such as:
- Azure Data Factory
- Azure Databricks
- Apache Spark
- SQL
- Snowflake

can be used to ingest and consolidate data from different sources.

---

## 5. Data Cleaning and Preprocessing

Raw data is rarely ready for machine learning.

It may contain:
- Missing values
- Duplicate records
- Incorrect data types
- Inconsistent formats
- Invalid values
- Outliers

Data cleaning and preprocessing make the dataset suitable for model training.

### Common Preprocessing Techniques

**Missing Value Handling**

Examples:
- Remove records when appropriate.
- Replace missing numerical values with the median or mean.
- Replace missing categorical values with the most frequent category.

**Duplicate Removal**

Identify and remove duplicate records where they represent unwanted repeated observations.

**Categorical Encoding**

Convert categorical variables into numerical representations.

Common techniques:
- One-Hot Encoding
- Ordinal Encoding

**Feature Scaling**

Bring numerical features onto comparable scales.

Common techniques:
- StandardScaler
- MinMaxScaler

**Outlier Handling**

Identify unusual values and decide whether they are valid observations, data errors or values requiring special treatment.

### Important: Avoid Data Leakage

Preprocessing transformations should be fitted using training data only.

The learned transformations should then be applied to validation and test data.

Scikit-learn Pipelines help enforce this process consistently.

---

## 6. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is the process of examining and understanding a dataset before model training.

EDA helps us identify:
- Data distributions
- Relationships between variables
- Missing values
- Outliers
- Correlations
- Class imbalance
- Potential data quality issues

### Common EDA Techniques

**Descriptive Statistics**

```python
df.describe()
```

**Dataset Information**

```python
df.info()
```

**Missing Values**

```python
df.isnull().sum()
```

**Correlation Analysis**

```python
df.corr(numeric_only=True)
```

**Data Visualization**

Common visualization techniques:
- Histograms
- Box plots
- Scatter plots
- Bar charts
- Correlation heatmaps

Libraries commonly used:
- Pandas
- NumPy
- Matplotlib
- Seaborn

EDA helps guide preprocessing and feature engineering decisions.

---

## 7. Feature Engineering

Feature Engineering is the process of creating, transforming or selecting input variables to improve model performance.

Good features can help a model identify meaningful patterns in the data.

### Example: Customer Churn Prediction

Original features:

| Customer | Total Spend | Tenure (Months) |
|---|---:|---:|
| A | 12000 | 12 |
| B | 24000 | 24 |
| C | 6000 | 6 |

We can create a new feature:

`Average Monthly Spend = Total Spend / Tenure`

This may provide a more useful representation of customer spending behavior.

### Common Feature Engineering Techniques

1. Feature creation
2. Feature transformation
3. Feature scaling
4. Categorical encoding
5. Feature selection
6. Date and time feature extraction

### Feature Selection

Feature selection identifies relevant input variables and removes unnecessary or redundant features.

Benefits:
- Reduces model complexity.
- Improves training efficiency.
- Can reduce overfitting.
- Improves interpretability.

Feature engineering should use information available at prediction time and must avoid target leakage.

---

## 8. Model Selection and Training

After preparing the dataset, we select an appropriate machine learning algorithm.

The choice depends on:
- Problem type
- Dataset size
- Feature characteristics
- Interpretability requirements
- Computational resources
- Performance requirements

### Example: Customer Churn Prediction

Since the target is categorical (Yes/No), this is a classification problem.

Possible algorithms:

| Algorithm | Description |
|---|---|
| Logistic Regression | Linear classification model |
| Decision Tree | Rule-based tree model |
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Sequential ensemble learning |
| Support Vector Machine | Learns decision boundaries |

### Model Training

During training:
1. The model receives training features.
2. It generates predictions.
3. A loss function measures errors.
4. An optimizer updates model parameters.
5. The process repeats until training is complete.

The model learns patterns from the training dataset.

---

## 9. Model Evaluation

After training, we evaluate the model to determine whether it performs well on unseen data.

Evaluation metrics depend on the problem type.

### Classification Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Fraction of correct predictions |
| Precision | Fraction of positive predictions that are correct |
| Recall | Fraction of actual positive cases identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Measures ranking/discrimination performance across thresholds |

### Regression Metrics

| Metric | Meaning |
|---|---|
| MAE | Mean Absolute Error |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |
| R² | Proportion of target variance explained by the model |

### Model Selection

We may train multiple candidate models and compare their validation performance.

The best model should satisfy both technical and business requirements.

The test dataset is reserved for final evaluation after model selection.

---

## 10. Model Deployment

Once the model has been evaluated and selected, it can be deployed so that applications or business systems can use it.

Common deployment approaches:

### Batch Prediction

The model processes a large dataset periodically.

Example:
- Predict customer churn every night.
- Generate daily sales forecasts.
- Score all loan applications received during a reporting period.

### Real-Time Prediction

The model receives an individual request and returns a prediction.

Example:

An application sends customer details to an ML API and receives a churn prediction.

### Common Deployment Technologies

- FastAPI
- Flask
- Docker
- Kubernetes
- Azure Machine Learning
- Cloud-hosted model endpoints

The deployment method depends on latency, throughput, reliability and business requirements.

---

## 11. Model Monitoring and Maintenance

Deploying a model is not the end of the ML lifecycle.

Production data and business conditions can change over time.

A model that performs well today may become less effective in the future.

Monitoring helps detect problems and maintain model quality.

### What Should We Monitor?

**1. Data Quality**

- Missing values
- Unexpected data types
- Invalid values
- Schema changes

**2. Data Drift**

Data drift occurs when the distribution of input features changes between training and production data.

Example:

A customer churn model was trained when most customers used monthly subscriptions.

Later, the business introduces new subscription plans and customer behavior changes.

The production input distribution may differ from the training distribution.

**3. Concept Drift**

Concept drift occurs when the relationship between input features and the target changes over time.

Example:

Customer behavior may change due to new competitors, pricing strategies or market conditions.

The relationship between customer characteristics and churn may therefore change.

**4. Model Performance**

When actual outcomes become available, evaluate whether the model continues to meet performance requirements.

**5. Operational Metrics**

Monitor:
- Prediction latency
- Request failures
- Throughput
- Resource consumption
- Availability

### Model Retraining

When model performance degrades or the data changes significantly, retraining may be required.

A retraining workflow may:
1. Collect recent data.
2. Validate the data.
3. Prepare updated training datasets.
4. Train candidate models.
5. Evaluate the new model.
6. Compare it with the production model.
7. Deploy the replacement if it meets acceptance criteria.

---

## 12. Complete Machine Learning Lifecycle

```text
             Problem Definition
                     |
                     v
               Data Collection
                     |
                     v
          Data Cleaning & Preprocessing
                     |
                     v
            Exploratory Data Analysis
                     |
                     v
             Feature Engineering
                     |
                     v
           Model Selection & Training
                     |
                     v
               Model Evaluation
                     |
              Meets Requirements?
                 /       \
               No         Yes
               |           |
        Improve Model      v
               |      Model Deployment
               |           |
               +-----------+
                           |
                           v
                  Model Monitoring
                           |
                           v
                  Model Maintenance
                           |
                           v
                    Retraining
                           |
                           +----> Evaluation
```

The lifecycle is iterative rather than strictly linear. New findings can send the workflow back to earlier stages.

---

## 13. Mapping the ML Lifecycle to Azure Technologies

Given an Azure-based data platform, the lifecycle can be mapped to the following technologies.

| ML Lifecycle Stage | Possible Azure / Engineering Technology |
|---|---|
| Data Collection | Azure Data Factory |
| Data Storage | Azure Data Lake Storage, Delta Lake |
| Data Processing | Azure Databricks, PySpark |
| Data Exploration | Databricks notebooks, Pandas |
| Feature Engineering | PySpark, Pandas, Scikit-learn |
| Model Training | Scikit-learn, PyTorch, TensorFlow |
| Experiment Tracking | MLflow |
| Model Deployment | Azure Machine Learning, FastAPI |
| Model Monitoring | Azure Monitor, MLflow, monitoring pipelines |

These are possible implementation choices, not mandatory tools for every ML system.

---

## 14. Connection to Generative AI and LLM Engineering

The ML lifecycle also applies to Generative AI applications, although some stages require additional activities.

For example, a Retrieval-Augmented Generation (RAG) application may involve:

| ML / AI Lifecycle Stage | RAG Application Activity |
|---|---|
| Problem Definition | Define the knowledge assistant use case |
| Data Collection | Collect PDFs, documents and knowledge sources |
| Data Preparation | Extract, clean and chunk documents |
| Feature Representation | Generate embeddings |
| Indexing | Store embeddings in a vector database |
| Model Selection | Select an LLM and embedding model |
| Evaluation | Evaluate retrieval quality and answer quality |
| Deployment | Expose the application through an API |
| Monitoring | Monitor latency, retrieval quality and response quality |

Unlike a traditional predictive ML model, a RAG application combines retrieval components with a generative model.

It therefore requires additional evaluation of retrieval relevance, groundedness and answer quality.

---

## 15. Key Takeaways

1. The ML lifecycle starts with defining a business problem.
2. Data collection provides the information required for model development.
3. Data preprocessing makes raw data suitable for training.
4. EDA helps us understand data characteristics.
5. Feature engineering creates useful model inputs.
6. Model training allows algorithms to learn patterns.
7. Model evaluation measures performance on unseen data.
8. Deployment makes predictions available to business applications.
9. Monitoring helps detect data, model and operational issues.
10. Retraining helps maintain model performance as data and business conditions change.
11. ML engineering combines data engineering, model development and production operations.
12. Generative AI applications follow a similar lifecycle with additional retrieval and generation evaluation requirements.

---

## 16. Knowledge Check

**Q1.** What is the first stage of the Machine Learning Lifecycle?

**Q2.** What is the purpose of Exploratory Data Analysis?

**Q3.** What is Feature Engineering?

**Q4.** What is the difference between Data Drift and Concept Drift?

**Q5.** Why is model monitoring required after deployment?

---

## 17. Practical Exercise

Consider a telecom company building a customer churn prediction model.

Document how you would implement each lifecycle stage:

1. Define the business problem.
2. Identify the data sources.
3. Describe data cleaning activities.
4. List possible EDA activities.
5. Identify useful features.
6. Select a suitable classification algorithm.
7. Define evaluation metrics.
8. Describe how the model could be deployed.
9. Identify what should be monitored in production.
10. Explain when retraining may be required.

**Expected outcome:** You should be able to explain the complete machine learning lifecycle and understand how data engineering supports production ML systems.

---

**End of Lesson 06 — Machine Learning Lifecycle**