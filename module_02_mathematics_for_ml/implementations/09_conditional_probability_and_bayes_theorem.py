
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

rng = np.random.default_rng(42)

customer_data = np.array([
    [1, 1],
    [1, 0],
    [1, 1],
    [0, 1],
    [0, 0],
    [1, 1],
    [0, 1],
    [1, 0],
    [1, 1],
    [0, 0]
])

website_visit = customer_data[:, 0] == 1
purchase = customer_data[:, 1] == 1

joint_probability = np.mean(website_visit & purchase)

marginal_probability_visit = np.mean(website_visit)

marginal_probability_purchase = np.mean(purchase)

conditional_probability = (
    np.sum(website_visit & purchase) / np.sum(website_visit)
)

multiplication_rule = (
    conditional_probability * marginal_probability_visit
)

fraud_prior = 0.01
legitimate_prior = 1 - fraud_prior

flag_given_fraud = 0.95
flag_given_legitimate = 0.05

probability_flag = (
    flag_given_fraud * fraud_prior
    + flag_given_legitimate * legitimate_prior
)

fraud_posterior = (
    flag_given_fraud * fraud_prior
    / probability_flag
)

legitimate_posterior = (
    flag_given_legitimate * legitimate_prior
    / probability_flag
)

X, y = make_classification(
    n_samples=2000,
    n_features=6,
    n_informative=4,
    n_redundant=1,
    n_classes=2,
    weights=[0.7, 0.3],
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = GaussianNB()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Customer Conditional Probability")
print("--------------------------------")
print("Joint Probability:", joint_probability)
print("Marginal Probability of Website Visit:", marginal_probability_visit)
print("Marginal Probability of Purchase:", marginal_probability_purchase)
print("Probability of Purchase Given Website Visit:", conditional_probability)
print("Multiplication Rule Result:", multiplication_rule)

print("\nBayes Theorem - Fraud Detection")
print("--------------------------------")
print("Prior Fraud Probability:", fraud_prior)
print("Likelihood of Flag Given Fraud:", flag_given_fraud)
print("Probability of Flag:", probability_flag)
print("Posterior Fraud Probability:", fraud_posterior)
print("Posterior Legitimate Probability:", legitimate_posterior)

print("\nGaussian Naive Bayes Classification")
print("-----------------------------------")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Model Accuracy:", accuracy)

print("\nPredicted Classes")
print(predictions[:10])

print("\nPredicted Class Probabilities")
print(probabilities[:10])

print("\nClassification Report")
print(classification_report(y_test, predictions))

assert np.isclose(joint_probability, 0.4)
assert np.isclose(marginal_probability_visit, 0.6)
assert np.isclose(marginal_probability_purchase, 0.6)
assert np.isclose(conditional_probability, 4 / 6)
assert np.isclose(joint_probability, multiplication_rule)
assert np.isclose(probability_flag, 0.059)
assert np.isclose(fraud_posterior, 0.16101694915254236)
assert np.isclose(fraud_posterior + legitimate_posterior, 1.0)
assert predictions.shape == y_test.shape
assert probabilities.shape == (len(y_test), 2)
assert np.allclose(probabilities.sum(axis=1), 1.0)
assert 0 <= accuracy <= 1
