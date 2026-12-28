# Lesson 09 — Conditional Probability and Bayes' Theorem

## 1. Introduction to Conditional Probability

Conditional probability measures the probability of an event occurring when we already know that another event has occurred.

It helps us update our understanding of an event using available information.

Example:

Imagine an e-commerce platform has 100 customers.

- 30 customers added products to their carts.
- 20 of those customers purchased products.

We want to calculate the probability that a customer purchases a product given that they added a product to their cart.

This is conditional probability.

### Why is it important?

Conditional probability is used in:

- Customer purchase prediction.
- Fraud detection.
- Medical diagnosis.
- Spam classification.
- Recommendation systems.
- Bayesian machine learning.
- Language modelling.

---

## 2. Conditional Probability Formula

The mathematical formula is:

\[
P(A|B)=\frac{P(A\cap B)}{P(B)}
\]

Where:

- P(A|B): Probability of A given B.
- P(A ∩ B): Probability of both A and B occurring.
- P(B): Probability of B occurring.

The condition is that P(B) must be greater than zero.

### Worked Example

Suppose:

- 100 customers visited a website.
- 30 added products to their carts.
- 20 both added products to their carts and purchased.

Let:

- A = Customer purchases a product.
- B = Customer adds a product to the cart.

Then:

\[
P(A|B)=\frac{20/100}{30/100}
\]

\[
P(A|B)=\frac{20}{30}
\]

\[
P(A|B)=0.667
\]

Therefore, the probability of purchasing given that a customer added a product to the cart is approximately 66.7%.

The important observation is that conditional probability considers only the customers satisfying condition B.

---

## 3. Joint Probability vs Conditional Probability

These concepts are related but different.

### Joint Probability

Joint probability measures the probability that two events occur together.

\[
P(A\cap B)
\]

Example:

Probability that a customer adds a product to the cart and purchases it.

### Conditional Probability

Conditional probability measures the probability of one event given that another event has occurred.

\[
P(A|B)
\]

Example:

Probability that a customer purchases a product given that they added it to the cart.

### Comparison

| Concept | Formula | Meaning |
|---|---|---|
| Joint Probability | P(A ∩ B) | A and B occur together |
| Conditional Probability | P(A \| B) | A occurs given B |

Joint probability considers the entire population, whereas conditional probability considers the population satisfying the given condition.

---

## 4. Multiplication Rule of Probability

The multiplication rule connects joint and conditional probability.

Starting with:

\[
P(A|B)=\frac{P(A\cap B)}{P(B)}
\]

Rearranging:

\[
P(A\cap B)=P(A|B)\times P(B)
\]

Similarly:

\[
P(A\cap B)=P(B|A)\times P(A)
\]

This rule works for both independent and dependent events.

### Independent Events

If A and B are independent:

\[
P(A|B)=P(A)
\]

Therefore:

\[
P(A\cap B)=P(A)\times P(B)
\]

### Dependent Events

If A and B are dependent, the probability of one event changes based on the occurrence of the other.

Therefore, we must use conditional probability.

---

## 5. Bayes' Theorem

Bayes' theorem allows us to update the probability of an event when new evidence becomes available.

In simple terms:

We start with an existing belief and update it using new information.

The formula is:

\[
P(A|B)=\frac{P(B|A)\times P(A)}{P(B)}
\]

### Understanding the Components

| Component | Meaning |
|---|---|
| P(A) | Prior probability |
| P(B \| A) | Likelihood |
| P(B) | Evidence |
| P(A \| B) | Posterior probability |

### 5.1 Prior Probability

Prior probability is the probability of an event before considering new evidence.

Example:

Suppose 1% of all financial transactions are fraudulent.

\[
P(Fraud)=0.01
\]

This is the prior probability.

### 5.2 Likelihood

Likelihood measures the probability of observing evidence assuming a particular event is true.

Suppose a fraud detection system flags:

- 95% of fraudulent transactions.
- 5% of legitimate transactions.

Then:

\[
P(Flag|Fraud)=0.95
\]

\[
P(Flag|Legitimate)=0.05
\]

### 5.3 Evidence

Evidence is the overall probability of observing the new information.

Using the law of total probability:

\[
P(Flag)=P(Flag|Fraud)P(Fraud)
\]

\[
+P(Flag|Legitimate)P(Legitimate)
\]

Substituting:

\[
P(Flag)=(0.95\times0.01)+(0.05\times0.99)
\]

\[
P(Flag)=0.059
\]

### 5.4 Posterior Probability

Posterior probability is the updated probability after observing evidence.

\[
P(Fraud|Flag)=
\frac{P(Flag|Fraud)\times P(Fraud)}
{P(Flag)}
\]

\[
=\frac{0.95\times0.01}{0.059}
\]

\[
=0.161
\]

Therefore:

\[
P(Fraud|Flag)\approx16.1\%
\]

### Important Observation

Although the fraud detection system catches 95% of fraudulent transactions, a flagged transaction has only approximately a 16.1% probability of actually being fraudulent.

This happens because fraudulent transactions are rare in the overall population.

This is known as the base rate effect.

---

## 6. Law of Total Probability

The law of total probability calculates the overall probability of an event by considering all possible mutually exclusive and collectively exhaustive ways it can happen.

If A1, A2, ..., An form a partition of the sample space:

\[
P(B)=\sum_{i=1}^{n}P(B|A_i)P(A_i)
\]

For two complementary events:

\[
P(B)=P(B|A)P(A)+P(B|A^c)P(A^c)
\]

### Fraud Detection Example

A transaction can be:

1. Fraudulent and flagged.
2. Legitimate and flagged.

The overall probability of a flag is the sum of these two possibilities.

This is how we calculated the evidence in Bayes' theorem.

---

## 7. Bayesian Updating

Bayesian updating is the process of revising a probability estimate when new evidence becomes available.

The general process is:

1. Start with a prior probability.
2. Observe new evidence.
3. Calculate the likelihood of that evidence.
4. Calculate the evidence probability.
5. Apply Bayes' theorem.
6. Obtain the posterior probability.

The posterior can become the prior for a subsequent update when additional evidence arrives, provided the probabilistic model is specified appropriately.

This is useful when information arrives incrementally.

Applications include:

- Medical diagnosis.
- Fraud detection.
- Spam filtering.
- Predictive maintenance.
- Risk assessment.

---

## 8. Naive Bayes and Machine Learning

Naive Bayes is a probabilistic machine learning algorithm based on Bayes' theorem.

It estimates the probability of a class given observed features.

\[
P(Class|Features)
\]

Example:

An email contains the words:

- Free
- Winner
- Prize

A Naive Bayes classifier estimates the probability that the email belongs to the spam class based on the observed words.

### Why is it called Naive?

It assumes that features are conditionally independent given the class.

For multiple features:

\[
P(C|X_1,\ldots,X_n)
\propto P(C)\prod_{i=1}^{n}P(X_i|C)
\]

Where:

- C = Target class.
- X1, X2, ..., Xn = Input features.
- P(C) = Prior class probability.
- P(Xi | C) = Conditional probability of a feature given the class.

### Types of Naive Bayes

1. Gaussian Naive Bayes — Continuous numerical features.
2. Multinomial Naive Bayes — Count-based features, commonly used in text classification.
3. Bernoulli Naive Bayes — Binary features.

### Applications

- Spam detection.
- Sentiment analysis.
- Document classification.
- Text categorization.
- Basic probabilistic prediction.

---

## 9. Conditional Probability in Generative AI

Language models predict the next token based on the preceding context.

Conceptually:

\[
P(Token_{next}|Context)
\]

For example:

"The capital of France is..."

A language model estimates probabilities for possible next tokens.

This is conditional probability applied to language modelling.

Modern LLMs generally learn these probability distributions through neural network training. They are not necessarily Bayesian inference systems.

Understanding conditional probability helps us understand how token prediction works.

---

## 10. Python Libraries and Functions

### NumPy

- np.mean()
- np.sum()
- np.prod()
- np.unique()

### Scikit-learn

- GaussianNB
- MultinomialNB
- BernoulliNB
- predict_proba()

We will implement conditional probability manually and train a Naive Bayes model using Scikit-learn.

---

## 11. Key Takeaways

1. Conditional probability calculates the probability of an event given another event.
2. Joint probability measures events occurring together.
3. The multiplication rule connects conditional and joint probability.
4. Bayes' theorem updates prior beliefs using new evidence.
5. Prior represents the initial probability.
6. Likelihood measures how probable evidence is under a hypothesis.
7. Evidence is the overall probability of observing the information.
8. Posterior is the updated probability.
9. The law of total probability calculates overall evidence.
10. Naive Bayes uses conditional probabilities for classification.
11. LLMs use conditional probability to estimate next-token distributions.

---

## 12. Knowledge Check

1. What is the difference between P(A|B) and P(A ∩ B)?
2. What does prior probability represent?
3. What is posterior probability?
4. Why can a fraud alert still have a low probability of being fraudulent?
5. What assumption makes Naive Bayes naive?
6. How is conditional probability relevant to LLM token prediction?

---

## 13. Practical Exercise

Implement the following using Python:

1. Create a small customer dataset.
2. Calculate joint probability of website visits and purchases.
3. Calculate conditional probability of purchase given a website visit.
4. Implement the multiplication rule.
5. Implement Bayes' theorem manually using the fraud detection example.
6. Compare prior and posterior probabilities.
7. Train a Gaussian Naive Bayes classifier using Scikit-learn.
8. Predict class probabilities for test observations.

**End of Lesson 09 — Conditional Probability and Bayes' Theorem.**