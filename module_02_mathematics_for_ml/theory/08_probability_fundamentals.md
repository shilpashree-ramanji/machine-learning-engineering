# Lesson 08 — Probability Fundamentals

## 1. Introduction to Probability

Probability is a mathematical measure of how likely an event is to occur.

It quantifies uncertainty and represents the likelihood of an outcome.

The probability of an event lies between 0 and 1:

\[
0 \leq P(A) \leq 1
\]

- P(A) = 0: Impossible event.
- P(A) = 1: Certain event.
- P(A) = 0.5: Equal chance of occurring or not occurring.

### Why Probability Matters in Machine Learning

Machine learning models often work with uncertain outcomes.

Examples:

- Predicting whether an email is spam.
- Estimating customer churn probability.
- Predicting whether a transaction is fraudulent.
- Classifying images into categories.
- Estimating the probability of the next token in an LLM.

Probability provides the mathematical foundation for modelling uncertainty.

---

## 2. Experiment, Outcome, Sample Space and Event

Consider rolling a six-sided dice.

### Experiment

An experiment is an action or process that produces an outcome.

Example: Rolling a dice.

### Outcome

An outcome is one possible result of an experiment.

Example: Rolling a 4.

### Sample Space

The sample space is the complete set of all possible outcomes.

\[
S = \{1,2,3,4,5,6\}
\]

### Event

An event is a collection of outcomes that satisfy a particular condition.

Example: Rolling an even number.

\[
A = \{2,4,6\}
\]

The event contains three favourable outcomes.

---

## 3. Basic Probability Formula

When all possible outcomes are equally likely:

\[
P(A)=\frac{\text{Number of favourable outcomes}}{\text{Total number of possible outcomes}}
\]

Example:

What is the probability of rolling a number greater than 4?

Favourable outcomes:

\[
A=\{5,6\}
\]

Total possible outcomes = 6.

\[
P(A)=\frac{2}{6}=\frac{1}{3}
\]

Therefore, the probability is approximately 0.3333.

**Important:** This formula assumes equally likely outcomes. For outcomes with different probabilities, add the probabilities of the favourable outcomes.

---

## 4. Types of Events

### 4.1 Impossible Event

An event that cannot occur.

Example: Rolling a 7 on a standard six-sided dice.

\[
P(A)=0
\]

### 4.2 Certain Event

An event that must occur.

Example: Rolling a number between 1 and 6.

\[
P(A)=1
\]

### 4.3 Complementary Events

The complement of event A represents the event that A does not occur.

\[
P(A^c)=1-P(A)
\]

Example:

Probability of rolling an even number:

\[
P(A)=\frac{3}{6}=0.5
\]

Probability of not rolling an even number:

\[
P(A^c)=1-0.5=0.5
\]

### 4.4 Mutually Exclusive Events

Two events are mutually exclusive if they cannot occur simultaneously in the same experiment.

Example:

- Event A: Rolling a 2.
- Event B: Rolling a 5.

Both cannot happen in a single dice roll.

\[
P(A\cap B)=0
\]

For mutually exclusive events:

\[
P(A\cup B)=P(A)+P(B)
\]

### 4.5 Independent Events

Two events are independent if the occurrence of one does not change the probability of the other.

Example: Tossing a coin twice.

The first toss does not influence the second toss.

\[
P(A\cap B)=P(A)\times P(B)
\]

For two heads:

\[
P(H,H)=0.5\times0.5=0.25
\]

### 4.6 Dependent Events

Two events are dependent if the occurrence of one changes the probability of the other.

Example:

A bag contains 3 red balls and 2 blue balls.

A red ball is selected without replacement.

First selection:

\[
P(R_1)=\frac{3}{5}
\]

Second selection, given the first was red:

\[
P(R_2|R_1)=\frac{2}{4}
\]

The probability changes because the first selected ball is not returned.

---

## 5. Addition Rule of Probability

The addition rule calculates the probability that event A or event B occurs.

General formula:

\[
P(A\cup B)=P(A)+P(B)-P(A\cap B)
\]

The intersection is subtracted because common outcomes would otherwise be counted twice.

Example:

In a group of students:

- 40% know Python.
- 30% know SQL.
- 10% know both.

Probability of knowing Python or SQL:

\[
P(Python\cup SQL)=0.4+0.3-0.1
\]

\[
P(Python\cup SQL)=0.6
\]

Therefore, the probability is 60%.

For mutually exclusive events, the intersection is zero:

\[
P(A\cup B)=P(A)+P(B)
\]

---

## 6. Multiplication Rule of Probability

The multiplication rule calculates the probability that both events occur.

General formula:

\[
P(A\cap B)=P(A)\times P(B|A)
\]

Where P(B|A) is the probability of B occurring given that A has occurred.

For independent events:

\[
P(A\cap B)=P(A)\times P(B)
\]

For dependent events, use conditional probability.

Example:

The probability of drawing a red ball first is 3/5.

Given that a red ball was drawn first, the probability of drawing another red ball without replacement is 2/4.

\[
P(R_1\cap R_2)=\frac{3}{5}\times\frac{2}{4}
\]

\[
P(R_1\cap R_2)=0.3
\]

---

## 7. Joint, Marginal and Conditional Probability

These concepts are important for understanding machine learning datasets and probabilistic models.

### 7.1 Joint Probability

Joint probability measures the probability that two events occur together.

\[
P(A,B)=P(A\cap B)
\]

Example:

Probability that a customer is female and purchases a product.

### 7.2 Marginal Probability

Marginal probability measures the probability of an individual event without conditioning on another event.

\[
P(A)
\]

Example:

Probability that a randomly selected customer purchases a product.

### 7.3 Conditional Probability

Conditional probability measures the probability of an event occurring given that another event has already occurred.

\[
P(A|B)=\frac{P(A\cap B)}{P(B)}
\]

Where P(B) must be greater than zero.

Example:

Probability that a customer purchases a product given that they visited the website.

---

## 8. Probability Distributions and Machine Learning

A probability distribution describes how probabilities are assigned to possible outcomes of a random variable.

For example, a classification model might produce:

| Class | Predicted probability |
|---|---:|
| Spam | 0.92 |
| Not Spam | 0.08 |

For mutually exclusive and exhaustive classes, their probabilities sum to 1.

\[
\sum_{i=1}^{k}P(C_i)=1
\]

Probability distributions are used in:

- Classification models.
- Logistic regression.
- Naive Bayes.
- Decision trees.
- Neural networks.
- Language models and token prediction.

An LLM, for example, can calculate a probability distribution over possible next tokens.

---

## 9. Practical Python Libraries

### NumPy

- `np.random.random()`
- `np.random.choice()`
- `np.mean()`
- `np.unique()`

### Python Standard Library

- `random.random()`
- `random.choice()`
- `random.choices()`

### SciPy

- `scipy.stats.binom`
- `scipy.stats.norm`
- `scipy.stats.bernoulli`

We will use NumPy and Python to simulate experiments and verify theoretical probabilities.

---

## 10. Key Takeaways

1. Probability measures the likelihood of an event.
2. A sample space contains all possible outcomes.
3. An event is a collection of outcomes.
4. Complementary events represent an event and its non-occurrence.
5. Mutually exclusive events cannot occur together.
6. Independent events do not influence each other's probabilities.
7. Dependent events change each other's probabilities.
8. The addition rule calculates the probability of A or B.
9. The multiplication rule calculates the probability of A and B.
10. Joint, marginal and conditional probabilities describe relationships between events.

---

## 11. Knowledge Check

1. What is the probability of an impossible event?
2. What is the difference between independent and mutually exclusive events?
3. Why do we subtract the intersection in the general addition rule?
4. What is the difference between joint and marginal probability?
5. What does P(A|B) represent?
6. Why is probability important in classification models?

---

## 12. Practical Exercise

Implement the following experiments using Python:

1. Simulate a coin toss 10,000 times and calculate the empirical probability of heads.
2. Simulate a dice roll 10,000 times and calculate the probability of rolling an even number.
3. Calculate complementary probabilities.
4. Simulate two independent coin tosses and estimate the probability of getting two heads.
5. Simulate drawing two red balls without replacement from a bag containing 3 red and 2 blue balls.
6. Calculate the probability of knowing Python or SQL using the addition rule.
7. Calculate a conditional probability from a small customer dataset.

Compare the simulated probabilities with their theoretical values.

**End of Lesson 08 — Probability Fundamentals.**