

# Lesson 10 — Probability Distributions

## 1. What is a Probability Distribution?

A probability distribution describes how the possible values of a random variable are distributed and how likely each value or range of values is.

A random variable is a numerical outcome of a random process.

Examples:
- Number of customers purchasing a product.
- Number of errors in a data pipeline.
- Time taken for an API request.
- Number of positive predictions from an ML model.
- Probability assigned to the next token by an LLM.

A valid probability distribution satisfies:

- Probabilities are between 0 and 1.
- For a discrete random variable, all possible probabilities sum to 1.
- For a continuous random variable, the total area under its probability density curve equals 1.

## 2. Types of Random Variables

### 2.1 Discrete random variables

A discrete random variable takes countable values.

Examples:
- Number of transactions.
- Number of failed API requests.
- Number of defective products.

It can take values such as 0, 1, 2, 3, and so on.

### 2.2 Continuous random variables

A continuous random variable can take any value within a given interval.

Examples:
- Temperature.
- Processing time.
- Customer transaction amount.
- Model inference latency.

A continuous variable can take values such as 2.1, 2.15, 2.153, etc.

## 3. PMF, PDF and CDF

### 3.1 Probability Mass Function (PMF)

PMF describes the probability of each possible value of a discrete random variable.

\[
P(X=x)=p(x)
\]

Example: For a fair six-sided die,

\[
P(X=3)=\frac{1}{6}
\]

Python:

```python
from scipy import stats

stats.binom.pmf(3, n=10, p=0.5)
```

This calculates the probability of exactly three successes in ten independent trials, each with success probability 0.5.

### 3.2 Probability Density Function (PDF)

PDF describes the density of a continuous random variable.

For a continuous variable:

\[
P(a \leq X \leq b)=\int_a^b f(x)\,dx
\]

Important: The PDF value at a particular point is not the probability of that exact point.

For a continuous random variable:

\[
P(X=x)=0
\]

Python:

```python
stats.norm.pdf(0, loc=0, scale=1)
```

### 3.3 Cumulative Distribution Function (CDF)

CDF gives the probability that a random variable is less than or equal to a particular value.

\[
F(x)=P(X\leq x)
\]

For example:

\[
P(X\leq 5)=F(5)
\]

Python:

```python
stats.norm.cdf(5, loc=0, scale=1)
```

CDF is useful for calculating probabilities below, above, or between values.

\[
P(a<X\leq b)=F(b)-F(a)
\]

## 4. Expected Value, Variance and Standard Deviation

### 4.1 Expected value

Expected value represents the long-run average outcome of a random variable.

For a discrete variable:

\[
E(X)=\sum_x xP(X=x)
\]

For a continuous variable:

\[
E(X)=\int_{-\infty}^{\infty}xf(x)\,dx
\]

### 4.2 Variance

Variance measures how spread out values are around the expected value.

\[
Var(X)=E[(X-\mu)^2]
\]

An equivalent formula is:

\[
Var(X)=E(X^2)-[E(X)]^2
\]

### 4.3 Standard deviation

Standard deviation is the square root of variance.

\[
\sigma=\sqrt{Var(X)}
\]

It expresses variability in the same units as the original variable.

## 5. Important Probability Distributions

### 5.1 Bernoulli Distribution

A Bernoulli distribution represents a single experiment with two possible outcomes:

- Success = 1
- Failure = 0

Examples:
- A transaction is fraudulent or not fraudulent.
- An email is spam or not spam.
- A customer purchases or does not purchase.

Parameter:

\[
p=P(X=1)
\]

Probability mass function:

\[
P(X=x)=p^x(1-p)^{1-x}
\]

Expected value:

\[
E(X)=p
\]

Variance:

\[
Var(X)=p(1-p)
\]

ML connection: Binary classification outcomes and Bernoulli likelihood models.

### 5.2 Binomial Distribution

The binomial distribution represents the number of successes in a fixed number of independent Bernoulli trials with the same success probability.

Parameters:
- \(n\): Number of trials.
- \(p\): Probability of success per trial.

PMF:

\[
P(X=k)=\binom{n}{k}p^k(1-p)^{n-k}
\]

Expected value:

\[
E(X)=np
\]

Variance:

\[
Var(X)=np(1-p)
\]

Example:

A website has a 10% purchase conversion probability. If 100 independent visitors arrive, the number of purchases can be modelled using:

\[
X\sim Binomial(100,0.1)
\]

ML connection: Conversion modelling, defect rates and binary outcome counts.

### 5.3 Poisson Distribution

The Poisson distribution models the number of times an event occurs in a fixed interval, assuming a constant average rate and independent occurrences.

Parameter:

\[
\lambda=\text{average event rate}
\]

PMF:

\[
P(X=k)=\frac{e^{-\lambda}\lambda^k}{k!}
\]

Expected value:

\[
E(X)=\lambda
\]

Variance:

\[
Var(X)=\lambda
\]

Example:

An API receives an average of 5 errors per hour.

\[
X\sim Poisson(5)
\]

ML connection:
- API error counts.
- Customer arrivals.
- Event frequency.
- Count prediction.

### 5.4 Uniform Distribution

A uniform distribution assigns equal density across an interval.

For a continuous uniform distribution:

\[
X\sim U(a,b)
\]

PDF:

\[
f(x)=\frac{1}{b-a},\quad a\leq x\leq b
\]

Expected value:

\[
E(X)=\frac{a+b}{2}
\]

Variance:

\[
Var(X)=\frac{(b-a)^2}{12}
\]

Example: A random value generated between 0 and 10.

ML connection:
- Random sampling.
- Random initialization.
- Simulation and testing.

### 5.5 Normal Distribution

The normal distribution is a continuous, symmetric, bell-shaped distribution.

It is described by:

- \(\mu\): Mean.
- \(\sigma\): Standard deviation.

Notation:

\[
X\sim N(\mu,\sigma^2)
\]

PDF:

\[
f(x)=\frac{1}{\sigma\sqrt{2\pi}}
e^{-\frac{(x-\mu)^2}{2\sigma^2}}
\]

Properties:
- Symmetric around the mean.
- Mean = Median = Mode.
- Approximately 68% of values fall within one standard deviation.
- Approximately 95% fall within two standard deviations.
- Approximately 99.7% fall within three standard deviations.

#### Standard normal distribution

A standard normal distribution has:

\[
\mu=0,\quad \sigma=1
\]

#### Z-score

A Z-score tells us how many standard deviations a value is from the mean.

\[
Z=\frac{X-\mu}{\sigma}
\]

Example:

Mean response time = 100 ms.

Standard deviation = 20 ms.

Observed response time = 140 ms.

\[
Z=\frac{140-100}{20}=2
\]

The response time is two standard deviations above the mean.

ML connection:
- Gaussian Naive Bayes.
- Feature standardization.
- Measurement noise.
- Statistical inference.
- Anomaly detection.

### 5.6 Exponential Distribution

The exponential distribution models the waiting time between events in a Poisson process.

Parameter:

\[
\lambda=\text{event rate}
\]

PDF:

\[
f(x)=\lambda e^{-\lambda x},\quad x\geq0
\]

Expected value:

\[
E(X)=\frac{1}{\lambda}
\]

Variance:

\[
Var(X)=\frac{1}{\lambda^2}
\]

Example: Waiting time between incoming API requests when requests follow a Poisson process with a constant rate.

ML connection:
- Time-to-event modelling.
- Reliability analysis.
- Waiting-time analysis.

### 5.7 Multinomial Distribution

The multinomial distribution generalizes the binomial distribution to more than two possible categories.

Example: A language model predicts the next token from a vocabulary containing many possible tokens.

If the possible categories have probabilities:

\[
p_1,p_2,\ldots,p_k
\]

then:

\[
\sum_{i=1}^{k}p_i=1
\]

The multinomial distribution models the counts of each category across a fixed number of independent trials.

ML connection:
- Multi-class classification.
- Categorical outcomes.
- Language-model token sampling.

## 6. Distribution Comparison

| Distribution | Variable | Main use |
|---|---|---|
| Bernoulli | Discrete | One binary outcome |
| Binomial | Discrete | Number of successes |
| Poisson | Discrete | Event counts |
| Uniform | Continuous | Equal density over an interval |
| Normal | Continuous | Symmetric measurements |
| Exponential | Continuous | Waiting times |
| Multinomial | Discrete | Counts across multiple categories |

## 7. Probability Distributions in Machine Learning and AI

### Classification

Logistic regression produces probabilities for binary outcomes. Its output can be interpreted through a Bernoulli model.

### Naive Bayes

Naive Bayes uses probability distributions to model feature likelihoods.

Gaussian Naive Bayes assumes continuous features follow Gaussian distributions within each class.

### Multi-class classification

Softmax converts model scores into a probability distribution across classes.

\[
P(y=i)=\frac{e^{z_i}}{\sum_j e^{z_j}}
\]

### Large Language Models

An LLM predicts a probability distribution over possible next tokens.

For example:

| Token | Probability |
|---|---:|
| data | 0.50 |
| model | 0.30 |
| system | 0.20 |

The model can select the most likely token or sample from the distribution.

### Anomaly detection

A model can identify observations that are unusually far into the tails of an expected distribution.

### Variational Autoencoders

Variational Autoencoders model latent representations using probability distributions, commonly Gaussian distributions.

## 8. Python Libraries

### NumPy

Useful for:
- Random sampling.
- Generating random variables.
- Calculating empirical mean and variance.
- Simulations.

### SciPy

Useful for:
- Probability mass functions.
- Probability density functions.
- Cumulative distribution functions.
- Distribution fitting and statistical calculations.

### Matplotlib

Useful for:
- Visualizing distributions.
- Plotting PMFs, PDFs and CDFs.
- Comparing theoretical and empirical distributions.

## 9. Key Takeaways

- A probability distribution describes the behaviour of a random variable.
- Discrete variables use PMFs.
- Continuous variables use PDFs.
- CDFs calculate cumulative probabilities.
- Expected value represents the theoretical average.
- Variance and standard deviation measure spread.
- Different distributions model different kinds of real-world events.
- Probability distributions are foundational to classification, generative AI, statistical inference and anomaly detection.

## 10. Knowledge Check

1. What is the difference between a discrete and continuous random variable?
2. What is the difference between PMF and PDF?
3. Why is the probability of an exact value zero for a continuous random variable?
4. When would you use a binomial distribution?
5. What is the difference between binomial and Poisson distributions?
6. What does a Z-score represent?
7. Why is a normal distribution useful in machine learning?
8. How does an LLM use a probability distribution to predict its next token?

## 11. Practical Exercise

Implement and visualize the following distributions in Python:

1. Bernoulli distribution.
2. Binomial distribution.
3. Poisson distribution.
4. Uniform distribution.
5. Normal distribution.
6. Exponential distribution.
7. Multinomial distribution.

For each distribution:
- Generate random samples.
- Calculate theoretical and empirical mean.
- Calculate theoretical and empirical variance.
- Plot its PMF or PDF.
- Plot its CDF where applicable.

Finally, compare the empirical and theoretical results and explain why they may differ for finite samples.

