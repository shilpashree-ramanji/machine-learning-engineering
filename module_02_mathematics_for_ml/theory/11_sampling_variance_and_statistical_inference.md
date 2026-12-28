

# Lesson 11 — Sampling, Variance and Statistical Inference

## 1. Introduction to Statistical Inference

Statistical inference is the process of using sample data to estimate population parameters, test hypotheses and draw conclusions about a larger population.

Statistics has two major branches:

| Branch | Purpose |
|---|---|
| Descriptive statistics | Summarises the data available |
| Inferential statistics | Uses sample data to draw conclusions about a population |

Example:

An e-commerce platform has 1 million customers. Instead of analysing every customer, we select 5,000 customers and estimate average spending.

The sample provides information about the larger population.

Applications in AI:
- Comparing ML models.
- Evaluating recommendation systems.
- Running A/B experiments.
- Monitoring production model performance.

## 2. Population vs Sample

### Population

The complete group of observations we want to study.

Examples:
- All customers.
- All transactions.
- All API requests.
- All model predictions.

### Sample

A subset selected from the population.

Example:

- Population: 1 million customers.
- Sample: 5,000 randomly selected customers.

### Population parameters vs sample statistics

| Population parameter | Sample statistic |
|---|---|
| Population mean (μ) | Sample mean (x̄) |
| Population variance (σ²) | Sample variance (s²) |
| Population standard deviation (σ) | Sample standard deviation (s) |
| Population proportion (p) | Sample proportion (p̂) |

A sample statistic estimates a population parameter. It is not necessarily equal to the true population parameter.

## 3. Types of Data and Measurement Scales

### 3.1 Qualitative data

Categorical data representing groups or categories.

**Nominal data:** Categories without a natural order.

Examples:
- Payment method.
- Product category.
- Country.

**Ordinal data:** Categories with a meaningful order.

Examples:
- Customer satisfaction.
- Education level.
- Product ratings.

### 3.2 Quantitative data

Numerical data representing quantities.

**Discrete data:** Countable values.

Examples:
- Number of purchases.
- Number of failed transactions.

**Continuous data:** Measurements that can take any value within a range.

Examples:
- Salary.
- Temperature.
- API response time.

### 3.3 Measurement scales

| Scale | Meaning | Example |
|---|---|---|
| Nominal | Categories without order | Payment method |
| Ordinal | Ordered categories | Satisfaction level |
| Interval | Equal intervals, no true zero | Celsius temperature |
| Ratio | Equal intervals and meaningful zero | Income, weight |

### ML connection

- Nominal features: One-hot encoding.
- Ordinal features: Ordinal encoding when ordering is meaningful.
- Numerical features: Scaling, normalization and transformations.

The measurement scale influences which mathematical operations and statistical methods are appropriate.

## 4. Sampling Techniques

Sampling is the process of selecting observations from a population.

### 4.1 Simple Random Sampling

Every population member has an equal chance of selection.

Example: Randomly selecting 1,000 customers from 100,000 customers.

### 4.2 Systematic Sampling

Select observations at regular intervals after choosing a starting point.

Example: Select every 10th customer from a list after a random starting position.

### 4.3 Stratified Sampling

Divide the population into meaningful subgroups called strata and sample from each group.

Example:

- 60% urban customers.
- 40% rural customers.

Sampling from both groups can preserve the population's composition.

### 4.4 Cluster Sampling

Divide the population into clusters, randomly select some clusters, and collect observations within those clusters.

Example: Randomly select 10 cities from 100 cities and study customers within the selected cities.

### 4.5 Convenience Sampling

Select observations that are easiest to access.

Example: Collect feedback only from customers visiting a particular store.

Convenience sampling is easy but can introduce bias.

### Sampling bias

Sampling bias occurs when the sample systematically differs from the population.

A large sample does not automatically eliminate sampling bias.

## 5. Sampling Distribution

A sampling distribution is the probability distribution of a sample statistic across repeated samples of the same size.

Example:

1. Select 100 customers.
2. Calculate their average spending.
3. Repeat the process many times.
4. Collect all the sample means.

The distribution of those sample means is the sampling distribution of the sample mean.

It helps us understand how much an estimate is expected to vary across samples.

## 6. Standard Error

Standard error measures the variability of a sample statistic across repeated samples.

For the sample mean:

\[
SE=\frac{\sigma}{\sqrt n}
\]

When population standard deviation is unknown, estimate it using:

\[
SE=\frac{s}{\sqrt n}
\]

Where:

- σ = Population standard deviation.
- s = Sample standard deviation.
- n = Sample size.

Example:

Population standard deviation = 20.

Sample size = 100.

\[
SE=\frac{20}{\sqrt{100}}=2
\]

If sample size increases to 400:

\[
SE=\frac{20}{\sqrt{400}}=1
\]

Increasing sample size reduces standard error, assuming the sampling design and variability remain comparable.

### Standard deviation vs standard error

| Standard deviation | Standard error |
|---|---|
| Measures spread of observations | Measures variability of a statistic |
| Describes data variability | Describes estimation uncertainty |
| Usually does not decrease just because sample size increases | Often decreases as sample size increases |

## 7. Central Limit Theorem (CLT)

The Central Limit Theorem states that, under suitable conditions, the sampling distribution of the sample mean approaches a normal distribution as sample size becomes sufficiently large, regardless of the original population distribution.

If the population has mean μ and standard deviation σ:

\[
E(\bar X)=\mu
\]

\[
SE(\bar X)=\frac{\sigma}{\sqrt n}
\]

For sufficiently large samples under the theorem's conditions:

\[
\bar X\approx N\left(\mu,\frac{\sigma^2}{n}\right)
\]

### Conditions

1. Observations are randomly sampled.
2. Observations are independent, or dependence is appropriately accounted for.
3. The population has finite variance.
4. Sample size is sufficiently large for the approximation.

There is no universal sample size that guarantees normality. Highly skewed or heavy-tailed populations may require larger samples.

### Why CLT matters

It allows normal-based statistical methods to be used for sample means even when the original population distribution is not normal, provided the conditions are appropriate.

Applications:
- Estimating average transaction values.
- Comparing model latency.
- A/B testing.
- Model performance evaluation.

## 8. Confidence Intervals

A confidence interval gives a range of plausible values for an unknown population parameter based on sample data.

When population standard deviation is known:

\[
CI=\bar x\pm z_{\alpha/2}\frac{\sigma}{\sqrt n}
\]

When population standard deviation is unknown:

\[
CI=\bar x\pm t_{\alpha/2,n-1}\frac{s}{\sqrt n}
\]

### Example

Given:

- Sample mean = 100.
- Population standard deviation = 20.
- Sample size = 100.
- Confidence level = 95%.

\[
SE=\frac{20}{\sqrt{100}}=2
\]

\[
ME=1.96\times2=3.92
\]

\[
CI=[96.08,103.92]
\]

### Interpretation

A 95% confidence interval means that if we repeatedly collected samples and constructed intervals using the same procedure, approximately 95% of those intervals would contain the true population parameter under the method's assumptions.

It does not mean that there is a 95% probability that the fixed population mean lies inside this particular interval.

### Common confidence levels

| Confidence level | Z critical value |
|---|---:|
| 90% | 1.645 |
| 95% | 1.960 |
| 99% | 2.576 |

Higher confidence generally produces a wider interval.

## 9. Hypothesis Testing

Hypothesis testing evaluates claims about a population using sample data.

Example:

A company introduces a new recommendation model and wants to determine whether it improves conversion rates.

### 9.1 Null Hypothesis (H₀)

Represents the baseline assumption, commonly that no effect or difference exists.

\[
H_0:\mu_{new}=\mu_{old}
\]

### 9.2 Alternative Hypothesis (H₁)

Represents the effect or difference being investigated.

\[
H_1:\mu_{new}\neq\mu_{old}
\]

### 9.3 Types of tests

**Two-tailed test:**

\[
H_1:\mu\neq\mu_0
\]

**Right-tailed test:**

\[
H_1:\mu>\mu_0
\]

**Left-tailed test:**

\[
H_1:\mu<\mu_0
\]

Choose the test direction before examining the results.

## 10. Significance Level

The significance level is the threshold used to decide whether the observed evidence is sufficiently inconsistent with the null hypothesis.

\[
\alpha=0.05
\]

A 5% significance level controls the Type I error rate at 5% when the null hypothesis is true and the test assumptions hold.

## 11. P-value

The p-value is the probability, assuming the null hypothesis is true, of observing a test statistic at least as extreme as the one obtained.

Example:

\[
p\text{-value}=0.02
\]

\[
\alpha=0.05
\]

Since:

\[
0.02<0.05
\]

Reject the null hypothesis at the 5% significance level.

### Decision rule

| Condition | Decision |
|---|---|
| p-value ≤ α | Reject H₀ |
| p-value > α | Fail to reject H₀ |

### What a p-value does not mean

A p-value of 0.02 does not mean:

- There is a 2% probability that H₀ is true.
- There is a 98% probability that H₁ is true.
- The observed effect is practically important.

Statistical significance and practical significance are different.

A model improvement from 90.00% to 90.01% may be statistically significant with a very large sample but practically unimportant.

## 12. Type I Error, Type II Error and Statistical Power

### Type I Error

Rejecting a true null hypothesis.

This is a false positive.

\[
P(Type\ I\ Error)=\alpha
\]

### Type II Error

Failing to reject a false null hypothesis.

This is a false negative.

\[
P(Type\ II\ Error)=\beta
\]

### Statistical Power

Power is the probability of correctly rejecting a false null hypothesis.

\[
Power=1-\beta
\]

Power is influenced by:
- Sample size.
- Effect size.
- Data variability.
- Significance level.
- Statistical test selection.

## 13. Common Statistical Tests

| Test | Purpose |
|---|---|
| One-sample t-test | Compare sample mean with a reference mean |
| Independent two-sample t-test | Compare two independent group means |
| Paired t-test | Compare paired measurements |
| Proportion test | Compare proportions |
| Chi-square test | Examine association between categorical variables |
| ANOVA | Compare means across three or more groups |

### One-sample t-test

Compare a sample mean with a reference value.

Example: Determine whether average API response time differs from 200 ms.

### Independent two-sample t-test

Compare means from two independent groups.

Example: Compare inference latency for Model A and Model B using independent observations.

### Paired t-test

Compare measurements from the same subjects or matched observations.

Example: Compare API latency before and after optimization on the same endpoints.

### Chi-square test

Evaluate association between categorical variables.

Example: Determine whether payment method is associated with transaction success.

### ANOVA

Compare means across three or more groups.

Example: Compare customer satisfaction across three recommendation systems.

A significant ANOVA result indicates evidence that at least one group mean differs. Additional comparisons are needed to identify which groups differ.

## 14. Correlation and Covariance

### Covariance

Measures how two variables vary together.

\[
Cov(X,Y)=E[(X-\mu_X)(Y-\mu_Y)]
\]

- Positive covariance: Variables tend to move together.
- Negative covariance: Variables tend to move in opposite directions.
- Near-zero covariance: Little linear co-movement.

### Correlation

Pearson correlation measures the strength and direction of a linear relationship.

\[
r=\frac{Cov(X,Y)}{\sigma_X\sigma_Y}
\]

Range:

\[
-1\leq r\leq1
\]

Correlation does not establish causation.

## 15. Statistical Inference in ML and AI

### A/B Testing

Compare two recommendation models using separate user groups and evaluate differences in conversion rates.

### Model Comparison

Compare model accuracy, precision, recall, F1-score or latency while accounting for sampling variability and evaluation design.

### LLM Evaluation

Compare two RAG configurations using the same evaluation question set.

Evaluate:
- Retrieval relevance.
- Answer correctness.
- Groundedness.
- Latency.

### Production Monitoring

Use statistical methods to identify meaningful changes in:
- API latency.
- Error rates.
- Token usage.
- Model failure rates.

## 16. Important Formulas

| Concept | Formula |
|---|---|
| Sample mean | \(\bar{x}=\frac{\sum x_i}{n}\) |
| Standard error | \(SE=\frac{s}{\sqrt n}\) |
| Z-score | \(Z=\frac{x-\mu}{\sigma}\) |
| CI, known σ | \(\bar{x}\pm z_{\alpha/2}\frac{\sigma}{\sqrt n}\) |
| CI, unknown σ | \(\bar{x}\pm t_{\alpha/2,n-1}\frac{s}{\sqrt n}\) |
| Statistical power | \(1-\beta\) |
| Type I error | \(\alpha\) |
| Type II error | \(\beta\) |

## 17. Knowledge Check

1. What is the difference between a population and a sample?
2. What is the difference between a parameter and a statistic?
3. How does stratified sampling differ from cluster sampling?
4. What is sampling bias?
5. What is a sampling distribution?
6. How does standard error differ from standard deviation?
7. Explain the Central Limit Theorem.
8. What does a 95% confidence interval mean?
9. What are the null and alternative hypotheses?
10. What does a p-value of 0.03 mean when α = 0.05?
11. Explain Type I and Type II errors.
12. When would you use a paired t-test?
13. Why doesn't statistical significance necessarily mean practical significance?
14. How could statistical inference help evaluate a new RAG system?

## 18. Practical Exercise

Implement the following in Python:

1. Generate a population dataset.
2. Perform simple random sampling.
3. Demonstrate systematic sampling.
4. Demonstrate stratified sampling.
5. Compare sample means across repeated samples.
6. Visualize the sampling distribution.
7. Demonstrate the Central Limit Theorem.
8. Calculate standard error.
9. Calculate 90%, 95% and 99% confidence intervals.
10. Perform a one-sample t-test.
11. Perform an independent two-sample t-test.
12. Perform a paired t-test.
13. Perform a proportion test.
14. Perform a chi-square test.
15. Perform a one-way ANOVA.
16. Interpret p-values and statistical significance.
17. Demonstrate how sample size affects confidence intervals.

### Final Engineering Challenge

Simulate an A/B test comparing two AI recommendation models.

Determine whether the observed improvement in conversion rate is statistically significant.

Then explain whether the improvement is practically meaningful.

