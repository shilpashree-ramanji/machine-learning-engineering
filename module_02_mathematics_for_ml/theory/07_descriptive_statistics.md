# Lesson 07 — Descriptive Statistics

## 1. Introduction

Descriptive statistics involves methods used to summarize, organize and understand datasets.

It helps data scientists and machine learning engineers understand:

- Central tendency.
- Data distribution.
- Data variability.
- Relationships between features.
- Potential outliers.

## 2. Mean

Mean is the arithmetic average of observations.

\[
\mu=\frac{\sum_{i=1}^{N}x_i}{N}
\]

Example:

\[
X=[10,20,30,40,50]
\]

\[
Mean=30
\]

Applications:
- Understanding average feature values.
- Missing value imputation.
- Dataset exploration.

## 3. Median

Median is the middle value after sorting observations.

For an odd number of observations, the median is the middle value.

For an even number, it is the average of the two middle values.

The median is more robust to extreme values than the mean.

## 4. Mode

Mode is the most frequently occurring observation.

A dataset may have:
- One mode.
- Multiple modes.
- No repeated mode.

It is useful for understanding categorical and numerical data.

## 5. Range

Range measures the difference between the maximum and minimum values.

\[
Range=X_{max}-X_{min}
\]

It gives a simple measure of total spread but is sensitive to extreme values.

## 6. Variance

Variance measures the average squared deviation from the mean.

Population variance:

\[
\sigma^2=\frac{\sum_{i=1}^{N}(x_i-\mu)^2}{N}
\]

Sample variance:

\[
s^2=\frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n-1}
\]

Population variance is used when analyzing the entire population.

Sample variance is used when estimating population variance from a sample.

## 7. Standard Deviation

Standard deviation is the square root of variance.

Population standard deviation:

\[
\sigma=\sqrt{\sigma^2}
\]

Sample standard deviation:

\[
s=\sqrt{s^2}
\]

It measures data spread in the original measurement units.

## 8. Percentiles and Quartiles

A percentile indicates the value below which a specified percentage of observations falls.

Examples:

- 25th percentile = first quartile (Q1).
- 50th percentile = median (Q2).
- 75th percentile = third quartile (Q3).

The interquartile range is:

\[
IQR=Q_3-Q_1
\]

IQR represents the spread of the middle 50% of observations.

## 9. Outlier Detection Using IQR

Potential outliers can be identified using:

Lower boundary:

\[
Q_1-1.5(IQR)
\]

Upper boundary:

\[
Q_3+1.5(IQR)
\]

Observations outside these boundaries are potential outliers.

They are not automatically errors; domain knowledge is required before removing them.

## 10. Covariance

Covariance measures how two variables vary together.

Population covariance:

\[
Cov(X,Y)=
\frac{\sum_{i=1}^{N}(x_i-\mu_X)(y_i-\mu_Y)}{N}
\]

Interpretation:

- Positive covariance: variables tend to increase together.
- Negative covariance: one tends to increase when the other decreases.
- Near-zero covariance: little linear co-variation.

Covariance depends on the measurement scales of the variables.

## 11. Correlation

Correlation measures the strength and direction of a linear relationship between two variables.

Pearson correlation:

\[
r=\frac{Cov(X,Y)}{\sigma_X\sigma_Y}
\]

Its range is:

\[
-1\leq r\leq1
\]

Interpretation:

- +1: perfect positive linear correlation.
- 0: no linear correlation.
- -1: perfect negative linear correlation.

Correlation is unitless.

Correlation does not imply causation, and zero correlation does not necessarily mean no relationship exists.

## 12. Applications in Machine Learning

### Exploratory Data Analysis

Mean, median, standard deviation and percentiles help understand the dataset before training.

### Missing Value Imputation

Mean and median are commonly used to fill missing numerical values.

### Feature Scaling

Standard deviation is used in standardization:

\[
z=\frac{x-\mu}{\sigma}
\]

### Outlier Detection

IQR can help identify unusual observations.

### Feature Analysis

Correlation and covariance help understand relationships between features.

## 13. NumPy and Pandas Operations

| Operation | Python |
|---|---|
| Mean | `np.mean(data)` |
| Median | `np.median(data)` |
| Mode | `scipy.stats.mode(data)` |
| Population variance | `np.var(data)` |
| Sample variance | `np.var(data, ddof=1)` |
| Standard deviation | `np.std(data)` |
| Percentiles | `np.percentile(data, 25)` |
| Covariance | `np.cov(x, y)` |
| Correlation | `np.corrcoef(x, y)` |
| IQR | `np.percentile(data, 75) - np.percentile(data, 25)` |

## 14. Key Takeaways

- Mean, median and mode describe central tendency.
- Variance and standard deviation measure spread.
- Range and IQR describe variability.
- Percentiles help understand distributions.
- Covariance measures how variables change together.
- Correlation measures linear association.
- IQR can identify potential outliers.
- Descriptive statistics is essential for exploratory data analysis.

## 15. Knowledge Check

1. What is the difference between mean and median?
2. Why is median more robust to outliers?
3. What does variance measure?
4. What is the difference between population and sample variance?
5. What does standard deviation represent?
6. What is the interquartile range?
7. How does IQR help identify potential outliers?
8. What is the difference between covariance and correlation?
9. Does correlation imply causation?
10. How is standard deviation used in feature scaling?

## 16. Practical Exercise

Using NumPy, Pandas and SciPy:

1. Create a numerical dataset.
2. Calculate mean, median and mode.
3. Calculate population and sample variance.
4. Calculate population and sample standard deviation.
5. Calculate range, Q1, Q2, Q3 and IQR.
6. Identify potential outliers using IQR.
7. Create two related numerical features.
8. Calculate their covariance and Pearson correlation.
9. Create a Pandas DataFrame and generate descriptive statistics using `describe()`.

**Completion criteria:** Understand central tendency, dispersion, correlation and outlier detection, and apply descriptive statistics to real datasets.