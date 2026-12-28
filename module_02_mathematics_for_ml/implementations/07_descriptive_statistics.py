import numpy as np
import pandas as pd
from scipy import stats

data = np.array([12, 15, 18, 20, 22, 22, 25, 28, 30, 35])

mean = np.mean(data)
median = np.median(data)
mode = stats.mode(data, keepdims=False).mode

data_range = np.max(data) - np.min(data)

population_variance = np.var(data)
sample_variance = np.var(data, ddof=1)

population_std = np.std(data)
sample_std = np.std(data, ddof=1)

q1 = np.percentile(data, 25)
q2 = np.percentile(data, 50)
q3 = np.percentile(data, 75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outliers = data[(data < lower_bound) | (data > upper_bound)]

feature_a = np.array([10, 20, 30, 40, 50])
feature_b = np.array([15, 25, 35, 45, 55])
feature_c = np.array([50, 40, 30, 20, 10])

covariance_matrix = np.cov(
    np.vstack([feature_a, feature_b, feature_c])
)

correlation_matrix = np.corrcoef(
    np.vstack([feature_a, feature_b, feature_c])
)

pearson_correlation, p_value = stats.pearsonr(feature_a, feature_b)

df = pd.DataFrame({
    "feature_a": feature_a,
    "feature_b": feature_b,
    "feature_c": feature_c
})

print("Descriptive Statistics")
print("----------------------")
print("Mean:", mean)
print("Median:", median)
print("Mode:", mode)
print("Range:", data_range)

print("\nVariance and Standard Deviation")
print("--------------------------------")
print("Population Variance:", population_variance)
print("Sample Variance:", sample_variance)
print("Population Standard Deviation:", population_std)
print("Sample Standard Deviation:", sample_std)

print("\nPercentiles and IQR")
print("-------------------")
print("Q1:", q1)
print("Q2:", q2)
print("Q3:", q3)
print("IQR:", iqr)
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)
print("Outliers:", outliers)

print("\nCovariance Matrix")
print("-----------------")
print(covariance_matrix)

print("\nCorrelation Matrix")
print("------------------")
print(correlation_matrix)

print("\nPearson Correlation")
print("-------------------")
print("Correlation:", pearson_correlation)
print("P-value:", p_value)

print("\nPandas Descriptive Summary")
print("--------------------------")
print(df.describe())

assert np.isclose(mean, 22.7)
assert np.isclose(median, 22)
assert mode == 22
assert np.isclose(data_range, 23)
assert np.isclose(sample_variance, np.var(data, ddof=1))
assert np.isclose(iqr, q3 - q1)
assert np.isclose(pearson_correlation, 1.0)
assert correlation_matrix[0, 2] < 0
assert len(outliers) == 0