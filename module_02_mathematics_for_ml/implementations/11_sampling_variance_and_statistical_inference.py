
import numpy as np
import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.proportion import proportions_ztest


rng = np.random.default_rng(42)


# ============================================================
# 1. GENERATE POPULATION DATA
# ============================================================

population = rng.exponential(scale=1000, size=100_000)

print("\nPOPULATION")
print("Population size:", len(population))
print("Population mean:", np.mean(population))
print("Population standard deviation:", np.std(population))


# ============================================================
# 2. SIMPLE RANDOM SAMPLING
# ============================================================

sample = rng.choice(population, size=1000, replace=False)

print("\nSIMPLE RANDOM SAMPLING")
print("Sample size:", len(sample))
print("Sample mean:", np.mean(sample))
print("Sample standard deviation:", np.std(sample, ddof=1))


# ============================================================
# 3. SYSTEMATIC SAMPLING
# ============================================================

sample_size = 1000
interval = len(population) // sample_size
start = rng.integers(0, interval)

systematic_sample = population[
    start::interval
][:sample_size]

print("\nSYSTEMATIC SAMPLING")
print("Sample size:", len(systematic_sample))
print("Sample mean:", np.mean(systematic_sample))


# ============================================================
# 4. STRATIFIED SAMPLING
# ============================================================

customer_data = np.concatenate([
    rng.normal(3000, 500, 5000),
    rng.normal(6000, 1000, 3000),
    rng.normal(10000, 1500, 2000)
])

customer_segments = np.array(
    ["Basic"] * 5000
    + ["Premium"] * 3000
    + ["Enterprise"] * 2000
)

stratified_parts = []

for segment in np.unique(customer_segments):
    segment_values = customer_data[
        customer_segments == segment
    ]

    selected = rng.choice(
        segment_values,
        size=int(len(segment_values) * 0.2),
        replace=False
    )

    stratified_parts.append(selected)

stratified_sample = np.concatenate(stratified_parts)

print("\nSTRATIFIED SAMPLING")
print("Sample size:", len(stratified_sample))
print("Sample mean:", np.mean(stratified_sample))


# ============================================================
# 5. SAMPLING DISTRIBUTION
# ============================================================

sample_means = []

for _ in range(5000):
    current_sample = rng.choice(
        population,
        size=100,
        replace=False
    )

    sample_means.append(np.mean(current_sample))

sample_means = np.array(sample_means)

print("\nSAMPLING DISTRIBUTION")
print("Mean of sample means:", np.mean(sample_means))
print("Population mean:", np.mean(population))
print("Standard deviation of sample means:", np.std(sample_means))


plt.figure(figsize=(9, 5))
plt.hist(sample_means, bins=40, density=True)
plt.title("Sampling Distribution of the Sample Mean")
plt.xlabel("Sample mean")
plt.ylabel("Density")
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 6. CENTRAL LIMIT THEOREM
# ============================================================

skewed_population = rng.exponential(
    scale=10,
    size=100_000
)

sample_sizes = [5, 30, 100, 500]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, size in zip(axes.flatten(), sample_sizes):

    means = []

    for _ in range(5000):
        current_sample = rng.choice(
            skewed_population,
            size=size,
            replace=True
        )

        means.append(np.mean(current_sample))

    ax.hist(means, bins=40, density=True)
    ax.set_title(f"Sample Size = {size}")
    ax.set_xlabel("Sample Mean")
    ax.set_ylabel("Density")

plt.tight_layout()
plt.show()


# ============================================================
# 7. STANDARD ERROR
# ============================================================

sample_std = np.std(sample, ddof=1)
n = len(sample)

standard_error = sample_std / np.sqrt(n)

print("\nSTANDARD ERROR")
print("Sample standard deviation:", sample_std)
print("Sample size:", n)
print("Standard error:", standard_error)


# ============================================================
# 8. CONFIDENCE INTERVALS
# ============================================================

sample_mean = np.mean(sample)
sample_std = np.std(sample, ddof=1)
n = len(sample)

print("\nCONFIDENCE INTERVALS")

for confidence in [0.90, 0.95, 0.99]:

    alpha = 1 - confidence

    critical_value = stats.t.ppf(
        1 - alpha / 2,
        df=n - 1
    )

    margin_of_error = (
        critical_value * sample_std / np.sqrt(n)
    )

    lower = sample_mean - margin_of_error
    upper = sample_mean + margin_of_error

    print(
        f"{confidence * 100:.0f}% CI: "
        f"({lower:.2f}, {upper:.2f})"
    )


# ============================================================
# 9. EFFECT OF SAMPLE SIZE ON CONFIDENCE INTERVALS
# ============================================================

print("\nEFFECT OF SAMPLE SIZE")

for size in [30, 100, 500, 1000, 5000]:

    current_sample = rng.choice(
        population,
        size=size,
        replace=False
    )

    mean = np.mean(current_sample)
    std = np.std(current_sample, ddof=1)

    se = std / np.sqrt(size)

    critical_value = stats.t.ppf(
        0.975,
        df=size - 1
    )

    margin = critical_value * se

    print(
        f"n={size:>5} | "
        f"Mean={mean:.2f} | "
        f"95% CI=({mean - margin:.2f}, {mean + margin:.2f})"
    )


# ============================================================
# 10. ONE-SAMPLE T-TEST
# ============================================================

api_latency = rng.normal(
    loc=210,
    scale=25,
    size=100
)

reference_latency = 200

t_statistic, p_value = stats.ttest_1samp(
    api_latency,
    popmean=reference_latency
)

print("\nONE-SAMPLE T-TEST")
print("Sample mean:", np.mean(api_latency))
print("Reference mean:", reference_latency)
print("T-statistic:", t_statistic)
print("P-value:", p_value)

alpha = 0.05

if p_value < alpha:
    print("Reject null hypothesis")
else:
    print("Fail to reject null hypothesis")


# ============================================================
# 11. INDEPENDENT TWO-SAMPLE T-TEST
# ============================================================

model_a_latency = rng.normal(
    loc=200,
    scale=20,
    size=100
)

model_b_latency = rng.normal(
    loc=190,
    scale=20,
    size=100
)

t_statistic, p_value = stats.ttest_ind(
    model_a_latency,
    model_b_latency,
    equal_var=False
)

print("\nINDEPENDENT TWO-SAMPLE T-TEST")
print("Model A mean:", np.mean(model_a_latency))
print("Model B mean:", np.mean(model_b_latency))
print("T-statistic:", t_statistic)
print("P-value:", p_value)


# ============================================================
# 12. PAIRED T-TEST
# ============================================================

before_optimization = rng.normal(
    loc=250,
    scale=20,
    size=100
)

after_optimization = (
    before_optimization
    - rng.normal(30, 8, size=100)
)

t_statistic, p_value = stats.ttest_rel(
    before_optimization,
    after_optimization
)

print("\nPAIRED T-TEST")
print("Before mean:", np.mean(before_optimization))
print("After mean:", np.mean(after_optimization))
print("T-statistic:", t_statistic)
print("P-value:", p_value)


# ============================================================
# 13. PROPORTION TEST
# ============================================================

conversions_a = 120
visitors_a = 1000

conversions_b = 150
visitors_b = 1000

successes = np.array([
    conversions_a,
    conversions_b
])

observations = np.array([
    visitors_a,
    visitors_b
])

z_statistic, p_value = proportions_ztest(
    count=successes,
    nobs=observations,
    alternative="two-sided"
)

print("\nPROPORTION TEST")
print("Model A conversion rate:", conversions_a / visitors_a)
print("Model B conversion rate:", conversions_b / visitors_b)
print("Z-statistic:", z_statistic)
print("P-value:", p_value)


# ============================================================
# 14. CHI-SQUARE TEST
# ============================================================

contingency_table = np.array([
    [120, 880],
    [150, 850]
])

chi2_statistic, p_value, degrees_of_freedom, expected = (
    stats.chi2_contingency(contingency_table)
)

print("\nCHI-SQUARE TEST")
print("Chi-square statistic:", chi2_statistic)
print("Degrees of freedom:", degrees_of_freedom)
print("P-value:", p_value)
print("Expected frequencies:")
print(expected)


# ============================================================
# 15. ONE-WAY ANOVA
# ============================================================

model_a_scores = rng.normal(85, 5, 100)
model_b_scores = rng.normal(88, 5, 100)
model_c_scores = rng.normal(90, 5, 100)

f_statistic, p_value = stats.f_oneway(
    model_a_scores,
    model_b_scores,
    model_c_scores
)

print("\nONE-WAY ANOVA")
print("Model A mean:", np.mean(model_a_scores))
print("Model B mean:", np.mean(model_b_scores))
print("Model C mean:", np.mean(model_c_scores))
print("F-statistic:", f_statistic)
print("P-value:", p_value)


# ============================================================
# 16. A/B TEST: AI RECOMMENDATION MODELS
# ============================================================

visitors_a = 5000
visitors_b = 5000

conversion_rate_a = 0.10
conversion_rate_b = 0.12

conversions_a = rng.binomial(
    visitors_a,
    conversion_rate_a
)

conversions_b = rng.binomial(
    visitors_b,
    conversion_rate_b
)

rate_a = conversions_a / visitors_a
rate_b = conversions_b / visitors_b

absolute_improvement = rate_b - rate_a

relative_improvement = (
    absolute_improvement / rate_a
    if rate_a > 0 else np.nan
)

z_statistic, p_value = proportions_ztest(
    count=[conversions_a, conversions_b],
    nobs=[visitors_a, visitors_b],
    alternative="two-sided"
)

print("\nAI RECOMMENDATION MODEL A/B TEST")
print("Model A conversions:", conversions_a)
print("Model B conversions:", conversions_b)

print("Model A conversion rate:", rate_a)
print("Model B conversion rate:", rate_b)

print("Absolute improvement:", absolute_improvement)
print("Relative improvement:", relative_improvement)

print("Z-statistic:", z_statistic)
print("P-value:", p_value)

if p_value < 0.05:
    print("Statistically significant difference detected.")
else:
    print("Insufficient evidence of a statistically significant difference.")


# ============================================================
# 17. FINAL VALIDATION
# ============================================================

assert len(sample) == 1000
assert len(sample_means) == 5000
assert standard_error > 0

assert np.isfinite(t_statistic)
assert 0 <= p_value <= 1

print("\nAll sampling and statistical inference experiments completed.")
