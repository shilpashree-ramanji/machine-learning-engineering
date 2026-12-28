
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(42)
SAMPLE_SIZE = 100_000

# 1. Bernoulli Distribution
p = 0.3
bernoulli_samples = rng.binomial(1, p, SAMPLE_SIZE)

print("\nBERNOULLI DISTRIBUTION")
print("Theoretical mean:", p)
print("Empirical mean:", np.mean(bernoulli_samples))
print("Theoretical variance:", p * (1 - p))
print("Empirical variance:", np.var(bernoulli_samples))

assert abs(np.mean(bernoulli_samples) - p) < 0.01

# 2. Binomial Distribution
n, p = 10, 0.5
binomial_samples = rng.binomial(n, p, SAMPLE_SIZE)

print("\nBINOMIAL DISTRIBUTION")
print("Theoretical mean:", n * p)
print("Empirical mean:", np.mean(binomial_samples))
print("Theoretical variance:", n * p * (1 - p))
print("Empirical variance:", np.var(binomial_samples))

assert abs(np.mean(binomial_samples) - n * p) < 0.05

# 3. Poisson Distribution
lam = 5
poisson_samples = rng.poisson(lam, SAMPLE_SIZE)

print("\nPOISSON DISTRIBUTION")
print("Theoretical mean:", lam)
print("Empirical mean:", np.mean(poisson_samples))
print("Theoretical variance:", lam)
print("Empirical variance:", np.var(poisson_samples))

assert abs(np.mean(poisson_samples) - lam) < 0.05

# 4. Uniform Distribution
a, b = 0, 10
uniform_samples = rng.uniform(a, b, SAMPLE_SIZE)

uniform_mean = (a + b) / 2
uniform_variance = ((b - a) ** 2) / 12

print("\nUNIFORM DISTRIBUTION")
print("Theoretical mean:", uniform_mean)
print("Empirical mean:", np.mean(uniform_samples))
print("Theoretical variance:", uniform_variance)
print("Empirical variance:", np.var(uniform_samples))

assert abs(np.mean(uniform_samples) - uniform_mean) < 0.05

# 5. Normal Distribution
mu, sigma = 100, 15
normal_samples = rng.normal(mu, sigma, SAMPLE_SIZE)

print("\nNORMAL DISTRIBUTION")
print("Theoretical mean:", mu)
print("Empirical mean:", np.mean(normal_samples))
print("Theoretical variance:", sigma ** 2)
print("Empirical variance:", np.var(normal_samples))

assert abs(np.mean(normal_samples) - mu) < 0.15

# Z-score calculation
observed_value = 130
z_score = (observed_value - mu) / sigma

print("\nZ-SCORE")
print("Observed value:", observed_value)
print("Z-score:", z_score)
print("Probability below observed value:", stats.norm.cdf(z_score))

# 6. Exponential Distribution
lam = 0.5
exponential_samples = rng.exponential(scale=1 / lam, size=SAMPLE_SIZE)

print("\nEXPONENTIAL DISTRIBUTION")
print("Theoretical mean:", 1 / lam)
print("Empirical mean:", np.mean(exponential_samples))
print("Theoretical variance:", 1 / lam ** 2)
print("Empirical variance:", np.var(exponential_samples))

assert abs(np.mean(exponential_samples) - 1 / lam) < 0.05

# 7. Multinomial Distribution
probabilities = [0.5, 0.3, 0.2]
trials = 100

multinomial_samples = rng.multinomial(
    n=trials,
    pvals=probabilities,
    size=SAMPLE_SIZE
)

multinomial_means = np.mean(multinomial_samples, axis=0)
theoretical_means = trials * np.array(probabilities)

print("\nMULTINOMIAL DISTRIBUTION")
print("Theoretical means:", theoretical_means)
print("Empirical means:", multinomial_means)

assert np.allclose(
    multinomial_means,
    theoretical_means,
    atol=0.5
)

# 8. PMF Visualizations

x_binomial = np.arange(0, n + 1)
binomial_pmf = stats.binom.pmf(x_binomial, n=10, p=0.5)

plt.figure(figsize=(8, 5))
plt.stem(x_binomial, binomial_pmf)
plt.title("Binomial Distribution PMF")
plt.xlabel("Number of successes")
plt.ylabel("Probability")
plt.grid(alpha=0.3)
plt.show()

x_poisson = np.arange(0, 16)
poisson_pmf = stats.poisson.pmf(x_poisson, mu=5)

plt.figure(figsize=(8, 5))
plt.stem(x_poisson, poisson_pmf)
plt.title("Poisson Distribution PMF")
plt.xlabel("Number of events")
plt.ylabel("Probability")
plt.grid(alpha=0.3)
plt.show()

# 9. Normal Distribution PDF and CDF

x_normal = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 500)

normal_pdf = stats.norm.pdf(x_normal, loc=mu, scale=sigma)
normal_cdf = stats.norm.cdf(x_normal, loc=mu, scale=sigma)

plt.figure(figsize=(8, 5))
plt.plot(x_normal, normal_pdf)
plt.title("Normal Distribution PDF")
plt.xlabel("Value")
plt.ylabel("Density")
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(x_normal, normal_cdf)
plt.title("Normal Distribution CDF")
plt.xlabel("Value")
plt.ylabel("Cumulative probability")
plt.grid(alpha=0.3)
plt.show()

# 10. Exponential Distribution PDF and CDF

x_exp = np.linspace(0, 15, 500)

exp_pdf = stats.expon.pdf(x_exp, scale=1 / 0.5)
exp_cdf = stats.expon.cdf(x_exp, scale=1 / 0.5)

plt.figure(figsize=(8, 5))
plt.plot(x_exp, exp_pdf)
plt.title("Exponential Distribution PDF")
plt.xlabel("Waiting time")
plt.ylabel("Density")
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(x_exp, exp_cdf)
plt.title("Exponential Distribution CDF")
plt.xlabel("Waiting time")
plt.ylabel("Cumulative probability")
plt.grid(alpha=0.3)
plt.show()

# 11. Empirical vs Theoretical Distribution

plt.figure(figsize=(8, 5))

plt.hist(
    normal_samples,
    bins=50,
    density=True,
    alpha=0.6,
    label="Empirical distribution"
)

plt.plot(
    x_normal,
    normal_pdf,
    linewidth=2,
    label="Theoretical normal PDF"
)

plt.title("Empirical vs Theoretical Normal Distribution")
plt.xlabel("Value")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 12. Effect of Sample Size

sample_sizes = [100, 1_000, 10_000, 100_000]

print("\nEFFECT OF SAMPLE SIZE")

for size in sample_sizes:
    samples = rng.normal(mu, sigma, size)

    print(
        f"Sample size: {size:>7} | "
        f"Mean: {np.mean(samples):.3f} | "
        f"Variance: {np.var(samples):.3f}"
    )

print("\nAll probability distribution experiments completed successfully.")
