
import numpy as np

rng = np.random.default_rng(42)

coin_tosses = rng.choice(["Heads", "Tails"], size=10000)
probability_heads = np.mean(coin_tosses == "Heads")

dice_rolls = rng.integers(1, 7, size=10000)
probability_even = np.mean(dice_rolls % 2 == 0)

probability_even_theoretical = 3 / 6
probability_odd_theoretical = 1 - probability_even_theoretical

first_coin_tosses = rng.choice([0, 1], size=10000)
second_coin_tosses = rng.choice([0, 1], size=10000)

probability_two_heads = np.mean(
    (first_coin_tosses == 1) & (second_coin_tosses == 1)
)

probability_two_heads_theoretical = 0.5 * 0.5

red_balls = 3
blue_balls = 2
total_balls = red_balls + blue_balls

probability_first_red = red_balls / total_balls
probability_second_red_given_first_red = (red_balls - 1) / (total_balls - 1)

probability_two_red_without_replacement = (
    probability_first_red * probability_second_red_given_first_red
)

simulated_two_red = 0

for _ in range(10000):
    balls = np.array(["Red", "Red", "Red", "Blue", "Blue"])
    selected = rng.choice(balls, size=2, replace=False)

    if np.all(selected == "Red"):
        simulated_two_red += 1

probability_two_red_simulated = simulated_two_red / 10000

probability_python = 0.40
probability_sql = 0.30
probability_both = 0.10

probability_python_or_sql = (
    probability_python + probability_sql - probability_both
)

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

probability_purchase = np.mean(purchase)

probability_purchase_given_visit = (
    np.sum(website_visit & purchase) / np.sum(website_visit)
)

probability_visit_and_purchase = np.mean(website_visit & purchase)

print("Coin Toss Simulation")
print("--------------------")
print("Empirical Probability of Heads:", probability_heads)
print("Theoretical Probability of Heads:", 0.5)

print("\nDice Simulation")
print("---------------")
print("Empirical Probability of Even:", probability_even)
print("Theoretical Probability of Even:", probability_even_theoretical)
print("Theoretical Probability of Odd:", probability_odd_theoretical)

print("\nIndependent Events")
print("------------------")
print("Empirical Probability of Two Heads:", probability_two_heads)
print("Theoretical Probability of Two Heads:", probability_two_heads_theoretical)

print("\nDependent Events")
print("----------------")
print("Probability of First Red:", probability_first_red)
print("Probability of Second Red Given First Red:", probability_second_red_given_first_red)
print("Theoretical Probability of Two Red:", probability_two_red_without_replacement)
print("Simulated Probability of Two Red:", probability_two_red_simulated)

print("\nAddition Rule")
print("-------------")
print("Probability of Python or SQL:", probability_python_or_sql)

print("\nJoint, Marginal and Conditional Probability")
print("-------------------------------------------")
print("Marginal Probability of Purchase:", probability_purchase)
print("Joint Probability of Visit and Purchase:", probability_visit_and_purchase)
print("Conditional Probability of Purchase Given Visit:", probability_purchase_given_visit)

assert abs(probability_heads - 0.5) < 0.05
assert abs(probability_even - 0.5) < 0.05
assert np.isclose(probability_even_theoretical + probability_odd_theoretical, 1.0)
assert abs(probability_two_heads - 0.25) < 0.05
assert np.isclose(probability_two_red_without_replacement, 0.3)
assert abs(probability_two_red_simulated - 0.3) < 0.05
assert np.isclose(probability_python_or_sql, 0.6)
assert np.isclose(probability_visit_and_purchase, 0.4)
assert np.isclose(probability_purchase_given_visit, 4 / 6)
