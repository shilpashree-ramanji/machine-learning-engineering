
import numpy as np
import matplotlib.pyplot as plt
from scipy.misc import derivative


# ============================================================
# 1. BASIC FUNCTIONS
# ============================================================

x = np.linspace(-10, 10, 500)

linear = 3 * x + 2
quadratic = x**2 + 2 * x + 1
polynomial = 2 * x**3 + 3 * x**2 + 4 * x + 5

plt.figure(figsize=(9, 5))
plt.plot(x, linear, label="Linear")
plt.plot(x, quadratic, label="Quadratic")
plt.plot(x, polynomial, label="Polynomial")
plt.title("Mathematical Functions")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 2. EXPONENTIAL AND LOGARITHMIC FUNCTIONS
# ============================================================

x_exp = np.linspace(-3, 3, 500)

exponential = np.exp(x_exp)

x_log = np.linspace(0.01, 10, 500)
logarithmic = np.log(x_log)

plt.figure(figsize=(9, 5))
plt.plot(x_exp, exponential, label="Exponential")
plt.plot(x_log, logarithmic, label="Natural Logarithm")
plt.title("Exponential and Logarithmic Functions")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 3. SIGMOID FUNCTION
# ============================================================

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


x = np.linspace(-10, 10, 500)

plt.figure(figsize=(9, 5))
plt.plot(x, sigmoid(x), label="Sigmoid")
plt.plot(x, sigmoid_derivative(x), label="Sigmoid Derivative")
plt.title("Sigmoid Function and Derivative")
plt.xlabel("x")
plt.ylabel("Output")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 4. RELU FUNCTION
# ============================================================

def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return np.where(x > 0, 1.0, 0.0)


x = np.linspace(-10, 10, 500)

plt.figure(figsize=(9, 5))
plt.plot(x, relu(x), label="ReLU")
plt.plot(x, relu_derivative(x), label="ReLU Derivative")
plt.title("ReLU Function and Derivative")
plt.xlabel("x")
plt.ylabel("Output")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 5. DERIVATIVE USING FIRST PRINCIPLES
# ============================================================

def f(x):
    return x**2


def analytical_derivative(x):
    return 2 * x


def forward_difference(func, x, h=1e-5):
    return (func(x + h) - func(x)) / h


def central_difference(func, x, h=1e-5):
    return (func(x + h) - func(x - h)) / (2 * h)


point = 3

print("\nNUMERICAL DIFFERENTIATION")

print("Function value:", f(point))
print("Analytical derivative:", analytical_derivative(point))
print("Forward difference:", forward_difference(f, point))
print("Central difference:", central_difference(f, point))


# ============================================================
# 6. COMPARE ANALYTICAL AND NUMERICAL DERIVATIVES
# ============================================================

x = np.linspace(-5, 5, 100)

analytical_values = analytical_derivative(x)

numerical_values = np.array([
    central_difference(f, point)
    for point in x
])

plt.figure(figsize=(9, 5))
plt.plot(x, analytical_values, label="Analytical derivative")
plt.plot(x, numerical_values, "--", label="Numerical derivative")
plt.title("Analytical vs Numerical Derivatives")
plt.xlabel("x")
plt.ylabel("Derivative")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 7. DIFFERENTIATION RULES
# ============================================================

def polynomial_function(x):
    return 4 * x**3 + 2 * x**2 + 5 * x + 7


def polynomial_derivative(x):
    return 12 * x**2 + 4 * x + 5


def product_function(x):
    return x**2 * (x + 3)


def product_derivative(x):
    return 3 * x**2 + 6 * x


def quotient_function(x):
    return x**2 / (x + 1)


def quotient_derivative(x):
    return (x**2 + 2 * x) / (x + 1)**2


point = 2

print("\nDIFFERENTIATION RULES")

print(
    "Polynomial derivative:",
    polynomial_derivative(point)
)

print(
    "Polynomial numerical derivative:",
    central_difference(polynomial_function, point)
)

print(
    "Product derivative:",
    product_derivative(point)
)

print(
    "Product numerical derivative:",
    central_difference(product_function, point)
)

print(
    "Quotient derivative:",
    quotient_derivative(point)
)

print(
    "Quotient numerical derivative:",
    central_difference(quotient_function, point)
)


# ============================================================
# 8. LIMIT APPROXIMATION
# ============================================================

def limit_function(x):
    return (x**2 - 4) / (x - 2)


print("\nLIMIT APPROXIMATION")

for value in [1.9, 1.99, 1.999, 2.001, 2.01, 2.1]:
    print(
        f"x={value:.3f}, "
        f"f(x)={limit_function(value):.6f}"
    )

# The function simplifies to x + 2 for x != 2.
# Its limit as x approaches 2 is 4.


# ============================================================
# 9. TANGENT LINE VISUALIZATION
# ============================================================

def curve(x):
    return x**2


def curve_derivative(x):
    return 2 * x


x = np.linspace(-5, 5, 500)

point = 2
function_value = curve(point)
slope = curve_derivative(point)

tangent = slope * (x - point) + function_value

plt.figure(figsize=(9, 5))
plt.plot(x, curve(x), label="f(x) = x²")
plt.plot(x, tangent, "--", label="Tangent at x = 2")
plt.scatter(point, function_value, label="Point of tangency")

plt.title("Tangent Line and Derivative")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 10. EFFECT OF NUMERICAL STEP SIZE
# ============================================================

step_sizes = [
    1e-1,
    1e-2,
    1e-3,
    1e-4,
    1e-5,
    1e-6,
    1e-7
]

point = 3
expected = analytical_derivative(point)

print("\nEFFECT OF STEP SIZE")

for h in step_sizes:

    approximation = central_difference(
        f,
        point,
        h
    )

    error = abs(expected - approximation)

    print(
        f"h={h:.0e} | "
        f"Approximation={approximation:.10f} | "
        f"Error={error:.10e}"
    )


# ============================================================
# 11. VALIDATION
# ============================================================

assert np.isclose(analytical_derivative(3), 6)

assert np.isclose(
    central_difference(f, 3),
    6,
    atol=1e-5
)

assert np.isclose(
    polynomial_derivative(2),
    61
)

assert np.isclose(
    product_derivative(2),
    24
)

assert np.isclose(
    quotient_derivative(2),
    8 / 9
)

assert np.isclose(sigmoid(0), 0.5)

assert np.isclose(relu(-5), 0)

assert np.isclose(relu(5), 5)

print("\nAll function and derivative experiments completed successfully.")
