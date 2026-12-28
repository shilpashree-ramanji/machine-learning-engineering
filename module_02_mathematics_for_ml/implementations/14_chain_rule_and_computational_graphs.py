
import numpy as np
import torch


# ============================================================
# 1. CHAIN RULE - BASIC FUNCTIONS
# ============================================================

def function(x):
    return (3 * x + 2) ** 2


def analytical_derivative(x):
    return 18 * x + 12


def numerical_derivative(func, x, h=1e-5):
    return (
        func(x + h) - func(x - h)
    ) / (2 * h)


x = 2.0

print("\nCHAIN RULE - BASIC FUNCTION")
print("Function value:", function(x))
print("Analytical derivative:", analytical_derivative(x))
print("Numerical derivative:", numerical_derivative(function, x))


# ============================================================
# 2. EXPONENTIAL CHAIN RULE
# ============================================================

def exponential_function(x):
    return np.exp(3 * x)


def exponential_derivative(x):
    return 3 * np.exp(3 * x)


x = 1.0

print("\nEXPONENTIAL CHAIN RULE")
print("Analytical derivative:", exponential_derivative(x))
print("Numerical derivative:", numerical_derivative(exponential_function, x))


# ============================================================
# 3. LOGARITHMIC CHAIN RULE
# ============================================================

def logarithmic_function(x):
    return np.log(x**2 + 1)


def logarithmic_derivative(x):
    return (2 * x) / (x**2 + 1)


x = 2.0

print("\nLOGARITHMIC CHAIN RULE")
print("Analytical derivative:", logarithmic_derivative(x))
print("Numerical derivative:", numerical_derivative(logarithmic_function, x))


# ============================================================
# 4. NESTED FUNCTION
# ============================================================

def nested_function(x):
    return (2 * x**2 + 3 * x + 1) ** 4


def nested_derivative(x):
    inner = 2 * x**2 + 3 * x + 1
    inner_derivative = 4 * x + 3

    return 4 * inner**3 * inner_derivative


x = 1.0

print("\nNESTED FUNCTION")
print("Analytical derivative:", nested_derivative(x))
print("Numerical derivative:", numerical_derivative(nested_function, x))


# ============================================================
# 5. COMPUTATIONAL GRAPH - MANUAL FORWARD PASS
# ============================================================

x = 3.0

a = x + 2
y = a**2

print("\nCOMPUTATIONAL GRAPH - FORWARD PASS")
print("Input x:", x)
print("Intermediate value a:", a)
print("Output y:", y)


# ============================================================
# 6. COMPUTATIONAL GRAPH - MANUAL BACKWARD PASS
# ============================================================

dy_da = 2 * a
da_dx = 1

dy_dx = dy_da * da_dx

print("\nCOMPUTATIONAL GRAPH - BACKWARD PASS")
print("dy/da:", dy_da)
print("da/dx:", da_dx)
print("dy/dx:", dy_dx)


# ============================================================
# 7. MULTIVARIABLE CHAIN RULE
# ============================================================

def z_function(x, y):
    return x**2 + y**2


def loss_function(x, y):
    z = z_function(x, y)
    return z**2


def loss_partial_x(x, y):
    z = z_function(x, y)
    return 4 * x * z


def loss_partial_y(x, y):
    z = z_function(x, y)
    return 4 * y * z


x, y = 3.0, 4.0

print("\nMULTIVARIABLE CHAIN RULE")
print("z:", z_function(x, y))
print("Loss:", loss_function(x, y))
print("Partial derivative w.r.t x:", loss_partial_x(x, y))
print("Partial derivative w.r.t y:", loss_partial_y(x, y))


# ============================================================
# 8. NUMPY NEURON - FORWARD PASS
# ============================================================

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


input_value = 2.0
weight = 0.5
bias = 0.1
target = 1.0

z = weight * input_value + bias
prediction = sigmoid(z)

loss = (prediction - target) ** 2

print("\nNUMPY NEURON - FORWARD PASS")
print("Weighted input:", z)
print("Prediction:", prediction)
print("Loss:", loss)


# ============================================================
# 9. NUMPY NEURON - BACKWARD PASS
# ============================================================

d_loss_d_prediction = 2 * (prediction - target)

d_prediction_d_z = (
    prediction * (1 - prediction)
)

d_z_d_weight = input_value
d_z_d_bias = 1.0

d_loss_d_weight = (
    d_loss_d_prediction
    * d_prediction_d_z
    * d_z_d_weight
)

d_loss_d_bias = (
    d_loss_d_prediction
    * d_prediction_d_z
    * d_z_d_bias
)

print("\nNUMPY NEURON - BACKWARD PASS")
print("Loss gradient w.r.t prediction:", d_loss_d_prediction)
print("Sigmoid derivative:", d_prediction_d_z)
print("Loss gradient w.r.t weight:", d_loss_d_weight)
print("Loss gradient w.r.t bias:", d_loss_d_bias)


# ============================================================
# 10. NUMERICAL GRADIENT CHECK
# ============================================================

def neuron_loss(weight, bias):

    z = weight * input_value + bias
    prediction = sigmoid(z)

    return (prediction - target) ** 2


numerical_weight_gradient = (
    neuron_loss(weight + 1e-5, bias)
    - neuron_loss(weight - 1e-5, bias)
) / (2 * 1e-5)

numerical_bias_gradient = (
    neuron_loss(weight, bias + 1e-5)
    - neuron_loss(weight, bias - 1e-5)
) / (2 * 1e-5)

print("\nNUMERICAL GRADIENT CHECK")
print("Analytical weight gradient:", d_loss_d_weight)
print("Numerical weight gradient:", numerical_weight_gradient)

print("Analytical bias gradient:", d_loss_d_bias)
print("Numerical bias gradient:", numerical_bias_gradient)


# ============================================================
# 11. PYTORCH NEURON - FORWARD AND BACKWARD PASS
# ============================================================

torch_input = torch.tensor(input_value)
torch_weight = torch.tensor(weight, requires_grad=True)
torch_bias = torch.tensor(bias, requires_grad=True)
torch_target = torch.tensor(target)

torch_z = torch_weight * torch_input + torch_bias

torch_prediction = torch.sigmoid(torch_z)

torch_loss = (
    torch_prediction - torch_target
) ** 2

torch_loss.backward()

print("\nPYTORCH NEURON")
print("Prediction:", torch_prediction.item())
print("Loss:", torch_loss.item())
print("Weight gradient:", torch_weight.grad.item())
print("Bias gradient:", torch_bias.grad.item())


# ============================================================
# 12. COMPARE NUMPY AND PYTORCH GRADIENTS
# ============================================================

print("\nGRADIENT COMPARISON")

print(
    "Weight gradients match:",
    np.isclose(
        d_loss_d_weight,
        torch_weight.grad.item(),
        atol=1e-6
    )
)

print(
    "Bias gradients match:",
    np.isclose(
        d_loss_d_bias,
        torch_bias.grad.item(),
        atol=1e-6
    )
)


# ============================================================
# 13. VALIDATION
# ============================================================

assert np.isclose(
    analytical_derivative(2),
    numerical_derivative(function, 2),
    atol=1e-5
)

assert np.isclose(
    dy_dx,
    10
)

assert np.isclose(
    d_loss_d_weight,
    numerical_weight_gradient,
    atol=1e-5
)

assert np.isclose(
    d_loss_d_bias,
    numerical_bias_gradient,
    atol=1e-5
)

assert np.isclose(
    d_loss_d_weight,
    torch_weight.grad.item(),
    atol=1e-6
)

assert np.isclose(
    d_loss_d_bias,
    torch_bias.grad.item(),
    atol=1e-6
)

print("\nAll chain rule and computational graph experiments completed successfully.")
