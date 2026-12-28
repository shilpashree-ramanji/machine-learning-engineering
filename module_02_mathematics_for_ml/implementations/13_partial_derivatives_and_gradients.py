
import numpy as np
import matplotlib.pyplot as plt
import torch


# ============================================================
# 1. MULTIVARIABLE FUNCTIONS
# ============================================================

def f(x, y):
    return x**2 + y**2


x, y = 3, 4

print("\nMULTIVARIABLE FUNCTION")
print("f(3, 4):", f(x, y))


# ============================================================
# 2. ANALYTICAL PARTIAL DERIVATIVES
# ============================================================

def partial_x(x, y):
    return 2 * x


def partial_y(x, y):
    return 2 * y


print("\nPARTIAL DERIVATIVES")
print("Partial derivative w.r.t x:", partial_x(3, 4))
print("Partial derivative w.r.t y:", partial_y(3, 4))


# ============================================================
# 3. MORE COMPLEX PARTIAL DERIVATIVES
# ============================================================

def complex_function(x, y):
    return 3 * x**2 + 4 * y**2 + 5 * x * y


def complex_partial_x(x, y):
    return 6 * x + 5 * y


def complex_partial_y(x, y):
    return 8 * y + 5 * x


print("\nCOMPLEX PARTIAL DERIVATIVES")
print("Partial x:", complex_partial_x(2, 3))
print("Partial y:", complex_partial_y(2, 3))


# ============================================================
# 4. NUMERICAL PARTIAL DERIVATIVES
# ============================================================

def numerical_partial_x(func, x, y, h=1e-5):
    return (
        func(x + h, y) - func(x - h, y)
    ) / (2 * h)


def numerical_partial_y(func, x, y, h=1e-5):
    return (
        func(x, y + h) - func(x, y - h)
    ) / (2 * h)


print("\nNUMERICAL PARTIAL DERIVATIVES")

print(
    "Numerical partial x:",
    numerical_partial_x(f, 3, 4)
)

print(
    "Numerical partial y:",
    numerical_partial_y(f, 3, 4)
)


# ============================================================
# 5. GRADIENT CALCULATION
# ============================================================

def gradient(x, y):
    return np.array([
        2 * x,
        2 * y
    ])


point = np.array([3.0, 4.0])

gradient_value = gradient(
    point[0],
    point[1]
)

print("\nGRADIENT")
print("Point:", point)
print("Gradient:", gradient_value)
print("Gradient magnitude:", np.linalg.norm(gradient_value))


# ============================================================
# 6. GRADIENT VISUALIZATION
# ============================================================

x = np.linspace(-5, 5, 30)
y = np.linspace(-5, 5, 30)

X, Y = np.meshgrid(x, y)

Z = X**2 + Y**2

U = 2 * X
V = 2 * Y

plt.figure(figsize=(9, 7))

plt.contour(X, Y, Z, levels=20)
plt.quiver(X, Y, U, V)

plt.title("Gradient Vectors on a Contour Plot")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 7. JACOBIAN MATRIX
# ============================================================

def vector_function(x, y):
    return np.array([
        x**2 + y,
        x * y
    ])


def jacobian(x, y):
    return np.array([
        [2 * x, 1],
        [y, x]
    ])


point = (3, 4)

print("\nJACOBIAN MATRIX")
print("Function output:", vector_function(*point))
print("Jacobian:")
print(jacobian(*point))


# ============================================================
# 8. NUMERICAL JACOBIAN
# ============================================================

def numerical_jacobian(func, point, h=1e-5):

    point = np.asarray(point, dtype=float)

    base_output = np.asarray(func(*point))

    jac = np.zeros(
        (len(base_output), len(point))
    )

    for i in range(len(point)):

        plus = point.copy()
        minus = point.copy()

        plus[i] += h
        minus[i] -= h

        jac[:, i] = (
            np.asarray(func(*plus))
            - np.asarray(func(*minus))
        ) / (2 * h)

    return jac


print("\nNUMERICAL JACOBIAN")
print(numerical_jacobian(vector_function, [3, 4]))


# ============================================================
# 9. HESSIAN MATRIX
# ============================================================

def hessian_function(x, y):
    return x**2 + 3 * x * y + 2 * y**2


def analytical_hessian(x, y):
    return np.array([
        [2, 3],
        [3, 4]
    ])


print("\nHESSIAN MATRIX")
print(analytical_hessian(3, 4))


# ============================================================
# 10. NUMERICAL HESSIAN
# ============================================================

def numerical_hessian(func, point, h=1e-4):

    point = np.asarray(point, dtype=float)
    dimension = len(point)

    hessian = np.zeros(
        (dimension, dimension)
    )

    f0 = func(*point)

    for i in range(dimension):

        ei = np.zeros(dimension)
        ei[i] = h

        for j in range(dimension):

            ej = np.zeros(dimension)
            ej[j] = h

            if i == j:

                hessian[i, i] = (
                    func(*(point + ei))
                    - 2 * f0
                    + func(*(point - ei))
                ) / h**2

            else:

                hessian[i, j] = (
                    func(*(point + ei + ej))
                    - func(*(point + ei - ej))
                    - func(*(point - ei + ej))
                    + func(*(point - ei - ej))
                ) / (4 * h**2)

    return hessian


print("\nNUMERICAL HESSIAN")
print(numerical_hessian(hessian_function, [3, 4]))


# ============================================================
# 11. GRADIENT DESCENT STEP
# ============================================================

def loss(w1, w2):
    return w1**2 + 2 * w2**2


def loss_gradient(w1, w2):
    return np.array([
        2 * w1,
        4 * w2
    ])


weights = np.array([3.0, 2.0])
learning_rate = 0.1

initial_loss = loss(*weights)

gradient_value = loss_gradient(*weights)

updated_weights = (
    weights - learning_rate * gradient_value
)

updated_loss = loss(*updated_weights)

print("\nGRADIENT DESCENT STEP")
print("Initial weights:", weights)
print("Initial loss:", initial_loss)
print("Gradient:", gradient_value)
print("Updated weights:", updated_weights)
print("Updated loss:", updated_loss)


# ============================================================
# 12. PYTORCH AUTOMATIC DIFFERENTIATION
# ============================================================

x = torch.tensor(3.0, requires_grad=True)
y = torch.tensor(4.0, requires_grad=True)

z = x**2 + y**2

z.backward()

print("\nPYTORCH AUTOMATIC DIFFERENTIATION")
print("Function value:", z.item())
print("Gradient w.r.t x:", x.grad.item())
print("Gradient w.r.t y:", y.grad.item())


# ============================================================
# 13. PYTORCH MULTIVARIABLE FUNCTION
# ============================================================

x = torch.tensor(3.0, requires_grad=True)
y = torch.tensor(4.0, requires_grad=True)

output = (
    3 * x**2
    + 4 * y**2
    + 5 * x * y
)

output.backward()

print("\nPYTORCH COMPLEX FUNCTION")
print("Output:", output.item())
print("Partial x:", x.grad.item())
print("Partial y:", y.grad.item())


# ============================================================
# 14. VALIDATION
# ============================================================

assert np.isclose(f(3, 4), 25)

assert np.isclose(partial_x(3, 4), 6)
assert np.isclose(partial_y(3, 4), 8)

assert np.allclose(
    gradient(3, 4),
    [6, 8]
)

assert np.allclose(
    jacobian(3, 4),
    [[6, 1], [4, 3]]
)

assert np.allclose(
    analytical_hessian(3, 4),
    [[2, 3], [3, 4]]
)

assert updated_loss < initial_loss

assert np.isclose(x.grad.item(), 18)
assert np.isclose(y.grad.item(), 44)

print("\nAll partial derivative and gradient experiments completed successfully.")
