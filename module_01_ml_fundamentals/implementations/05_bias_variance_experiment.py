import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

np.random.seed(42)

X = np.linspace(0, 10, 100).reshape(-1, 1)

y = (
    np.sin(X.ravel())
    + np.random.normal(0, 0.2, 100)
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size = 0.2,
    random_state = 42
)

degrees = [1, 3, 15]

plt.figure(figsize = (12, 7))

for degree in degrees:
    model = make_pipeline(
        PolynomialFeatures(degree = degree),
        LinearRegression()
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_loss = mean_squared_error(
        y_train,
        train_predictions
    )

    test_loss = mean_squared_error(
        y_test,
        test_predictions
    )

    print(f"\n Polynomial Degree: {degree}")
    print(f"Training MSE : {train_loss:.4f}")
    print(f"Test MSE : {test_loss:.4f}")

    X_plot = np.linspace(
        0, 10, 300
    ).reshape(-1, 1)

    y_plot = model.predict(X_plot)

    plt.plot(
        X_plot,
        y_plot,
        label = f"Degree {degree}"
    )

    plt.scatter(
    X_train,
    y_train,
    color="black",
    alpha=0.5,
    label="Training data"
)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Bias-Variance Tradeoff")
plt.legend()
plt.show()
