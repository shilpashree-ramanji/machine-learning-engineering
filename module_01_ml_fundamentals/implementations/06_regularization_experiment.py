
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

np.random.seed(42)

# Generate features
X = np.random.randn(200, 10)

# Only the first three features determine the target
y = (
    5 * X[:, 0]
    + 3 * X[:, 1]
    - 2 * X[:, 2]
    + np.random.normal(0, 2, 200)
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge (L2)": Ridge(alpha=10),
    "Lasso (L1)": Lasso(alpha=0.1)
}

for name, estimator in models.items():

    model = make_pipeline(
        StandardScaler(),
        estimator
    )

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)

    print(f"\n{name}")
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Test MSE: {test_mse:.4f}")

    fitted_estimator = model.named_steps[
        estimator.__class__.__name__.lower()
    ] if False else model.steps[-1][1]

    print("Learned coefficients:", fitted_estimator.coef_)
