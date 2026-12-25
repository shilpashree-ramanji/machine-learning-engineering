
import numpy as np
from sklearn.linear_model import LinearRegression

# Training data
X = np.array([
    [500],
    [800],
    [1000],
    [1200],
    [1500]
])

y = np.array([25, 40, 50, 60, 75])

# Create Linear Regression model
model = LinearRegression()

# Train model
model.fit(X, y)

# Inspect learned parameters
print("Learned weight:", model.coef_)
print("Learned bias:", model.intercept_)

# Predict house price
prediction = model.predict([[1800]])

print("Predicted price:", prediction[0])
