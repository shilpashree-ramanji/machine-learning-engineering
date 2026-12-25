import numpy as np
from sklearn.model_selection import train_test_split

# Step 1: Creating a Sample Dataset

X = np.arange(1000).reshape(-1, 1)
y = X.ravel() * 2

print("Original Datset: ", X.shape)

#Step 2: Split into training and temporary data

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size = 0.30,
    random_state = 42
)

# Step 3: Divide the temporary data

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size = 0.50,
    random_state = 42
)

# Step 4: Verify the split

print("Training : ", X_train.shape)
print("Validation : ", X_val.shape)
print("Testing: ", X_test.shape)
