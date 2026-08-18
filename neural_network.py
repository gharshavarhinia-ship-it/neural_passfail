# ============================================================
# NEURAL NETWORK FROM SCRATCH USING NUMPY
# Student Pass / Fail Classification
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. LOAD DATASET
# ============================================================

data = pd.read_csv("student_data.csv")

print("Dataset:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)


# ============================================================
# 2. SEPARATE INPUTS AND OUTPUT
# ============================================================

X = data[
    [
        "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Assignment_Score"
    ]
].values

y = data[["Pass"]].values


# ============================================================
# 3. TRAIN-TEST SPLIT
# ============================================================

np.random.seed(42)

# Shuffle the data
indices = np.random.permutation(len(X))

# 80% training
train_size = int(0.8 * len(X))

train_indices = indices[:train_size]
test_indices = indices[train_size:]

X_train = X[train_indices]
y_train = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]


# ============================================================
# 4. STANDARDIZATION
# ============================================================

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std


# ============================================================
# 5. NETWORK SIZE
# ============================================================

input_size = 4
hidden_size = 6
output_size = 1


# ============================================================
# 6. WEIGHT AND BIAS INITIALIZATION
# ============================================================

np.random.seed(42)

W1 = np.random.randn(
    input_size,
    hidden_size
) * np.sqrt(2 / input_size)

b1 = np.zeros(
    (1, hidden_size)
)

W2 = np.random.randn(
    hidden_size,
    output_size
) * np.sqrt(2 / hidden_size)

b2 = np.zeros(
    (1, output_size)
)


# ============================================================
# 7. RELU FUNCTION
# ============================================================

def relu(x):
    return np.maximum(0, x)


# ============================================================
# 8. RELU DERIVATIVE
# ============================================================

def relu_derivative(x):
    return (x > 0).astype(float)


# ============================================================
# 9. SIGMOID FUNCTION
# ============================================================

def sigmoid(x):

    x = np.clip(x, -500, 500)

    return 1 / (1 + np.exp(-x))


# ============================================================
# 10. LOSS FUNCTION
# ============================================================

def binary_cross_entropy(y_true, y_pred):

    epsilon = 1e-8

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y_true * np.log(y_pred)
        +
        (1 - y_true) * np.log(1 - y_pred)
    )

    return loss


# ============================================================
# 11. TRAINING
# ============================================================

learning_rate = 0.05
epochs = 3000

loss_history = []


for epoch in range(epochs):

    # --------------------------------------------------------
    # FORWARD PROPAGATION
    # --------------------------------------------------------

    # Input → Hidden layer
    Z1 = np.dot(X_train, W1) + b1

    # ReLU
    A1 = relu(Z1)

    # Hidden → Output layer
    Z2 = np.dot(A1, W2) + b2

    # Sigmoid
    Y_hat = sigmoid(Z2)


    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    loss = binary_cross_entropy(
        y_train,
        Y_hat
    )

    loss_history.append(loss)


    # --------------------------------------------------------
    # BACKPROPAGATION
    # --------------------------------------------------------

    m = len(X_train)

    # Output layer gradient
    dZ2 = (Y_hat - y_train) / m

    # Gradient of W2
    dW2 = np.dot(
        A1.T,
        dZ2
    )

    # Gradient of b2
    db2 = np.sum(
        dZ2,
        axis=0,
        keepdims=True
    )

    # Move backwards to hidden layer
    dA1 = np.dot(
        dZ2,
        W2.T
    )

    # ReLU derivative
    dZ1 = (
        dA1 *
        relu_derivative(Z1)
    )

    # Gradient of W1
    dW1 = np.dot(
        X_train.T,
        dZ1
    )

    # Gradient of b1
    db1 = np.sum(
        dZ1,
        axis=0,
        keepdims=True
    )


    # --------------------------------------------------------
    # GRADIENT DESCENT
    # --------------------------------------------------------

    W2 = W2 - learning_rate * dW2
    b2 = b2 - learning_rate * db2

    W1 = W1 - learning_rate * dW1
    b1 = b1 - learning_rate * db1


    # Display loss
    if epoch % 500 == 0:

        print(
            f"Epoch {epoch}, Loss = {loss:.4f}"
        )


# ============================================================
# 12. PREDICTION FUNCTION
# ============================================================

def predict(X):

    # Standardize input
    X = (X - mean) / std

    # Forward propagation
    Z1 = np.dot(X, W1) + b1

    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2

    probability = sigmoid(Z2)

    # Convert probability to Pass/Fail
    prediction = (
        probability >= 0.5
    ).astype(int)

    return probability, prediction


# ============================================================
# 13. TEST THE MODEL
# ============================================================

probabilities, predictions = predict(
    X_test
    * std + mean
)

accuracy = np.mean(
    predictions == y_test
) * 100

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(
    f"Accuracy: {accuracy:.2f}%"
)


# ============================================================
# 14. TRAINING LOSS GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(loss_history)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "Training Loss"
)

plt.grid(True)

plt.show()


# ============================================================
# 15. NEW STUDENT PREDICTION
# ============================================================

new_student = np.array([
    [
        7,      # Study Hours
        90,     # Attendance
        80,     # Previous Marks
        85      # Assignment Score
    ]
])


probability, prediction = predict(
    new_student
)

print("\n==============================")
print("NEW STUDENT")
print("==============================")

print(
    "Study Hours:",
    new_student[0][0]
)

print(
    "Attendance:",
    new_student[0][1]
)

print(
    "Previous Marks:",
    new_student[0][2]
)

print(
    "Assignment Score:",
    new_student[0][3]
)

print(
    f"Pass Probability: {probability[0][0] * 100:.2f}%"
)


if prediction[0][0] == 1:

    print("Prediction: PASS")

else:

    print("Prediction: FAIL")