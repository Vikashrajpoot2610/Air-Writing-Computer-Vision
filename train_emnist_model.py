# train_emnist_model.py

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from tensorflow.keras.utils import to_categorical

# ------------------------------------
# 1. Load EMNIST Balanced Dataset
# ------------------------------------
print("[INFO] Loading EMNIST dataset...")

train_data = pd.read_csv("data/emnist-balanced-train.csv", header=None)
test_data  = pd.read_csv("data/emnist-balanced-test.csv", header=None)

X_train = train_data.iloc[:, 1:].values
y_train = train_data.iloc[:, 0].values

X_test = test_data.iloc[:, 1:].values
y_test = test_data.iloc[:, 0].values

print("[INFO] Dataset loaded.")
print("[INFO] Shapes:", X_train.shape, y_train.shape)

# ------------------------------------
# 2. Preprocess
# ------------------------------------

# Normalize images
X_train = X_train / 255.0
X_test  = X_test / 255.0

# Reshape to (28, 28, 1)
X_train = X_train.reshape(-1, 28, 28, 1)
X_test  = X_test.reshape(-1, 28, 28, 1)

# One-hot encode labels
y_train = to_categorical(y_train, num_classes=47)
y_test  = to_categorical(y_test, num_classes=47)

# ------------------------------------
# 3. Build CNN Model
# ------------------------------------

model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),

    Dense(256, activation="relu"),
    Dropout(0.4),

    Dense(47, activation="softmax")  # 47 classes
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------------------------
# 4. Train Model
# ------------------------------------

print("[INFO] Training model...")

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=12,
    batch_size=128,
    verbose=1
)

# ------------------------------------
# 5. Save Model
# ------------------------------------

model.save("emnist_model.h5")
print("[INFO] Model saved as emnist_model.h5")