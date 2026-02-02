# train_cnn_model.py

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# ---------------- CONFIG ----------------
DATA_PATH = os.path.join("data", "A_Z Handwritten Data.csv")  # Kaggle file
MODEL_PATH = "model.h5"
NUM_CLASSES = 26  # A–Z

# ---------------- LOAD DATA ----------------
print("[INFO] Loading dataset...")
data = pd.read_csv(DATA_PATH).values    # shape: (N, 785)

y = data[:, 0].astype("int")           # first column = label
X = data[:, 1:].astype("float32")      # remaining = pixels

print("[INFO] Raw X shape:", X.shape)
print("[INFO] Raw y shape:", y.shape)

# ---------------- PREPROCESS ----------------
# normalize 0–1
X = X / 255.0

# reshape to (N, 28, 28, 1)
X = X.reshape(-1, 28, 28, 1)

# one-hot labels
y_cat = to_categorical(y, NUM_CLASSES)

# train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, stratify=y, random_state=42
)

print("[INFO] Train:", X_train.shape, " Test:", X_test.shape)

# ---------------- BUILD CNN MODEL ----------------
def build_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),

        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),

        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


model = build_model()
model.summary()

# ---------------- CALLBACKS ----------------
checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=3,
    restore_best_weights=True
)

# ---------------- TRAIN ----------------
EPOCHS = 10       # chaho to 15–20 bhi kar sakte ho
BATCH_SIZE = 128

print("[INFO] Training started...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[checkpoint, early_stop],
    verbose=1
)

# ---------------- EVAL + SAVE ----------------
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"[INFO] Test Accuracy: {acc * 100:.2f}%")

model.save(MODEL_PATH)
print(f"[INFO] Final model saved as: {MODEL_PATH}")