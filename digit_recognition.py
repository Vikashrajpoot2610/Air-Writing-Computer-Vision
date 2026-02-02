import numpy as np
import tensorflow as tf

# Load MNIST digit model (digit_model.h5)
digit_model = tf.keras.models.load_model("digit_model.h5")


def predict_digit(image):
    """
    Predict a digit (0–9).
    Input: image → shape (1, 28, 28, 1)
    Output: predicted digit as an integer
    """
    preds = digit_model.predict(image, verbose=0)
    return int(np.argmax(preds))