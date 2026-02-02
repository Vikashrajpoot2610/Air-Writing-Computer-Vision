
# character_recognition.py

import numpy as np
import tensorflow as tf

# Load trained CNN model
MODEL_PATH = "model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Class labels A–Z
CLASSES = [chr(ord('A') + i) for i in range(26)]

def predict_character(image):
    """
    image: input from save_preprocess.py (shape = (1, 28, 28, 1))
    returns: predicted alphabet (A-Z)
    """
    if image is None:
        return "No Input"

    # Model prediction
    preds = model.predict(image, verbose=0)
    class_id = int(np.argmax(preds))

    return CLASSES[class_id]