# emnist_recognition.py

import numpy as np
import tensorflow as tf
from emnist_labels import emnist_labels

# Load trained model
model = tf.keras.models.load_model("emnist_model.h5")

def predict_emnist(image):
    """
    image shape: (1, 28, 28, 1)
    """
    pred = model.predict(image, verbose=0)
    class_id = int(np.argmax(pred))
    
    return emnist_labels[class_id]