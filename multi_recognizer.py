import cv2
import numpy as np
from character_recognition import predict_character
from digit_recognition import predict_digit
from data_storage import save_result 


def preprocess_roi(roi):
    """
    Convert a single character ROI to the required 28x28 (float32) format.
    """
    resized = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
    norm = resized.astype("float32") / 255.0
    norm = norm.reshape(1, 28, 28, 1)
    return norm


def recognize_all(rois, mode="char"):
    """
    Recognize multiple characters/digits from ROI list.
    
    rois : list of extracted character images
    mode : 'char' for A–Z | 'digit' for 0–9
    
    Returns: list of predicted labels
    """
    results = []

    for roi in rois:
        img = preprocess_roi(roi)

        if mode == "char":
            
            label = predict_character(img)
        else:
            label = str(predict_digit(img))

        results.append(label)
        save_result(label)

    return results