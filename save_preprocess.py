# save_preprocess.py 

import cv2
import numpy as np

def preprocess_canvas(canvas):
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    # Remove noise threshold
    _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(thresh)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    roi = thresh[y:y+h, x:x+w]

    # Resize to 20×20 before padding
    roi = cv2.resize(roi, (20, 20), interpolation=cv2.INTER_AREA)

    # Add padding → final 28×28 (EMNIST format)
    padded = np.pad(roi, ((4,4),(4,4)), mode="constant", constant_values=0)

    final = padded.reshape(1, 28, 28, 1).astype("float32") / 255.0
    return final