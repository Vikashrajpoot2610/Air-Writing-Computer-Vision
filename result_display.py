# result_display.py

import cv2
import numpy as np

def show_result(character):
    """
    Displays prediction result in a popup window
    """
    img = np.zeros((300, 500, 3), dtype=np.uint8)

    cv2.putText(img, f"Predicted: {character}",
                (40, 160), cv2.FONT_HERSHEY_SIMPLEX,
                2, (255, 255, 255), 3)

    cv2.imshow("Recognition Result", img)
    cv2.waitKey(1500)
    cv2.destroyWindow("Recognition Result")