import cv2
import numpy as np

def segment_characters(canvas):
    """
    Input:  canvas (480x640x3) with white drawing on black
    Output: (rois, boxes)
        rois  -> list of grayscale binary images for each character
        boxes -> list of (x, y, w, h) rectangles (sorted left to right)
    """
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    # White strokes on black background -> binary
    _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    # Find connected components (each component ~ one character)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    boxes = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Chhota noise ignore karo
        if w < 20 or h < 20:
            continue

        roi = thresh[y:y + h, x:x + w]
        rois.append(roi)
        boxes.append((x, y, w, h))

    # Left → Right sort
    if boxes:
        boxes, rois = zip(*sorted(zip(boxes, rois), key=lambda b: b[0][0]))
        boxes = list(boxes)
        rois = list(rois)

    return rois, boxes