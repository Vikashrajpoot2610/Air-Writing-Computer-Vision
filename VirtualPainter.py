import cv2
import numpy as np
from HandTrackingModule import HandDetector

# canvas settings
draw_color = (255, 255, 255)  # white color
canvas = np.zeros((480, 640, 3), np.uint8)

detector = HandDetector(maxHands=1, detectionCon=0.7, trackCon=0.7)

cap = cv2.VideoCapture(0)
xp, yp = 0, 0  # previous point position

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    # find hand and landmarks
    img = detector.findHands(img, draw=True)
    lmList = detector.findPosition(img, draw_points=False)

    if len(lmList) != 0:
        x1, y1 = lmList[8][1:]   # index finger tip
        x2, y2 = lmList[12][1:]  # middle finger tip

        # selection mode (two fingers up)
        if y2 < lmList[10][2]:  # middle finger up
            xp, yp = 0, 0
            cv2.putText(img, "Selection Mode", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # drawing mode (only index finger up)
        elif y1 < lmList[6][2]:  # index finger up
            cv2.putText(img, "Drawing Mode", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            # draw line on canvas
            cv2.line(canvas, (xp, yp), (x1, y1), draw_color, 10)
            xp, yp = x1, y1

    # merge canvas with live camera feed
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 10, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
    img = cv2.bitwise_and(img, img_inv)
    img = cv2.bitwise_or(img, canvas)

    # show final result
    cv2.imshow("Air Writing", img)

    key = cv2.waitKey(1)

    if key == ord('c'):  # clear canvas
        canvas = np.zeros((480, 640, 3), np.uint8)
    if key == ord('q'):  # quit
        break

cap.release()
cv2.destroyAllWindows()