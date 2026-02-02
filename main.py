# main.py  – Multi-character UI (A–Z + 0–9), GitHub-style

import cv2
import numpy as np
from HandTrackingModule import HandDetector
from character_segmenter import segment_characters
from multi_recognizer import recognize_all

detector = HandDetector(maxHands=1)
canvas = np.zeros((480, 640, 3), np.uint8)
xp, yp = 0, 0

# default mode: characters
mode = "char"   # 'char' = A–Z, 'digit' = 0–9


def main():
    global xp, yp, canvas, mode

    print("\n==============================")
    print(" AIR WRITING (Multi-character)")
    print("==============================")
    print("Press '1' → Character mode (A–Z)")
    print("Press '2' → Digit mode (0–9)")
    print("Press 's' → Segment + Recognize")
    print("Press 'c' → Clear")
    print("Press 'q' → Quit")
    print("==============================\n")

    cap = cv2.VideoCapture(0)

    while True:
        success, img = cap.read()
        if not success:
            break

        img = cv2.flip(img, 1)

        # Hand detection
        img = detector.findHands(img)
        lmList = detector.findPosition(img)

        if lmList:
            x1, y1 = lmList[8][1:]   # index finger tip
            x2, y2 = lmList[12][1:]  # middle finger tip

            # Selection mode (2 fingers up)
            if y2 < lmList[10][2]:
                xp, yp = 0, 0
                cv2.putText(img, "Selection Mode", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Drawing mode (only index finger up)
            elif y1 < lmList[6][2]:
                cv2.putText(img, "Drawing Mode", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                # white stroke
                cv2.line(canvas, (xp, yp), (x1, y1), (255, 255, 255), 12)
                xp, yp = x1, y1

        # merge canvas + live cam
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
        inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

        final = cv2.bitwise_and(img, inv)
        final = cv2.bitwise_or(final, canvas)

        # show current mode
        mode_text = "CHAR MODE (A-Z)" if mode == "char" else "DIGIT MODE (0-9)"
        cv2.putText(final, mode_text, (10, 460),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Air Writing - Multi", final)
        key = cv2.waitKey(1) & 0xFF

        # ----- mode change -----
        if key == ord('1'):
            mode = "char"
            print("[INFO] Switched to CHARACTER mode")

        if key == ord('2'):
            mode = "digit"
            print("[INFO] Switched to DIGIT mode")

        # ----- segment & recognize -----
        if key == ord('s'):
            rois, boxes = segment_characters(canvas)

            if not rois:
                print("[INFO] No characters detected!")
            else:
                preds = recognize_all(rois, mode=mode)
                print("Predictions:", preds)

                # Copy frame for drawing boxes
                display = final.copy()
                for (x, y, w, h), label in zip(boxes, preds):
                    # green rectangle
                    cv2.rectangle(display, (x, y), (x + w, y + h),
                                  (0, 255, 0), 2)
                    # label on top
                    cv2.putText(display, label, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,
                                (0, 255, 0), 2)

                cv2.imshow("Recognition Result", display)
                cv2.waitKey(2000)
                cv2.destroyWindow("Recognition Result")

        # ----- clear canvas -----
        if key == ord('c'):
            canvas = np.zeros((480, 640, 3), np.uint8)
            xp = yp = 0
            print("[INFO] Canvas cleared")

        # ----- quit -----
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()