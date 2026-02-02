import cv2
from HandTrackingModule import HandDetector

def main():
    # open webcam
    cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("ERROR: Cannot open camera. Try changing cv2.VideoCapture(0) to 1 or 2.")
        return

    detector = HandDetector()

    while True:
        success, img = cap.read()
        if not success:
            break

        # detect hands
        img = detector.findHands(img)
        lmList = detector.findPosition(img)

        # show result
        cv2.imshow("Camera - Air Writing", img)

        # quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()