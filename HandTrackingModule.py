import cv2
import mediapipe as mp
from typing import List, Tuple

class HandDetector:
    def __init__(self, maxHands=1, detectionCon=0.7, trackCon=0.7, draw_landmarks=True):
        self.maxHands = maxHands
        self.draw_landmarks = draw_landmarks

        self.mpHands = mp.solutions.hands
        self.mpDraw = mp.solutions.drawing_utils

        self.hands = self.mpHands.Hands(
            static_image_mode=False,
            max_num_hands=self.maxHands,
            min_detection_confidence=detectionCon,
            min_tracking_confidence=trackCon
        )

        self.results = None

    def findHands(self, img, draw=None):
        if draw is None:
            draw = self.draw_landmarks

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if draw and self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)

        return img

    def findPosition(self, img, handNo=0, draw_points=False):
        lmList: List[Tuple[int,int,int]] = []
        h, w, _ = img.shape

        if not self.results or not self.results.multi_hand_landmarks:
            return lmList

        if handNo >= len(self.results.multi_hand_landmarks):
            return lmList

        hand_landmarks = self.results.multi_hand_landmarks[handNo]

        for idx, lm in enumerate(hand_landmarks.landmark):
            cx, cy = int(lm.x * w), int(lm.y * h)
            lmList.append((idx, cx, cy))

            if draw_points:
                cv2.circle(img, (cx, cy), 5, (0, 255, 0), -1)

        return lmList

    def close(self):
        try:
            self.hands.close()
        except:
            pass