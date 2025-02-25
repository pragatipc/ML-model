import cv2
import numpy as np
import time
import os
import HandTrackingModule as htm

breshthickness = 12
eraserthickness = 50

FOLDER_PATH = "Header"
myList = os.listdir(FOLDER_PATH)
overlayList = [cv2.imread(f'{FOLDER_PATH}/{imPath}') for imPath in myList]

header = overlayList[0]
drawColor = (0, 255, 255)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

detector = htm.HandDetector(detectionCon=0.65, maxHands=1)
xp, yp = 0, 0
imageCanvas = np.zeros((720, 1280, 3), np.uint8)

count = 0

while True: 
    success, img = cap.read()
    img = cv2.flip(img, 1)
    img = detector.findHands(img)

    lmlist, bbox = detector.findPosition(img, draw=False)
    
    if len(lmlist) != 0:
        x1, y1 = lmlist[8][1:]  # Index finger tip
        x2, y2 = lmlist[12][1:] # Middle finger tip

        fingers = detector.fingersUp()

        # Selection Mode (Two Fingers Up)
        if fingers[1] and fingers[2]:
            xp, yp = 0, 0
            count = 0  # Reset counter when fingers are up

            if y1 < 125:
                if x1 < 100:
                    drawColor = (0, 255, 255)
                    header = overlayList[0]
                elif 150 < x1 < 300:
                    drawColor = (0, 0, 255)
                    header = overlayList[1]
                elif 400 < x1 < 530:
                    drawColor = (0, 255, 0)
                    header = overlayList[2]
                elif 660 < x1 < 800:
                    drawColor = (200, 50, 50)
                    header = overlayList[3]
                elif 930 < x1 < 1010:
                    drawColor = (0, 0, 0)
                    header = overlayList[4]

            cv2.rectangle(img, (x1, y1 - 25), (x2, y2 + 25), drawColor, cv2.FILLED)
        
        # Drawing Mode (Only Index Finger Up)
        elif fingers[1] and fingers[2] == 0:
            cv2.circle(img, (x1, y1), 10, drawColor, cv2.FILLED)

            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            if drawColor == (0, 0, 0):  # Erasing
                cv2.line(img, (xp, yp), (x1, y1), drawColor, eraserthickness)
                cv2.line(imageCanvas, (xp, yp), (x1, y1), drawColor, eraserthickness)
            else:
                cv2.line(img, (xp, yp), (x1, y1), drawColor, breshthickness)
                cv2.line(imageCanvas, (xp, yp), (x1, y1), drawColor, breshthickness)

            xp, yp = x1, y1

        # If all fingers are down, increment count
        elif all(f == 0 for f in fingers):
            count += 1
            if count >= 30:
                break

    img[0:120, 0:1280] = header
    cv2.imshow("Image", img)
    cv2.waitKey(1)
