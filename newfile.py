import cv2
import mediapipe as mp
import time

from handtrackingmodule import hand_detector

pTime = 0
cap = cv2.VideoCapture(0)   
detector = hand_detector()

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmList = detector.findPosition(img)  # optional: get landmark list
    if len(lmList) != 0:
        print(lmList[8])  # print landmark list for debugging

    cTime = time.time() 
    fps = 1 / (cTime - pTime) if cTime != pTime else 0
    pTime = cTime

    cv2.putText(img, str(int(fps)), (10,70), cv2.FONT_HERSHEY_PLAIN, 3, (255,0,255), 3)
    cv2.imshow("Image", img)

    if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()