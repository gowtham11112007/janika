import cv2

cap = cv2.VideoCapture(0)
if cap.isOpened():
    print("Camera 0 opened")
    cap.release()
else:
    print("Camera 0 failed")

cap = cv2.VideoCapture(1)
if cap.isOpened():
    print("Camera 1 opened")
    cap.release()
else:
    print("Camera 1 failed")
