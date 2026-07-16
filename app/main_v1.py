from ultralytics import YOLO
import cv2

# Memuat model YOLO
model = YOLO("yolo11n.pt")

# Membuka webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam tidak dapat dibuka.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    cv2.imshow("SafeRoad AI", annotated_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break

cap.release()
cv2.destroyAllWindows()