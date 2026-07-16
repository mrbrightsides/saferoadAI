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

    # Deteksi objek
    results = model(frame)

    # Gambar hasil deteksi
    annotated_frame = results[0].plot()

    # Counter
    person = 0
    car = 0
    motorcycle = 0
    bus = 0
    truck = 0

    # Hitung objek
    for box in results[0].boxes:
        cls = int(box.cls[0])
        name = model.names[cls]

        if name == "person":
            person += 1
        elif name == "car":
            car += 1
        elif name == "motorcycle":
            motorcycle += 1
        elif name == "bus":
            bus += 1
        elif name == "truck":
            truck += 1

    # Tampilkan jumlah di layar
    cv2.putText(
        annotated_frame,
        f"Person : {person}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Car : {car}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Motorcycle : {motorcycle}",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Bus : {bus}",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Truck : {truck}",
        (10, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("SafeRoad AI - Vehicle Counter", annotated_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break

cap.release()
cv2.destroyAllWindows()