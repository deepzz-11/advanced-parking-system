
import cv2
from ultralytics import YOLO

# Load the pretrained YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Vehicle class IDs in the COCO dataset
vehicle_classes = [2, 3, 5, 7]

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("Live vehicle detection started!")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read camera frame.")
        break

    # Run YOLO detection
    results = model(frame, conf=0.5, verbose=False)

    # Draw bounding boxes only for vehicles
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])

            if class_id in vehicle_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                label = f"{model.names[class_id]} {confidence:.2f}"

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), (0, 255, 0), 2
                )

                cv2.putText(
                    frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2
                )

    cv2.imshow("Parking System - Vehicle Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Vehicle detection stopped.")
