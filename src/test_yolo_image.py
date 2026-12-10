
import cv2
from ultralytics import YOLO

model = YOLO("yolov8m.pt")

image = cv2.imread("assets/parking_reference.jpg")

if image is None:
    print("Image could not be loaded!")
    exit()

print("Image size:", image.shape)

results = model.predict(
    image,
    conf=0.05,
    imgsz=1280,
    verbose=False
)

annotated = results[0].plot()

print("\nAll detected objects:")

for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    print(
        model.names[class_id],
        "Confidence:",
        round(confidence, 3)
    )

print("\nTotal objects:", len(results[0].boxes))

cv2.imshow("YOLO Test", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
