
import cv2
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

# Download pretrained vehicle detection model
print("Downloading Geo-trax model...")

weights = hf_hub_download(
    repo_id="rfonod/geo-trax",
    filename="geotrax_hbb_yolov8s_1920_v1.pt"
)

# Load model
model = YOLO(weights)

print("Geo-trax model loaded successfully!")

# Load parking image
image = cv2.imread("assets/parking_reference.jpg")

if image is None:
    print("Error: Could not load parking image!")
    exit()

print("Image dimensions:", image.shape)

# Run vehicle detection
results = model.predict(
    image,
    imgsz=1920,
    conf=0.15,
    iou=0.45,
    classes=[0, 1, 2, 3],
    verbose=False
)

# Display detected vehicles
print("\n--- VEHICLE DETECTIONS ---")

for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    print(
        f"{model.names[class_id]} | "
        f"Confidence: {confidence:.2f}"
    )

print("Total vehicles detected:", len(results[0].boxes))

# Save annotated result
annotated = results[0].plot()

cv2.imwrite("assets/geotrax_debug.jpg", annotated)

print("Saved result: assets/geotrax_debug.jpg")

# Display result
cv2.imshow("Geo-trax Vehicle Detection", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
