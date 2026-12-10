
import cv2
import json
import numpy as np
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from shapely.geometry import Polygon, box

# ------------------------------------------------
# 1. Load pretrained Geo-trax vehicle detection model
# ------------------------------------------------

print("Loading Geo-trax model...")

weights = hf_hub_download(
    repo_id="rfonod/geo-trax",
    filename="geotrax_hbb_yolov8s_1920_v1.pt"
)

model = YOLO(weights)

print("Geo-trax model loaded successfully!")

# ------------------------------------------------
# 2. Load parking reference image
# ------------------------------------------------

image = cv2.imread("assets/parking_reference.jpg")

if image is None:
    print("Error: Could not load parking image.")
    exit()

# ------------------------------------------------
# 3. Load parking slot coordinates
# ------------------------------------------------

with open("config/parking_slots.json", "r") as file:
    parking_slots = json.load(file)

# ------------------------------------------------
# 4. Detect vehicles
# ------------------------------------------------

print("\nDetecting vehicles...")

results = model.predict(
    image,
    imgsz=1920,
    conf=0.15,
    iou=0.45,
    classes=[0, 1, 2, 3],
    verbose=False
)

vehicles = []

for detection in results[0].boxes:

    x1, y1, x2, y2 = map(int, detection.xyxy[0])
    confidence = float(detection.conf[0])
    class_id = int(detection.cls[0])

    vehicle_name = model.names[class_id]

    vehicles.append({
        "coordinates": (x1, y1, x2, y2),
        "confidence": confidence,
        "name": vehicle_name
    })

    print(
        f"{vehicle_name}: "
        f"confidence = {confidence:.2f}"
    )

print("\nTotal vehicles detected:", len(vehicles))

# ------------------------------------------------
# 5. Check vehicle-slot overlap
# ------------------------------------------------

print("\n--- PARKING SLOT STATUS ---")

OVERLAP_THRESHOLD = 0.25

for slot in parking_slots:

    slot_id = slot["slot_id"]

    slot_polygon = Polygon(slot["coordinates"])

    occupied = False
    best_overlap = 0.0

    for vehicle in vehicles:

        x1, y1, x2, y2 = vehicle["coordinates"]

        # Create vehicle bounding-box polygon
        vehicle_polygon = box(x1, y1, x2, y2)

        # Calculate intersection area
        intersection = slot_polygon.intersection(
            vehicle_polygon
        ).area

        # Calculate percentage of vehicle inside slot
        vehicle_area = vehicle_polygon.area

        if vehicle_area > 0:
            overlap_ratio = intersection / vehicle_area
        else:
            overlap_ratio = 0

        best_overlap = max(best_overlap, overlap_ratio)

        if overlap_ratio >= OVERLAP_THRESHOLD:
            occupied = True

    # Determine status and color
    if occupied:
        status = "OCCUPIED"
        color = (0, 0, 255)
    else:
        status = "VACANT"
        color = (0, 255, 0)

    print(
        f"{slot_id}: {status} "
        f"(Maximum overlap: {best_overlap:.2f})"
    )

    # Draw parking slot
    points = np.array(
        slot["coordinates"], dtype=np.int32
    )

    cv2.polylines(
        image, [points], True, color, 3
    )

    # Display slot label
    x, y = map(int, slot["coordinates"][0])

    cv2.putText(
        image,
        f"{slot_id}: {status}",
        (x, max(y - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )

# ------------------------------------------------
# 6. Draw detected vehicle boxes
# ------------------------------------------------

for vehicle in vehicles:

    x1, y1, x2, y2 = vehicle["coordinates"]

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        2
    )

# ------------------------------------------------
# 7. Display final result
# ------------------------------------------------

cv2.imwrite("assets/occupancy_result.jpg", image)

cv2.imshow("Parking Occupancy Detection", image)

print("\nResult saved to assets/occupancy_result.jpg")
print("Press any key to close the window.")

cv2.waitKey(0)
cv2.destroyAllWindows()
