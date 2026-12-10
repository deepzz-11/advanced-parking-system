
import cv2
import json
import numpy as np

from pathlib import Path
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from shapely.geometry import Polygon, box


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
SLOTS_PATH = BASE_DIR / "config" / "parking_slots.json"


# ==========================================
# 2. SETTINGS
# ==========================================

CAMERA_INDEX = 1

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CONFIDENCE = 0.15
OVERLAP_THRESHOLD = 0.25
INFERENCE_SIZE = 960

VEHICLE_CLASSES = [0, 1, 2, 3]

STABLE_DETECTIONS = 3


# ==========================================
# 3. LOAD PARKING SLOTS
# ==========================================

def load_slots():

    print("Loading parking slots...")

    if not SLOTS_PATH.exists():
        raise FileNotFoundError(
            f"Parking slots file not found: {SLOTS_PATH}"
        )

    with open(SLOTS_PATH, "r") as file:
        data = json.load(file)

    if isinstance(data, dict):
        data = data.get("slots", [])

    slots = []

    for item in data:

        points = item.get(
            "coordinates",
            item.get("points", [])
        )

        if len(points) < 3:
            continue

        polygon = Polygon(points)

        if polygon.is_valid and not polygon.is_empty:

            slots.append({
                "id": item.get(
                    "slot_id",
                    item.get("id", f"slot_{len(slots) + 1}")
                ),
                "polygon": polygon
            })

    print(f"{len(slots)} parking slots loaded.")

    return slots


# ==========================================
# 4. LOAD GEO-TRAX MODEL
# ==========================================

def load_model():

    print("\nLoading Geo-trax model...")

    weights_path = hf_hub_download(
        repo_id="rfonod/geo-trax",
        filename="geotrax_hbb_yolov8s_1920_v1.pt"
    )

    model = YOLO(weights_path)

    print("Geo-trax model loaded successfully!")

    return model


# ==========================================
# 5. CALCULATE VEHICLE OVERLAP
# ==========================================

def calculate_overlap(slot_polygon, detections):

    max_overlap = 0.0

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        vehicle_box = box(x1, y1, x2, y2)

        if vehicle_box.area <= 0:
            continue

        intersection = slot_polygon.intersection(
            vehicle_box
        ).area

        overlap_ratio = intersection / vehicle_box.area

        max_overlap = max(
            max_overlap,
            overlap_ratio
        )

    return max_overlap


# ==========================================
# 6. MAIN FUNCTION
# ==========================================

def main():

    print("\n===================================")
    print(" LIVE PARKING OCCUPANCY SYSTEM")
    print("===================================")

    # Load parking slots
    slots = load_slots()

    if not slots:
        print("No valid parking slots found.")
        return

    # Load model
    model = load_model()

    # Open webcam
    print("\nOpening USB webcam...")

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    ret, test_frame = cap.read()

    if not ret:
        print("Unable to read webcam frame.")
        cap.release()
        return

    height, width = test_frame.shape[:2]

    print(f"Camera resolution: {width} x {height}")

    # ======================================
    # 7. INITIALIZE STABILITY TRACKING
    # ======================================

    stable_states = {
        slot["id"]: False for slot in slots
    }

    candidate_states = {
        slot["id"]: None for slot in slots
    }

    consecutive_counts = {
        slot["id"]: 0 for slot in slots
    }

    last_detections = []

    frame_count = 0

    print("\nLive detection started!")
    print("Press Q to quit.")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Camera frame unavailable.")
                break

            frame_count += 1

            # Run detection every third frame
            run_detection = (frame_count % 3 == 1)

            # ==================================
            # 8. VEHICLE DETECTION
            # ==================================

            if run_detection:

                results = model.predict(
                    frame,
                    imgsz=INFERENCE_SIZE,
                    conf=CONFIDENCE,
                    iou=0.45,
                    classes=VEHICLE_CLASSES,
                    verbose=False
                )

                last_detections = []

                for result in results:

                    for detection in result.boxes:

                        x1, y1, x2, y2 = map(
                            int,
                            detection.xyxy[0].tolist()
                        )

                        confidence = float(
                            detection.conf[0]
                        )

                        class_id = int(
                            detection.cls[0]
                        )

                        last_detections.append({
                            "box": (x1, y1, x2, y2),
                            "confidence": confidence,
                            "class_id": class_id
                        })

            # ==================================
            # 9. OCCUPANCY DETECTION
            # ==================================

            statuses = []

            for slot in slots:

                slot_id = slot["id"]
                polygon = slot["polygon"]

                max_overlap = calculate_overlap(
                    polygon,
                    last_detections
                )

                raw_occupied = (
                    max_overlap >= OVERLAP_THRESHOLD
                )

                # Update stability only after a new detection
                if run_detection:

                    if raw_occupied == candidate_states[slot_id]:

                        consecutive_counts[slot_id] += 1

                    else:

                        candidate_states[slot_id] = raw_occupied
                        consecutive_counts[slot_id] = 1

                    # Accept the new state after 3
                    # consecutive matching detections
                    if (
                        consecutive_counts[slot_id]
                        >= STABLE_DETECTIONS
                    ):

                        stable_states[slot_id] = raw_occupied

                occupied = stable_states[slot_id]

                statuses.append({
                    "slot": slot,
                    "occupied": occupied,
                    "overlap": max_overlap
                })

            # ==================================
            # 10. DRAW VEHICLE BOUNDING BOXES
            # ==================================

            for detection in last_detections:

                x1, y1, x2, y2 = detection["box"]

                confidence = detection["confidence"]
                class_id = detection["class_id"]

                class_name = model.names[class_id]

                label = (
                    f"{class_name} {confidence:.2f}"
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    2
                )

            # ==================================
            # 11. DRAW PARKING SLOT BOUNDARIES
            # ==================================

            occupied_count = 0
            vacant_count = 0

            for status in statuses:

                slot = status["slot"]
                polygon = slot["polygon"]
                occupied = status["occupied"]

                points = np.array(
                    [
                        (int(x), int(y))
                        for x, y in polygon.exterior.coords
                    ],
                    dtype=np.int32
                )

                if occupied:

                    color = (0, 0, 255)
                    status_text = "OCCUPIED"

                    occupied_count += 1

                else:

                    color = (0, 255, 0)
                    status_text = "VACANT"

                    vacant_count += 1

                cv2.polylines(
                    frame,
                    [points],
                    True,
                    color,
                    2
                )

                # Display slot label
                x, y = points[0]

                cv2.putText(
                    frame,
                    f"{slot['id']}: {status_text}",
                    (x, max(y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            # ==================================
            # 12. DISPLAY PARKING STATISTICS
            # ==================================

            cv2.putText(
                frame,
                f"Vehicles detected: {len(last_detections)}",
                (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Occupied: {occupied_count} | Vacant: {vacant_count}",
                (15, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Press Q to quit",
                (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            # Show live webcam
            cv2.imshow(
                "Live Parking Occupancy Detection",
                frame
            )

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("\nCamera released.")
        print("Parking occupancy system stopped.")


# ==========================================
# 13. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
