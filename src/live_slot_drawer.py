
import cv2
import json
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"
SLOTS_FILE = CONFIG_DIR / "parking_slots.json"

# USB webcam
CAMERA_INDEX = 1

# Drawing settings
slots = []
current_points = []

def mouse_callback(event, x, y, flags, param):
    global current_points

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(current_points) < 4:
            current_points.append([x, y])
            print(f"Point {len(current_points)}: ({x}, {y})")

            if len(current_points) == 4:
                print("Four corners selected. Press ENTER to save this slot.")


def save_slots():
    data = []

    for index, points in enumerate(slots, start=1):
        data.append({
            "slot_id": f"slot_{index}",
            "coordinates": points
        })

    CONFIG_DIR.mkdir(exist_ok=True)

    with open(SLOTS_FILE, "w") as file:
        json.dump(data, file, indent=4)

    print(f"\nSaved {len(slots)} parking slots.")
    print(f"Location: {SLOTS_FILE}")


def main():
    global current_points

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Cannot open USB webcam. Check camera index.")
        return

    window_name = "Live Parking Slot Drawing"

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n===== PARKING SLOT DRAWER =====")
    print("Click four corners of a parking space.")
    print("Press ENTER : Save current slot")
    print("Press U     : Undo last point")
    print("Press C     : Clear current slot")
    print("Press S     : Save all slots and exit")
    print("Press Q     : Quit without saving")
    print("===============================\n")

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                print("Cannot read webcam.")
                break

            display = frame.copy()

            # Draw completed parking slots
            for index, points in enumerate(slots, start=1):

                polygon = np.array(points, dtype=np.int32)

                cv2.polylines(
                    display, [polygon], True, (0, 255, 0), 2
                )

                x, y = points[0]

                cv2.putText(
                    display,
                    f"Slot {index}",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            # Draw points of current slot
            for point in current_points:

                cv2.circle(
                    display,
                    tuple(point),
                    6,
                    (0, 0, 255),
                    -1
                )

            # Connect current points
            if len(current_points) > 1:

                for i in range(len(current_points) - 1):

                    cv2.line(
                        display,
                        tuple(current_points[i]),
                        tuple(current_points[i + 1]),
                        (0, 0, 255),
                        2
                    )

            # Show instructions
            cv2.putText(
                display,
                f"Completed slots: {len(slots)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"Current points: {len(current_points)}/4",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF

            # ENTER: Save current parking slot
            if key in (13, 10):

                if len(current_points) == 4:

                    slots.append(current_points.copy())
                    current_points = []

                    print(f"Slot {len(slots)} added!")

                else:
                    print("Select exactly four corners first.")

            # U: Undo last point
            elif key == ord("u"):

                if current_points:
                    current_points.pop()
                    print("Last point undone.")

            # C: Clear current slot
            elif key == ord("c"):

                current_points = []
                print("Current slot cleared.")

            # S: Save all slots
            elif key == ord("s"):

                if current_points:
                    print("Finish or clear the current slot first.")
                    continue

                save_slots()
                break

            # Q: Quit without saving
            elif key == ord("q"):
                print("Exited without saving.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
