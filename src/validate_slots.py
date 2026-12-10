
import cv2
import json
import numpy as np

# Load reference image
image = cv2.imread("assets/parking_reference.jpg")

if image is None:
    print("Error: Reference image not found.")
    exit()

# Load parking slot coordinates
with open("config/parking_slots.json", "r") as file:
    parking_slots = json.load(file)

# Draw each parking slot
for slot in parking_slots:
    points = np.array(slot["coordinates"], dtype=np.int32)

    cv2.polylines(
        image,
        [points],
        True,
        (0, 255, 0),
        2
    )

    x, y = points[0]
    cv2.putText(
        image,
        slot["slot_id"],
        (x, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )

print(f"Displaying {len(parking_slots)} parking slots.")

cv2.imshow("Parking Slot Validation", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
