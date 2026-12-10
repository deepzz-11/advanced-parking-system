
import cv2
import json
import os
import shutil
import numpy as np

# File paths
image_path = "assets/parking_reference.jpg"
output_path = "config/parking_slots.json"
backup_path = "config/parking_slots_backup.json"

# Load reference image
image = cv2.imread(image_path)

if image is None:
    print("Error: Could not load reference image.")
    exit()

# Load existing slots
if os.path.exists(output_path):
    with open(output_path, "r") as file:
        existing_slots = json.load(file)
else:
    existing_slots = []

# Create backup before editing
if os.path.exists(output_path) and not os.path.exists(backup_path):
    shutil.copy2(output_path, backup_path)
    print("Original parking slots backed up!")

points = []
new_slots = []
editing_index = None

# Find next available slot number
slot_numbers = []

for slot in existing_slots:
    try:
        slot_numbers.append(
            int(slot["slot_id"].split("_")[1])
        )
    except (IndexError, ValueError):
        pass

next_number = max(slot_numbers, default=0) + 1

window_name = "Parking Slot Editor"


def mouse_callback(event, x, y, flags, param):
    global points

    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x, y])
        print(f"Point {len(points)}: ({x}, {y})")


cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, mouse_callback)

print("\nPARKING SLOT EDITOR")
print("-----------------------------")
print("Press 1-9 to select an existing slot.")
print("Click four corners in this order:")
print("Top-left, Top-right, Bottom-right, Bottom-left")
print("ENTER = Save edited/new slot")
print("U = Undo last point")
print("ESC = Cancel current editing")
print("N = Start adding a new slot")
print("Q = Finish and save")
print("-----------------------------\n")

while True:

    display = image.copy()

    # Draw existing slots
    for i, slot in enumerate(existing_slots):

        polygon = np.array(
            slot["coordinates"], dtype=np.int32
        )

        color = (0, 255, 0)

        if editing_index == i:
            color = (255, 255, 0)

        cv2.polylines(
            display, [polygon], True, color, 2
        )

        x, y = slot["coordinates"][0]

        cv2.putText(
            display,
            slot["slot_id"],
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Draw new slots
    for slot in new_slots:

        polygon = np.array(
            slot["coordinates"], dtype=np.int32
        )

        cv2.polylines(
            display, [polygon], True, (255, 255, 0), 2
        )

    # Draw selected points
    for point in points:

        cv2.circle(
            display,
            tuple(point),
            5,
            (0, 0, 255),
            -1
        )

    if len(points) >= 2:

        cv2.polylines(
            display,
            [np.array(points, dtype=np.int32)],
            False,
            (255, 0, 0),
            2
        )

    if editing_index is not None:
        message = (
            f"Editing {existing_slots[editing_index]['slot_id']}"
        )
    else:
        message = f"New slot: slot_{next_number}"

    cv2.putText(
        display,
        message,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    cv2.imshow(window_name, display)

    key = cv2.waitKey(20) & 0xFF

    # Select existing slot for editing
    if ord("1") <= key <= ord("9"):

        selected_number = key - ord("0")
        selected_id = f"slot_{selected_number}"

        found = False

        for i, slot in enumerate(existing_slots):

            if slot["slot_id"] == selected_id:

                editing_index = i
                points = []
                found = True

                print(f"\nSelected {selected_id}")
                print("Click its four corrected corners.")

                break

        if not found:
            print(f"{selected_id} does not exist.")

    # Start adding a new slot
    elif key == ord("n"):

        editing_index = None
        points = []

        print(f"Adding new slot_{next_number}")

    # Save edited or new slot
    elif key == 13:

        if len(points) == 4:

            if editing_index is not None:

                existing_slots[editing_index]["coordinates"] = (
                    points.copy()
                )

                print(
                    f"{existing_slots[editing_index]['slot_id']} "
                    "updated successfully!"
                )

            else:

                new_slots.append({
                    "slot_id": f"slot_{next_number}",
                    "coordinates": points.copy()
                })

                print(f"slot_{next_number} added!")

                next_number += 1

            points = []
            editing_index = None

        else:
            print("Please select exactly four corners.")

    # Undo last point
    elif key == ord("u"):

        if points:
            points.pop()
            print("Last point undone.")

    # Cancel current editing
    elif key == 27:

        points = []
        editing_index = None

        print("Current editing cancelled.")

    # Finish
    elif key == ord("q"):
        break


cv2.destroyAllWindows()

# Combine existing and newly added slots
all_slots = existing_slots + new_slots

# Save updated JSON
with open(output_path, "w") as file:
    json.dump(all_slots, file, indent=4)

print("\nEDITING COMPLETED")
print(f"Total parking slots: {len(all_slots)}")
print(f"Saved to: {output_path}")
print(f"Original backup: {backup_path}")
