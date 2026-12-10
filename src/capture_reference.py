
import cv2

cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Could not open camera.")
    exit()

print("Camera ready!")
print("Press S to capture an image.")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not read camera.")
        break

    cv2.imshow("Parking Reference Capture", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        cv2.imwrite("assets/parking_reference.jpg", frame)
        print("Reference image saved successfully!")
        break

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
