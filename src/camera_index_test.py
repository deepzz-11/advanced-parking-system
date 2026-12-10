
import cv2

for camera_index in range(5):

    cap = cv2.VideoCapture(camera_index)

    if cap.isOpened():

        ret, frame = cap.read()

        if ret:
            print(f"Camera {camera_index}: Working")

            cv2.imshow(
                f"Camera {camera_index}",
                frame
            )

            cv2.waitKey(2000)
            cv2.destroyAllWindows()

        else:
            print(f"Camera {camera_index}: No frame")

        cap.release()

    else:
        print(f"Camera {camera_index}: Not available")
