
from ultralytics import YOLO

# Load the pretrained YOLOv8 Nano model
model = YOLO("yolov8n.pt")

print("YOLOv8 model loaded successfully!")

# Display the vehicle classes
vehicle_classes = ["car", "motorcycle", "bus", "truck"]

print("Vehicle classes to detect:", vehicle_classes)
