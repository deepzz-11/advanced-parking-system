# Advanced Parking System Using Computer Vision

A computer vision-based smart parking system that detects vehicles, monitors parking slot occupancy, verifies parking alignment, and identifies possible improper parking using a live camera feed.

## Features

- **Live Vehicle Detection:** Detects vehicles using a YOLO-based deep learning model.
- **Parking Slot Configuration:** Allows users to mark parking slots by drawing polygon regions on the live camera feed.
- **Real-Time Occupancy Monitoring:** Identifies parking slots as occupied or vacant.
- **Parking Alignment Verification:** Checks whether detected vehicles are positioned within designated parking regions.
- **Improper Parking Alerts:** Identifies possible parking violations, including:
  - Vehicles parked outside designated parking slots.
  - Vehicles occupying multiple parking slots.
  - Possible parking boundary violations.
- **Live Dashboard:** Displays parking statistics, individual slot status, and improper parking alerts.

## Technologies Used

- Python
- OpenCV
- YOLO (Ultralytics)
- PyTorch
- NumPy
- Streamlit
- HTML, CSS and JavaScript

## System Workflow

1. Capture live video using a webcam.
2. Configure parking slots by marking polygon regions.
3. Detect vehicles in the camera feed using the YOLO model.
4. Compare vehicle detections with the configured parking regions.
5. Determine whether each parking slot is occupied or vacant.
6. Identify possible improper parking conditions.
7. Display live results and alerts through the Streamlit dashboard.

## Project Structure

```text
Advanced-Parking-System/
│
├── assets/              # Project assets
├── config/              # Configuration files
├── roi_component/       # Parking slot selection component
├── src/                 # Source code modules
├── app.py               # Streamlit application
├── main.py              # Main entry point
├── requirements.txt     # Python dependencies
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/deepzz-11/advanced-parking-system.git
```

### 2. Navigate to the project directory

```bash
cd advanced-parking-system
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the YOLO model

Download or obtain the required Geo-trax YOLO model weights separately and place them at the model path expected by the application.

**Note:** Model weight files are not included in this repository.

### 7. Run the application

```bash
streamlit run app.py
```

The Streamlit dashboard will open in your browser.

## Hardware Requirements

- Computer running Windows or another supported operating system
- USB webcam or compatible camera
- Python 3.11 recommended

## Important Notes

- Parking slots are configured through the live camera interface.
- Slot configurations are maintained in the current Streamlit session and are cleared when the session is restarted.
- Improper parking alerts use a basic vehicle-tracking approach and may require further tuning to reduce false positives.
- Camera availability and model configuration are required for live monitoring.

## Future Improvements

- More accurate vehicle tracking.
- Improved parking violation detection.
- Parking history and analytics.
- Database integration for persistent parking records.
- Improved dashboard visualization.

## Author

**deepzz-11**

GitHub: https://github.com/deepzz-11

## License

This project is developed for educational and demonstration purposes.
