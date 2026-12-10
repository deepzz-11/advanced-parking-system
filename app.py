import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
COMPONENT_DIR = BASE_DIR / "roi_component"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CAMERA_INDEXES = [1]
CONFIDENCE_THRESHOLD = 0.15
OCCUPANCY_THRESHOLD = 0.20

# Improper parking alert settings
IMPROPER_PARKING_SECONDS = 3
VEHICLE_SLOT_OVERLAP_THRESHOLD = 0.15


# ==================================================
# STREAMLIT PAGE
# ==================================================

st.set_page_config(
    page_title="Advanced Parking System",
    layout="wide"
)

st.title("Advanced Parking System")

st.caption(
    "AI-powered parking occupancy detection using "
    "computer vision and the Geo-trax YOLO model."
)


# ==================================================
# ROI COMPONENT
# ==================================================

live_roi_drawer = components.declare_component(
    "live_roi_drawer",
    path=str(COMPONENT_DIR)
)


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "slots": [],
    "roi_reset_token": 0,
    "last_saved_roi_id": None,
    "monitoring": False,
    "camera": None,
    "latest_detections": [],
    "latest_slot_results": {},
    "last_detection_time": 0.0,

    # Improper parking alert system
    "vehicle_tracks": {},
    "parking_alerts": [],
    "next_track_id": 1
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# CAMERA FUNCTIONS
# ==================================================

def release_camera():
    camera = st.session_state.get("camera")

    if camera is not None:
        try:
            camera.release()
        except Exception:
            pass

    st.session_state.camera = None


def open_camera():

    release_camera()

    for index in CAMERA_INDEXES:

        camera = cv2.VideoCapture(
            index,
            cv2.CAP_DSHOW
        )

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            FRAME_WIDTH
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            FRAME_HEIGHT
        )

        camera.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        if not camera.isOpened():
            camera.release()
            continue

        for _ in range(15):

            success, frame = camera.read()

            if success and frame is not None:
                st.session_state.camera = camera
                return camera

            time.sleep(0.2)

        camera.release()

    return None


# ==================================================
# GEO-TRAX MODEL
# ==================================================

@st.cache_resource
def load_model():

    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    weights_path = hf_hub_download(
        repo_id="rfonod/geo-trax",
        filename="geotrax_hbb_yolov8s_1920_v1.pt"
    )

    return YOLO(weights_path)


# ==================================================
# VEHICLE DETECTION
# ==================================================

def detect_vehicles(model, frame):

    results = model.predict(
        frame,
        imgsz=960,
        conf=CONFIDENCE_THRESHOLD,
        iou=0.45,
        classes=[0, 1, 2, 3],
        verbose=False
    )

    detections = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            coordinates = (
                box.xyxy[0]
                .cpu()
                .numpy()
            )

            x1, y1, x2, y2 = map(
                int,
                coordinates
            )

            detections.append({
                "box": [x1, y1, x2, y2],
                "confidence": float(box.conf[0])
            })

    return detections


# ==================================================
# PARKING SLOT OCCUPANCY
# ==================================================

def calculate_occupancy(slots, detections):

    slot_results = {}

    for slot in slots:

        slot_id = slot["slot_id"]

        points = np.array(
            slot["coordinates"],
            dtype=np.float32
        )

        slot_area = abs(
            cv2.contourArea(points)
        )

        max_overlap = 0.0

        if slot_area <= 0:
            continue

        for detection in detections:

            x1, y1, x2, y2 = detection["box"]

            vehicle_polygon = np.array(
                [
                    [x1, y1],
                    [x2, y1],
                    [x2, y2],
                    [x1, y2]
                ],
                dtype=np.float32
            )

            try:

                intersection_area, _ = (
                    cv2.intersectConvexConvex(
                        points,
                        vehicle_polygon
                    )
                )

                overlap_ratio = (
                    intersection_area / slot_area
                )

                max_overlap = max(
                    max_overlap,
                    overlap_ratio
                )

            except cv2.error:
                continue

        status = (
            "OCCUPIED"
            if max_overlap >= OCCUPANCY_THRESHOLD
            else "VACANT"
        )

        slot_results[slot_id] = {
            "status": status,
            "overlap": max_overlap
        }

    return slot_results


# ==================================================
# IMPROPER PARKING ALERT DETECTION
# ==================================================

def process_improper_parking_alerts(
    slots,
    detections,
    current_time
):
    tracks = st.session_state.vehicle_tracks
    alerts = st.session_state.parking_alerts

    matched_track_ids = set()

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # ------------------------------------------
        # MATCH DETECTION WITH AN EXISTING TRACK
        # ------------------------------------------

        best_track_id = None
        best_distance = float("inf")

        for track_id, track in tracks.items():

            if track_id in matched_track_ids:
                continue

            old_x, old_y = track["center"]

            distance = (
                (center_x - old_x) ** 2
                + (center_y - old_y) ** 2
            ) ** 0.5

            if distance < 80 and distance < best_distance:
                best_distance = distance
                best_track_id = track_id

        # Create a new track if no match is found.

        if best_track_id is None:

            best_track_id = st.session_state.next_track_id
            st.session_state.next_track_id += 1

            tracks[best_track_id] = {
                "center": (center_x, center_y),
                "stationary_since": current_time,
                "last_seen": current_time,
                "alerted_conditions": set()
            }

        track = tracks[best_track_id]
        matched_track_ids.add(best_track_id)

        # ------------------------------------------
        # CHECK WHETHER THE VEHICLE IS STATIONARY
        # ------------------------------------------

        old_x, old_y = track["center"]

        movement = (
            (center_x - old_x) ** 2
            + (center_y - old_y) ** 2
        ) ** 0.5

        if movement > 15:
            track["stationary_since"] = current_time

        track["center"] = (center_x, center_y)
        track["last_seen"] = current_time

        stationary_duration = (
            current_time - track["stationary_since"]
        )

        if stationary_duration < IMPROPER_PARKING_SECONDS:
            continue

        # ------------------------------------------
        # CALCULATE OVERLAP WITH PARKING SLOTS
        # ------------------------------------------

        vehicle_polygon = np.array(
            [
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2]
            ],
            dtype=np.float32
        )

        vehicle_area = max(
            1.0,
            float((x2 - x1) * (y2 - y1))
        )

        slot_overlaps = []

        for slot in slots:

            points = np.array(
                slot["coordinates"],
                dtype=np.float32
            )

            try:

                intersection_area, _ = (
                    cv2.intersectConvexConvex(
                        points,
                        vehicle_polygon
                    )
                )

                overlap_ratio = (
                    intersection_area / vehicle_area
                )

                slot_overlaps.append(
                    (slot["slot_id"], overlap_ratio)
                )

            except cv2.error:
                continue

        # ------------------------------------------
        # IDENTIFY IMPROPER PARKING CONDITIONS
        # ------------------------------------------

        overlapping_slots = [
            slot_id
            for slot_id, ratio in slot_overlaps
            if ratio >= VEHICLE_SLOT_OVERLAP_THRESHOLD
        ]

        maximum_overlap = max(
            [ratio for _, ratio in slot_overlaps],
            default=0.0
        )

        conditions = []

        # Condition 1: Vehicle outside all parking slots.

        if maximum_overlap < VEHICLE_SLOT_OVERLAP_THRESHOLD:

            conditions.append(
                "Vehicle parked outside designated slots"
            )

        # Condition 2: Vehicle occupies multiple slots.

        if len(overlapping_slots) > 1:

            conditions.append(
                "Vehicle occupying multiple parking slots"
            )

        # Condition 3: Vehicle overlaps a slot boundary.
        # This is an approximate bounding-box-based check.

        elif (
            VEHICLE_SLOT_OVERLAP_THRESHOLD
            <= maximum_overlap < 0.70
        ):

            conditions.append(
                "Possible parking boundary violation"
            )

        # ------------------------------------------
        # GENERATE EACH ALERT ONLY ONCE PER TRACK
        # ------------------------------------------

        for condition in conditions:

            if condition not in track["alerted_conditions"]:

                alert = {
                    "vehicle_id": best_track_id,
                    "message": condition,
                    "time": time.strftime(
                        "%H:%M:%S",
                        time.localtime(current_time)
                    )
                }

                alerts.append(alert)

                track["alerted_conditions"].add(
                    condition
                )

    # ----------------------------------------------
    # REMOVE VEHICLES THAT HAVE LEFT THE CAMERA VIEW
    # ----------------------------------------------

    expired_tracks = [
        track_id
        for track_id, track in tracks.items()
        if current_time - track["last_seen"] > 2.0
    ]

    for track_id in expired_tracks:
        del tracks[track_id]

    # Keep the latest 20 alerts.

    st.session_state.parking_alerts = alerts[-20:]

    return st.session_state.parking_alerts


# ==================================================
# DRAW RESULTS
# ==================================================

def draw_results(
    frame,
    slots,
    detections,
    slot_results
):

    output = frame.copy()

    # Draw manually created parking slots.

    for slot in slots:

        slot_id = slot["slot_id"]

        points = np.array(
            slot["coordinates"],
            dtype=np.int32
        )

        result = slot_results.get(
            slot_id,
            {"status": "VACANT"}
        )

        if result["status"] == "OCCUPIED":
            color = (0, 0, 255)
        else:
            color = (0, 255, 0)

        cv2.polylines(
            output,
            [points],
            True,
            color,
            2
        )

        center = np.mean(
            points,
            axis=0
        ).astype(int)

        cv2.putText(
            output,
            slot_id,
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Draw detected vehicles.

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

    return output


# ==================================================
# TABS
# ==================================================

tab_setup, tab_monitor = st.tabs(
    [
        "Parking Slot Setup",
        "Live Monitoring"
    ]
)


# ==================================================
# TAB 1: PARKING SLOT SETUP
# ==================================================

with tab_setup:

    st.header("Live Parking Slot Setup")

    st.write(
        "Draw parking-space polygons directly "
        "on the live webcam feed."
    )

    slots = st.session_state.slots

    col1, col2 = st.columns(2)

    col1.metric(
        "Parking Slots Created",
        len(slots)
    )

    col2.metric(
        "Camera Resolution",
        "640 × 480"
    )

    st.info(
        "Click at least three points around a parking "
        "space and select Save Parking ROI."
    )

    component_result = live_roi_drawer(
        reset_token=st.session_state.roi_reset_token,
        key="live_roi_component",
        default=None,
        height=700
    )

    # Process ROI save request.

    if isinstance(component_result, dict):

        if component_result.get("action") == "save_roi":

            request_id = component_result.get(
                "request_id"
            )

            if (
                request_id
                and request_id != st.session_state.last_saved_roi_id
            ):

                points = component_result.get(
                    "points",
                    []
                )

                if len(points) >= 3:

                    new_slot_number = len(
                        st.session_state.slots
                    ) + 1

                    new_slot = {
                        "slot_id": f"slot_{new_slot_number}",
                        "coordinates": [
                            [
                                int(point[0]),
                                int(point[1])
                            ]
                            for point in points
                        ]
                    }

                    st.session_state.slots.append(
                        new_slot
                    )

                    st.session_state.last_saved_roi_id = (
                        request_id
                    )

                    st.session_state.roi_reset_token += 1

                    st.success(
                        f"{new_slot['slot_id']} saved successfully!"
                    )

                    st.rerun()

                else:

                    st.warning(
                        "Please select at least three points."
                    )

    # Show only slots drawn in this session.

    st.subheader("Created Parking Slots")

    if st.session_state.slots:

        for slot in st.session_state.slots:

            st.write(
                f"{slot['slot_id']} — "
                f"{len(slot['coordinates'])} points"
            )

    else:

        st.info(
            "No parking slots created. "
            "Draw your first parking space above."
        )

    st.caption(
        "Slots are temporary and will be cleared "
        "when the application session restarts."
    )


# ==================================================
# TAB 2: LIVE MONITORING
# ==================================================

with tab_monitor:

    st.header("Live Parking Occupancy Monitoring")

    slots = st.session_state.slots

    if not slots:

        st.warning(
            "No parking slots created. "
            "Draw parking spaces in the Parking Slot Setup tab first."
        )

    else:

        st.write(
            f"Monitoring {len(slots)} manually created parking slots."
        )

        col_start, col_stop = st.columns(2)

        with col_start:

            start_clicked = st.button(
                "Start Monitoring",
                type="primary",
                use_container_width=True
            )

        with col_stop:

            stop_clicked = st.button(
                "Stop Monitoring",
                use_container_width=True
            )

        if stop_clicked:

            st.session_state.monitoring = False

            release_camera()

            st.session_state.latest_detections = []
            st.session_state.latest_slot_results = {}

            st.rerun()

        if start_clicked:

            st.session_state.monitoring = False

            release_camera()

            with st.spinner("Connecting to webcam..."):

                camera = open_camera()

            if camera is None:

                st.error(
                    "Unable to open webcam. "
                    "Stop the ROI webcam and try again."
                )

            else:

                st.session_state.monitoring = True

                st.session_state.latest_detections = []
                st.session_state.latest_slot_results = {}
                st.session_state.last_detection_time = 0.0

                st.rerun()

        video_placeholder = st.empty()
        metrics_placeholder = st.empty()

        if st.session_state.monitoring:

            try:

                with st.spinner(
                    "Loading Geo-trax vehicle detection model..."
                ):

                    model = load_model()

                @st.fragment(run_every=0.5)
                def live_monitor():

                    if not st.session_state.monitoring:
                        return

                    camera = st.session_state.camera

                    if camera is None or not camera.isOpened():

                        st.error("Camera connection lost.")

                        st.session_state.monitoring = False
                        release_camera()

                        return

                    success, frame = camera.read()

                    if not success or frame is None:

                        st.error(
                            "Unable to read webcam frame. "
                            "Check whether another application "
                            "is using the camera."
                        )

                        st.session_state.monitoring = False
                        release_camera()

                        return

                    frame = cv2.resize(
                        frame,
                        (FRAME_WIDTH, FRAME_HEIGHT)
                    )

                    current_time = time.time()

                    if (
                        current_time
                        - st.session_state.last_detection_time
                        >= 0.6
                    ):

                        detections = detect_vehicles(
                            model,
                            frame
                        )

                        st.session_state.latest_detections = detections

                        st.session_state.latest_slot_results = (
                            calculate_occupancy(
                                st.session_state.slots,
                                detections
                            )
                        )

                        process_improper_parking_alerts(
                            st.session_state.slots,
                            detections,
                            current_time
                        )

                        st.session_state.last_detection_time = (
                            current_time
                        )

                    detections = (
                        st.session_state.latest_detections
                    )

                    slot_results = (
                        st.session_state.latest_slot_results
                    )

                    output = draw_results(
                        frame,
                        st.session_state.slots,
                        detections,
                        slot_results
                    )

                    output_rgb = cv2.cvtColor(
                        output,
                        cv2.COLOR_BGR2RGB
                    )

                    video_placeholder.image(
                        output_rgb,
                        channels="RGB",
                        use_container_width=True
                    )

                    occupied = sum(
                        1
                        for result in slot_results.values()
                        if result["status"] == "OCCUPIED"
                    )

                    total = len(st.session_state.slots)

                    vacant = total - occupied

                    with metrics_placeholder.container():

                        metric1, metric2, metric3 = st.columns(3)

                        metric1.metric("Total Slots", total)
                        metric2.metric("Occupied", occupied)
                        metric3.metric("Vacant", vacant)

                        st.subheader("Individual Slot Status")

                        status_columns = st.columns(
                            min(3, total)
                        )

                        for index, slot in enumerate(
                            st.session_state.slots
                        ):

                            slot_id = slot["slot_id"]

                            result = slot_results.get(
                                slot_id,
                                {"status": "VACANT"}
                            )

                            with status_columns[
                                index % len(status_columns)
                            ]:

                                if result["status"] == "OCCUPIED":

                                    st.error(
                                        f"{slot_id}: OCCUPIED"
                                    )

                                else:

                                    st.success(
                                        f"{slot_id}: VACANT"
                                    )

                        # IMPROPER PARKING ALERTS
                        st.divider()
                        st.subheader("Improper Parking Alerts")

                        current_alerts = st.session_state.parking_alerts

                        if current_alerts:

                            for alert in reversed(current_alerts):

                                st.error(
                                    f"Vehicle {alert['vehicle_id']}: "
                                    f"{alert['message']} "
                                    f"— {alert['time']}"
                                )

                        else:

                            st.success("No improper parking detected.")

                live_monitor()

            except Exception as error:

                st.session_state.monitoring = False

                release_camera()

                st.error(
                    f"Monitoring error: {error}"
                )

        else:

            st.info(
                "Click Start Monitoring to begin live detection."
            )