import streamlit as st
import cv2
import tempfile
import numpy as np
import time
from ultralytics import YOLO


# Sidebar para conteos
def show_counts(car_in, car_out, bus_in, bus_out, truck_in, truck_out):
    st.sidebar.markdown("## Conteo de vehículos")
    st.sidebar.write(f"🚗 Car In: {car_in}")
    st.sidebar.write(f"🚗 Car Out: {car_out}")
    st.sidebar.write(f"🚌 Bus In: {bus_in}")
    st.sidebar.write(f"🚌 Bus Out: {bus_out}")
    st.sidebar.write(f"🚚 Truck In: {truck_in}")
    st.sidebar.write(f"🚚 Truck Out: {truck_out}")


st.set_page_config(page_title="Conteo de Vehículos en Tiempo Real", layout="wide")
st.title("Demo: Conteo y Tracking de Vehículos con YOLOv8 + Streamlit")

video_file = st.file_uploader("Sube un video MP4", type=["mp4", "avi", "mov"])

if video_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    video_path = tfile.name
    model = YOLO("models/yolov8n.pt")
    target_classes = [2, 5, 7]  # car, bus, truck
    class_names = model.names
    track_hist = {}
    car_in = car_out = bus_in = bus_out = truck_in = truck_out = 0
    lineY = st.slider("Posición de la línea de conteo (Y)", 100, 600, 270)
    cap = cv2.VideoCapture(video_path)
    stframe = st.empty()

    if "stop_analysis" not in st.session_state:
        st.session_state["stop_analysis"] = False

    if st.button("Detener análisis"):
        st.session_state["stop_analysis"] = True

    last_frame = None
    while cap.isOpened() and not st.session_state["stop_analysis"]:
        success, frame = cap.read()
        if not success:
            break
        last_frame = frame.copy()

        results = model.track(
            frame, persist=True, classes=target_classes, tracker="bytetrack.yaml"
        )
        boxes = []
        ids = []
        class_ids = []
        if results and hasattr(results[0], "boxes") and results[0].boxes is not None:
            b = results[0].boxes
            if b.xyxy is not None and b.id is not None and b.cls is not None:
                boxes = np.asarray(b.xyxy).astype(int)
                ids = np.asarray(b.id).astype(int)
                class_ids = np.asarray(b.cls).astype(int)

        cv2.line(frame, (0, lineY), (frame.shape[1], lineY), (255, 0, 0), 2)

        for box, track_id, class_id in zip(boxes, ids, class_ids):
            x1, y1, x2, y2 = box
            name = class_names[class_id]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

            if track_id in track_hist:
                prev_cx, prev_cy = track_hist[track_id]
                if prev_cy < lineY and cy >= lineY:
                    color = (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    if name == "car":
                        car_in += 1
                    elif name == "bus":
                        bus_in += 1
                    elif name == "truck":
                        truck_in += 1
                elif prev_cy >= lineY and cy < lineY:
                    color = (255, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    if name == "car":
                        car_out += 1
                    elif name == "bus":
                        bus_out += 1
                    elif name == "truck":
                        truck_out += 1
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(
                frame,
                name,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                str(track_id),
                (x2 - 30, y2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (120, 120, 120),
                2,
            )
            track_hist[track_id] = (cx, cy)

        cv2.putText(
            frame,
            f"Car In: {car_in}",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )
        cv2.putText(
            frame,
            f"Car Out: {car_out}",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 0, 255),
            3,
        )
        cv2.putText(
            frame,
            f"Bus In: {bus_in}",
            (50, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )
        cv2.putText(
            frame,
            f"Bus Out: {bus_out}",
            (50, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 0, 255),
            3,
        )
        cv2.putText(
            frame,
            f"Truck In: {truck_in}",
            (50, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )
        cv2.putText(
            frame,
            f"Truck Out: {truck_out}",
            (50, 300),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 0, 255),
            3,
        )

        stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
        show_counts(car_in, car_out, bus_in, bus_out, truck_in, truck_out)
        time.sleep(0.01)

    if last_frame is not None:
        stframe.image(cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB), channels="RGB")
        show_counts(car_in, car_out, bus_in, bus_out, truck_in, truck_out)
    cap.release()
    st.success("Análisis finalizado.")


# Subir video
video_file = st.file_uploader("Sube un video MP4", type=["mp4", "avi", "mov"])

if video_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    video_path = tfile.name
    # Inicialización de modelo y variables
    model = YOLO("models/yolov8n.pt")
    target_classes = [2, 5, 7]  # car, bus, truck
    class_names = model.names
    track_hist = {}
    car_in = car_out = bus_in = bus_out = truck_in = truck_out = 0
    lineY = st.slider("Posición de la línea de conteo (Y)", 100, 600, 270)
    cap = cv2.VideoCapture(video_path)
    stframe = st.empty()
    import time

    if "stop_analysis" not in st.session_state:
        st.session_state["stop_analysis"] = False

    if st.button("Detener análisis"):
        st.session_state["stop_analysis"] = True
        st.experimental_rerun()

    while cap.isOpened() and not st.session_state["stop_analysis"]:
        success, frame = cap.read()
        if not success:
            break
        time.sleep(0.01)

        results = model.track(
            frame, persist=True, classes=target_classes, tracker="bytetrack.yaml"
        )
        boxes = []
        ids = []
        class_ids = []
        if results and hasattr(results[0], "boxes") and results[0].boxes is not None:
            b = results[0].boxes
            # Verifica que existan detecciones
            if b.xyxy is not None and b.id is not None and b.cls is not None:
                boxes = np.asarray(b.xyxy).astype(int)
                ids = np.asarray(b.id).astype(int)
                class_ids = np.asarray(b.cls).astype(int)

        cv2.line(frame, (0, lineY), (frame.shape[1], lineY), (255, 0, 0), 2)

        for box, track_id, class_id in zip(boxes, ids, class_ids):
            x1, y1, x2, y2 = box
            name = class_names[class_id]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

            if track_id in track_hist:
                prev_cx, prev_cy = track_hist[track_id]
                if prev_cy < lineY and cy >= lineY:
                    color = (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    if name == "car":
                        car_in += 1
                    elif name == "bus":
                        bus_in += 1
                    elif name == "truck":
                        truck_in += 1
                elif prev_cy >= lineY and cy < lineY:
                    color = (255, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    if name == "car":
                        car_out += 1
                    elif name == "bus":
                        bus_out += 1
                    elif name == "truck":
                        truck_out += 1
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Etiqueta de clase
            cv2.putText(
                frame,
                name,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            # ID del track
            cv2.putText(
                frame,
                str(track_id),
                (x2 - 30, y2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (120, 120, 120),
                2,
            )
            track_hist[track_id] = (cx, cy)
