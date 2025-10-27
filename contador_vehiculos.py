import cv2
from ultralytics import YOLO
from cvzone.Utils import putTextRect
# --- CONFIGURACIÓN ---
model = YOLO("models/yolov8n.pt")
target_classes = [2, 5, 7]  # car, bus, truck
class_names = model.names

track_hist = {}
car_in = car_out = bus_in = bus_out = truck_in = truck_out = 0

video_path = "media/videos/2video.mp4"  # Cambia por tu archivo real
cap = cv2.VideoCapture(video_path)
lineY = 270  # Ajusta según tu video

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    results = model.track(
        frame, persist=True, classes=target_classes, tracker="bytetrack.yaml"
    )
    if results and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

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

            putTextRect(frame, name, (x1, y1), scale=1, thickness=1, colorR=(0, 255, 0))
            putTextRect(
                frame,
                str(track_id),
                (x2 - 30, y2 - 10),
                scale=0.7,
                thickness=1,
                colorR=(120, 120, 120),
            )
            track_hist[track_id] = (cx, cy)

    putTextRect(
        frame, f"Car In: {car_in}", (50, 50), scale=2, thickness=2, colorR=(0, 0, 255)
    )
    putTextRect(
        frame,
        f"Car Out: {car_out}",
        (50, 100),
        scale=2,
        thickness=2,
        colorR=(255, 0, 255),
    )
    putTextRect(
        frame, f"Bus In: {bus_in}", (50, 150), scale=2, thickness=2, colorR=(0, 0, 255)
    )
    putTextRect(
        frame,
        f"Bus Out: {bus_out}",
        (50, 200),
        scale=2,
        thickness=2,
        colorR=(255, 0, 255),
    )
    putTextRect(
        frame,
        f"Truck In: {truck_in}",
        (50, 250),
        scale=2,
        thickness=2,
        colorR=(0, 0, 255),
    )
    putTextRect(
        frame,
        f"Truck Out: {truck_out}",
        (50, 300),
        scale=2,
        thickness=2,
        colorR=(255, 0, 255),
    )

    cv2.imshow("Vehicle Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
