import cv2
from ultralytics import YOLO
from collections import defaultdict
import random
import ctypes

# -------------------------
VIDEO_PATH = "test5.mp4"
OUT_PATH = "output.mp4"
MODEL_PATH = "yolov8m.pt"
CONF_THRESHOLD = 0.55
# -------------------------

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUT_PATH, fourcc, fps, (width, height))

user32 = ctypes.windll.user32
screen_w, screen_h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

object_paths = defaultdict(list)
object_colors = {}

# ✅ Counters
vehicle_counts = defaultdict(int)
# ✅ Store last known class of each tracked object
object_current_class = {}

# ✅ COCO vehicle classes
vehicle_labels = {"car", "truck", "bus", "motorcycle", "bicycle"}

print("✅ Counting & Tracking Started...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, conf=CONF_THRESHOLD, verbose=False)

    if results and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().tolist()
        classes = results[0].boxes.cls.int().cpu().tolist()

        for box, obj_id, cls in zip(boxes, ids, classes):
            label = model.names[int(cls)]  # ✅ correct class name

            if label in vehicle_labels:

                # ✅ Correct dynamic counting logic
                if obj_id not in object_current_class:
                    object_current_class[obj_id] = label
                    vehicle_counts[label] += 1
                else:
                    # If label changed → reduce previous count & increase correct one
                    prev_label = object_current_class[obj_id]
                    if prev_label != label:
                        vehicle_counts[prev_label] -= 1
                        vehicle_counts[label] += 1
                        object_current_class[obj_id] = label

                # ✅ Drawing
                x1, y1, x2, y2 = map(int, box)
                if obj_id not in object_colors:
                    object_colors[obj_id] = (
                        random.randint(0, 255),
                        random.randint(0, 255),
                        random.randint(0, 255)
                    )
                color = object_colors[obj_id]

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label.upper()} ID:{obj_id}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                cx, cy = (x1+x2)//2, (y1+y2)//2
                object_paths[obj_id].append((cx, cy))
                for i in range(1, len(object_paths[obj_id])):
                    cv2.line(frame, object_paths[obj_id][i-1], object_paths[obj_id][i], color, 2)

    # ✅ Display Counts
    y_offset = 35
    for veh_type, count in vehicle_counts.items():
        cv2.putText(frame, f"{veh_type.upper()}: {count}", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        y_offset += 35

    out.write(frame)

    frame_show = cv2.resize(frame, (screen_w, screen_h))
    cv2.imshow("Tracking + Counting", frame_show)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("✅ Completed! Output saved:", OUT_PATH)
print("📊 Final Counts:", dict(vehicle_counts))

