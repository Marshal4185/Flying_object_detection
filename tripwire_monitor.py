import cv2
import ctypes
import math
import os
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from ctypes import windll

from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None


@dataclass
class TrackState:
    track_id: int
    points: deque = field(default_factory=lambda: deque(maxlen=16))
    misses: int = 0
    cooldown: int = 0


class TripwireMonitor:
    def __init__(
        self,
        video_source,
        model_path="yolov8n.pt",
        target_classes=("sports ball",),
        conf_threshold=0.30,
        max_track_distance=65,
        max_misses=5,
        alert_cooldown=8,
        warmup_frames=10,
        line_touch_margin=0,
        alarm_path=r"C:\Users\MARSHAL\Downloads\warning.mp3",
    ):
        self.video_source = video_source
        self.model = YOLO(model_path)
        self.target_classes = set(target_classes)
        self.conf_threshold = conf_threshold
        self.max_track_distance = max_track_distance
        self.max_misses = max_misses
        self.alert_cooldown = alert_cooldown
        self.warmup_frames = warmup_frames
        self.line_touch_margin = line_touch_margin
        self.alarm_path = alarm_path

        self.boundary_line = None
        self.tracks = {}
        self.next_track_id = 0
        self.frame_index = 0

    def set_boundary_line(self, line):
        self.boundary_line = line
        print(f"Boundary line set to: {self.boundary_line}")

    def _side_of_line(self, point):
        if not self.boundary_line:
            return 0

        (x1, y1), (x2, y2) = self.boundary_line
        x, y = point
        value = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if value > 0:
            return 1
        if value < 0:
            return -1
        return 0

    def _crosses_line(self, p1, p2):
        return self._side_of_line(p1) != 0 and self._side_of_line(p2) != 0 and self._side_of_line(p1) != self._side_of_line(p2)

    def _segments_intersect(self, p1, p2, q1, q2):
        def ccw(a, b, c):
            return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

        return ccw(p1, q1, q2) != ccw(p2, q1, q2) and ccw(p1, p2, q1) != ccw(p1, p2, q2)

    def _point_to_segment_distance(self, p, a, b):
        px, py = p
        ax, ay = a
        bx, by = b
        abx = bx - ax
        aby = by - ay
        if abx == 0 and aby == 0:
            return math.hypot(px - ax, py - ay)
        t = ((px - ax) * abx + (py - ay) * aby) / float(abx * abx + aby * aby)
        t = max(0.0, min(1.0, t))
        closest_x = ax + t * abx
        closest_y = ay + t * aby
        return math.hypot(px - closest_x, py - closest_y)

    def _bbox_touches_line(self, bbox):
        if not self.boundary_line:
            return False

        x1, y1, x2, y2 = bbox
        a, b = self.boundary_line
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        edges = list(zip(corners, corners[1:] + corners[:1]))
        return any(self._segments_intersect(edge_start, edge_end, a, b) for edge_start, edge_end in edges)

    def _play_alarm(self):
        if self.alarm_path and os.path.exists(self.alarm_path):
            alias = f"alarm_{threading.get_ident()}"
            if hasattr(windll, "winmm"):
                try:
                    windll.winmm.mciSendStringW(f'open "{self.alarm_path}" type mpegvideo alias {alias}', None, 0, None)
                    windll.winmm.mciSendStringW(f'play {alias} from 0', None, 0, None)

                    status_buffer = ctypes.create_unicode_buffer(128)
                    windll.winmm.mciSendStringW(f'status {alias} length', status_buffer, 128, None)
                    try:
                        length_ms = int(status_buffer.value)
                    except Exception:
                        length_ms = 5000

                    time.sleep(max(1.0, length_ms / 1000.0))
                    windll.winmm.mciSendStringW(f'stop {alias}', None, 0, None)
                    windll.winmm.mciSendStringW(f'close {alias}', None, 0, None)
                    return
                except Exception:
                    try:
                        windll.winmm.mciSendStringW(f'close {alias}', None, 0, None)
                    except Exception:
                        pass

        if winsound is not None:
            try:
                winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)
                return
            except Exception:
                try:
                    pattern = [(1400, 120), (1800, 120), (1400, 120), (1800, 180), (1200, 200)]
                    for frequency, duration in pattern:
                        winsound.Beep(frequency, duration)
                    return
                except Exception:
                    pass

        print("\a", end="", flush=True)

    def trigger_alarm(self):
        threading.Thread(target=self._play_alarm, daemon=True).start()

    def _detect_target_object(self, frame):
        result = self.model(frame, conf=self.conf_threshold, verbose=False)[0]
        detections = []

        for box in result.boxes:
            cls_id = int(box.cls[0])
            class_name = result.names[cls_id]
            if class_name not in self.target_classes:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            detections.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "centroid": (cx, cy),
                    "conf": conf,
                    "class_name": class_name,
                }
            )

        return detections

    def _match_tracks(self, detections):
        matched_tracks = set()
        tracked = []

        for detection in detections:
            cx, cy = detection["centroid"]
            best_track_id = None
            best_distance = float("inf")

            for track_id, track in self.tracks.items():
                if track_id in matched_tracks or not track.points:
                    continue

                px, py = track.points[-1]
                distance = math.hypot(cx - px, cy - py)
                if distance < self.max_track_distance and distance < best_distance:
                    best_distance = distance
                    best_track_id = track_id

            if best_track_id is None:
                best_track_id = self.next_track_id
                self.tracks[best_track_id] = TrackState(track_id=best_track_id)
                self.next_track_id += 1

            track = self.tracks[best_track_id]
            track.points.append(detection["centroid"])
            track.misses = 0
            track.cooldown = max(0, track.cooldown - 1)
            matched_tracks.add(best_track_id)

            detection["track_id"] = best_track_id
            tracked.append(detection)

        for track_id in list(self.tracks.keys()):
            if track_id not in matched_tracks:
                self.tracks[track_id].misses += 1
                self.tracks[track_id].cooldown = max(0, self.tracks[track_id].cooldown - 1)
                if self.tracks[track_id].misses > self.max_misses:
                    del self.tracks[track_id]

        return tracked

    def process_frame(self, frame):
        self.frame_index += 1
        output = frame.copy()
        height, width = frame.shape[:2]

        if self.boundary_line:
            cv2.line(output, self.boundary_line[0], self.boundary_line[1], (0, 0, 255), 3)
            cv2.putText(
                output,
                "TRIPWIRE",
                (self.boundary_line[0][0], max(20, self.boundary_line[0][1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        if self.frame_index <= self.warmup_frames:
            cv2.putText(
                output,
                "Calibrating...",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            self._detect_target_object(frame)
            return output

        detections = self._detect_target_object(frame)
        tracked_detections = self._match_tracks(detections)

        for detection in tracked_detections:
            x1, y1, x2, y2 = detection["bbox"]
            track_id = detection["track_id"]
            track = self.tracks[track_id]

            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(output, f"Object {track_id}", (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            for i in range(1, len(track.points)):
                cv2.line(output, track.points[i - 1], track.points[i], (0, 255, 0), 2)

            if len(track.points) < 2:
                continue

            prev_point = track.points[-2]
            current_point = track.points[-1]
            touches_line = self._bbox_touches_line(detection["bbox"])
            crosses_line = self._crosses_line(prev_point, current_point)

            if self.boundary_line and (touches_line or crosses_line) and track.cooldown == 0:
                track.cooldown = self.alert_cooldown
                self.trigger_alarm()
                cv2.rectangle(output, (0, 0), (width, 50), (0, 0, 255), -1)
                cv2.putText(
                    output,
                    "ALERT: OBJECT CROSSED BOUNDARY",
                    (20, 33),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

        return output


def select_boundary_line(frame):
    points = []
    window_name = "Draw Boundary Line"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            print(f"Point registered: {(x, y)}")

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        preview = frame.copy()
        if len(points) >= 1:
            cv2.circle(preview, points[0], 5, (0, 0, 255), -1)
        if len(points) == 2:
            cv2.line(preview, points[0], points[1], (0, 0, 255), 3)

        cv2.putText(
            preview,
            "Click 2 points, then press ENTER",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.imshow(window_name, preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (13, 27):
            break

    cv2.destroyWindow(window_name)
    if len(points) == 2:
        return points[0], points[1]
    return None


def run_monitor(video_source):
    setup_cap = cv2.VideoCapture(video_source)
    if not setup_cap.isOpened():
        print(f"Error: source '{video_source}' could not be opened.")
        if isinstance(video_source, str) and video_source.lower().startswith("rtsp"):
            print("Tip: check that the RTSP URL includes the camera IP/hostname and that any username/password characters are URL-encoded.")
        return

    ret, first_frame = setup_cap.read()
    setup_cap.release()

    if not ret:
        print("Error: could not read the first frame from the source.")
        return

    first_frame = cv2.resize(first_frame, (640, 480))
    boundary_line = select_boundary_line(first_frame)
    if boundary_line is None:
        print("No boundary line selected. Exiting.")
        return

    monitor = TripwireMonitor(video_source=video_source)
    monitor.set_boundary_line(boundary_line)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: source '{video_source}' could not be opened.")
        return

    if isinstance(video_source, str) and video_source.lower().startswith("rtsp"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    is_video_file = isinstance(video_source, str) and video_source.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    wait_time = 25 if is_video_file else 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        output = monitor.process_frame(frame)
        cv2.imshow("Real-Time Tripwire Monitor", output)

        if cv2.waitKey(wait_time) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
