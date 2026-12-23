"""Driver Drowsiness Detector: sounds an alarm when eyes stay closed."""
import csv
import os
import threading
import time
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np

CLOSED_SECONDS = 1.5     # eyes closed this long = alarm
YAWN_SECONDS = 1.5       # mouth wide open this long = yawn
YAWN_RATIO = 0.6         # mouth height / mouth width
CALIBRATE_SECONDS = 3    # measures your normal open eyes at the start
CLOSED_FACTOR = 0.7      # "closed" = below 70% of your normal eye opening
LOG = "events.csv"

# MediaPipe face point numbers: corner, top, top, corner, bottom, bottom
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]                    # top, bottom, left, right


def eye_ratio(p):
    """Eye aspect ratio (EAR): eye height divided by eye width."""
    width = np.linalg.norm(p[0] - p[3])
    height = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    return float(height / (2 * width)) if width else 0.0


def mouth_ratio(p):
    width = np.linalg.norm(p[2] - p[3])
    return float(np.linalg.norm(p[0] - p[1]) / width) if width else 0.0


class Detector:
    """Turns eye and mouth measurements into alarm and yawn events."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.samples, self.started, self.limit = [], None, None
        self.closed_since = self.yawn_since = None
        self.alarm = self.yawning = False
        self.alarms = self.yawns = 0

    def update(self, ear, mouth, now):
        """Feed one frame. Returns "alarm", "yawn" or None for a new event."""
        if self.limit is None:                       # still calibrating
            self.started = now if self.started is None else self.started
            self.samples.append(ear)
            if now - self.started >= CALIBRATE_SECONDS and len(self.samples) >= 10:
                self.limit = float(np.median(self.samples)) * CLOSED_FACTOR
            return None

        event = None
        if ear < self.limit:
            self.closed_since = now if self.closed_since is None else self.closed_since
            if not self.alarm and now - self.closed_since >= CLOSED_SECONDS:
                self.alarm = True
                self.alarms += 1
                event = "alarm"
        else:
            self.closed_since, self.alarm = None, False

        if mouth > YAWN_RATIO:
            self.yawn_since = now if self.yawn_since is None else self.yawn_since
            if not self.yawning and now - self.yawn_since >= YAWN_SECONDS:
                self.yawning = True
                self.yawns += 1
                event = event or "yawn"
        else:
            self.yawn_since, self.yawning = None, False
        return event

    def no_face(self):
        self.closed_since = self.yawn_since = None
        self.alarm = self.yawning = False


class Alarm:
    """Beeps in the background for as long as it is switched on."""

    def __init__(self):
        self.on = threading.Event()
        threading.Thread(target=self._work, daemon=True).start()

    def set(self, active):
        self.on.set() if active else self.on.clear()

    def _work(self):
        while True:
            self.on.wait()
            try:
                import winsound                      # Windows only
                winsound.Beep(1800, 300)
            except (ImportError, RuntimeError):
                print("\a", end="", flush=True)      # Mac and Linux
                time.sleep(0.4)


def show(frame, text, y, color=(255, 255, 255), size=0.7):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5)
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)


def log_event(name):
    new_file = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "event"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name])


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the webcam. Close other apps that use it and try again.")
        return
    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                           min_detection_confidence=0.5,
                                           min_tracking_confidence=0.5)
    detector, alarm = Detector(), Alarm()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if result.multi_face_landmarks:
            pts = np.array([[p.x * w, p.y * h]
                            for p in result.multi_face_landmarks[0].landmark])
            ear = (eye_ratio(pts[LEFT_EYE]) + eye_ratio(pts[RIGHT_EYE])) / 2
            event = detector.update(ear, mouth_ratio(pts[MOUTH]), time.monotonic())
            if event:
                log_event(event)
            for x, y in pts[LEFT_EYE + RIGHT_EYE + MOUTH].astype(int):
                cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 0), -1)

            if detector.limit is None:
                show(frame, "Look at the camera with eyes open...", 40, (0, 255, 255))
            else:
                show(frame, f"Eyes: {ear:.2f} (closed below {detector.limit:.2f})", 40)
                show(frame, f"Alarms: {detector.alarms}   Yawns: {detector.yawns}", 75)
            if detector.yawning:
                show(frame, "Yawning: take a break", 115, (0, 165, 255), 0.9)
        else:
            detector.no_face()
            show(frame, "No face found", 40, (0, 165, 255), 0.9)

        alarm.set(detector.alarm)
        if detector.alarm:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 20)
            show(frame, "WAKE UP!", h // 2, (0, 0, 255), 2.0)
        show(frame, "C calibrate again   Q quit", h - 30, size=0.6)
        cv2.imshow("Drowsiness Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            detector.reset()

    alarm.set(False)
    cap.release()
    cv2.destroyAllWindows()
    print(f"Alarms: {detector.alarms}, yawns: {detector.yawns}")


if __name__ == "__main__":
    main()
