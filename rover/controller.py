"""
The rover's control loop. Runs in its own thread, 10 times per second:

    1. decide the command (manual buttons, or auto patrol)
    2. send it to the ESP32 (this is also the heartbeat for its 500 ms failsafe)
    3. read telemetry (GPS, distance, state)
    4. during a mission, save a GPS point every second

Auto patrol (stop and go):
    DRIVE forward for PATROL_DRIVE_S -> STOP and wait PATROL_SETTLE_S (sharp photo)
    -> take a photo with GPS -> repeat PATROL_STOPS times -> back to manual.
    The ESP32 still avoids obstacles (AVOID) by itself while driving.

Safety on the Pi side:
    - Manual: if the phone stops sending for 0.6 s (button released, phone
      disconnected, Wi-Fi drop), throttle goes to 0.
    - STOP button: stops everything (also a patrol) and returns to manual.
    - E-stop pressed on the robot: the patrol is cancelled.
    - The ESP32 keeps its own E-stop, failsafe and obstacle avoidance.
"""

import threading
import time
from datetime import datetime

import cv2

from rover import config

STOP_CMD = {"cmd": "STOP", "throttle": 0, "steering": 0, "servo": -1}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class RoverController:
    def __init__(self, link, db, camera=None, on_mission_end=None):
        self.link = link
        self.db = db
        self.camera = camera
        self.on_mission_end = on_mission_end     # called with mission_id (starts AI analysis)
        self.lock = threading.Lock()

        self.mode = "MANUAL"            # MANUAL | AUTO
        self.manual_throttle = 0
        self.manual_steering = 0
        self.manual_time = 0.0

        self.telemetry = {}
        self.telemetry_time = 0.0
        self.last_cmd = dict(STOP_CMD)

        self.mission_id = None
        self.last_track_time = 0.0
        self.capture_count = 0
        self.last_capture = None

        # patrol state
        self.patrol = {"phase": "OFF", "stop": 0, "stops": config.PATROL_STOPS,
                       "speed": config.PATROL_SPEED, "drive_s": config.PATROL_DRIVE_S}
        self.phase_start = 0.0

        self._running = False
        self._thread = None

    # ---------- called by the web server ----------
    def drive(self, throttle, steering):
        with self.lock:
            self._cancel_patrol()
            self.mode = "MANUAL"
            self.manual_throttle = clamp(int(throttle), -config.MAX_THROTTLE, config.MAX_THROTTLE)
            self.manual_steering = clamp(int(steering), -config.MAX_THROTTLE, config.MAX_THROTTLE)
            self.manual_time = time.time()

    def stop(self):
        with self.lock:
            self._cancel_patrol()
            self.mode = "MANUAL"
            self.manual_throttle = 0
            self.manual_steering = 0
            self.manual_time = 0.0

    def set_mode(self, mode):
        mode = mode.upper()
        if mode == "AUTO":
            self.start_patrol()
        elif mode == "MANUAL":
            self.stop()
        else:
            raise ValueError("mode must be MANUAL or AUTO")

    def start_patrol(self, stops=None, speed=None, drive_s=None):
        if self.mission_id is None:
            self.start_mission(datetime.now().strftime("Patrol %Y-%m-%d %H:%M"))
        with self.lock:
            self.mode = "AUTO"
            self.manual_throttle = 0
            self.manual_steering = 0
            self.patrol.update({
                "phase": "SETTLE",   # first photo at the starting point
                "stop": 0,
                "stops": int(stops or config.PATROL_STOPS),
                "speed": clamp(int(speed or config.PATROL_SPEED), 60, config.MAX_THROTTLE),
                "drive_s": float(drive_s or config.PATROL_DRIVE_S),
            })
            self.phase_start = time.time()

    def _cancel_patrol(self):
        # caller holds the lock
        if self.patrol["phase"] != "OFF":
            self.patrol["phase"] = "OFF"

    def start_mission(self, name):
        with self.lock:
            if self.mission_id is not None:
                return self.mission_id
        mission_id = self.db.start_mission(name)
        with self.lock:
            self.mission_id = mission_id
            self.last_track_time = 0.0
            self.capture_count = 0
            self.last_capture = None
        return mission_id

    def end_mission(self):
        with self.lock:
            mission_id = self.mission_id
            self.mission_id = None
            self._cancel_patrol()
            self.mode = "MANUAL"
            self.manual_throttle = 0
            self.manual_steering = 0
        if mission_id is not None:
            self.db.end_mission(mission_id)
            if self.on_mission_end:
                self.on_mission_end(mission_id)
        return mission_id

    def capture(self):
        """Save the newest camera frame with the current GPS. Needs a running mission."""
        with self.lock:
            mission_id = self.mission_id
            tel = dict(self.telemetry)
        if mission_id is None:
            raise RuntimeError("Start a mission first")
        if self.camera is None:
            raise RuntimeError("No camera")
        frame = self.camera.snapshot()
        if frame is None:
            raise RuntimeError("Camera has no picture")

        folder = config.PHOTOS_DIR / f"mission_{mission_id:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.capture_count += 1
            n = self.capture_count
        name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{n:03d}.jpg"
        path = folder / name
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, config.PHOTO_QUALITY])

        lat, lon = tel.get("lat") or None, tel.get("lon") or None
        rel = path.relative_to(config.DATA_DIR).as_posix()
        capture_id = self.db.add_capture(mission_id, lat, lon, rel, tel.get("lux"))
        with self.lock:
            self.last_capture = {"id": capture_id, "path": rel, "lat": lat, "lon": lon,
                                 "time": datetime.now().strftime("%H:%M:%S")}
        if hasattr(self.camera, "next_photo"):   # demo camera: next test photo
            self.camera.next_photo()
        return self.last_capture

    def status(self):
        with self.lock:
            tel = dict(self.telemetry)
            age = time.time() - self.telemetry_time if self.telemetry_time else None
            return {
                "link": self.link.name,
                "link_ok": age is not None and age < config.LINK_LOST_S,
                "link_quality": self.link.quality() if hasattr(self.link, "quality") else None,
                "link_reopens": getattr(self.link, "reopens", 0),
                "telemetry_age": None if age is None else round(age, 2),
                "telemetry": tel,
                "gps_fix": bool(tel.get("lat")) and bool(tel.get("lon")),
                "mode": self.mode,
                "patrol": dict(self.patrol),
                "command": self.last_cmd,
                "mission_id": self.mission_id,
                "captures": self.capture_count,
                "last_capture": self.last_capture,
            }

    # ---------- the loop ----------
    def _patrol_step(self, now):
        """Returns the command for this tick, and True if a photo is due."""
        p = self.patrol
        elapsed = now - self.phase_start
        if self.telemetry.get("estop"):          # E-stop on the robot cancels the patrol
            self._cancel_patrol()
            self.mode = "MANUAL"
            return dict(STOP_CMD), False
        if p["phase"] == "DRIVE":
            if elapsed >= p["drive_s"]:
                p["phase"] = "SETTLE"
                self.phase_start = now
                return dict(STOP_CMD), False
            return {"cmd": "MOVE", "throttle": p["speed"], "steering": 0, "servo": -1}, False
        if p["phase"] == "SETTLE":
            if elapsed >= config.PATROL_SETTLE_S:
                p["phase"] = "CAPTURE"
                self.phase_start = now
                return dict(STOP_CMD), True
            return dict(STOP_CMD), False
        if p["phase"] == "CAPTURE":
            p["stop"] += 1
            if p["stop"] >= p["stops"]:
                p["phase"] = "DONE"
                self.mode = "MANUAL"
            else:
                p["phase"] = "DRIVE"
            self.phase_start = now
        return dict(STOP_CMD), False

    def _compute_command(self, now):
        if self.mode == "AUTO":
            return self._patrol_step(now)
        if now - self.manual_time > config.MANUAL_TIMEOUT_S:
            return dict(STOP_CMD), False
        return {"cmd": "MOVE", "throttle": self.manual_throttle,
                "steering": self.manual_steering, "servo": -1}, False

    def _loop(self):
        period = 1.0 / config.SEND_HZ
        while self._running:
            t0 = time.time()

            with self.lock:
                cmd, photo_due = self._compute_command(t0)
                self.last_cmd = cmd
            self.link.send(cmd)

            messages = self.link.read()
            if messages:
                with self.lock:
                    for m in messages:   # merge: a damaged line only updates the fields it has
                        self.telemetry.update({k: v for k, v in m.items() if k != "_partial"})
                    self.telemetry_time = time.time()

            if photo_due:
                threading.Thread(target=self._safe_capture, daemon=True).start()

            self._save_track(t0)
            time.sleep(max(0.0, period - (time.time() - t0)))

    def _safe_capture(self):
        try:
            self.capture()
        except Exception as e:
            print(f"[patrol] photo failed: {e}")

    def _save_track(self, now):
        with self.lock:
            mission_id = self.mission_id
            lat = self.telemetry.get("lat")
            lon = self.telemetry.get("lon")
            due = now - self.last_track_time >= config.TRACK_EVERY_S
            if mission_id is None or not due or not lat or not lon:
                return
            self.last_track_time = now
        self.db.add_track_point(mission_id, lat, lon)

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="rover-control", daemon=True)
        self._thread.start()

    def shutdown(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        for _ in range(3):           # leave the rover stopped
            self.link.send({"cmd": "STOP", "throttle": 0, "steering": 0, "servo": 90})
            time.sleep(0.05)
        self.link.close()
