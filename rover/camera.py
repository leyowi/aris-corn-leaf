"""
Camera for the rover.

A background thread keeps reading the webcam, so a photo is always the
newest frame (webcams buffer old frames otherwise).

    cam = make_camera()      # usb, demo or off (config.CAMERA)
    cam.start()
    frame = cam.snapshot()   # BGR numpy array or None
    jpg = cam.preview_jpeg() # small JPEG for the phone

"demo" cycles through the saved test photos in deployment/bundle/test_images,
so missions, AI analysis and the results map can be shown without a webcam.
"""

import glob
import threading
import time
from pathlib import Path

import cv2

from rover import config


class _BaseCamera:
    name = "off"

    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.frame_time = 0.0
        self.error = None
        self._running = False

    def start(self):
        self._running = True
        threading.Thread(target=self._loop, name=f"camera-{self.name}", daemon=True).start()

    def stop(self):
        self._running = False

    def _loop(self):
        pass

    @property
    def ok(self):
        return self.frame is not None and time.time() - self.frame_time < 3.0

    def snapshot(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def preview_jpeg(self, width=config.PREVIEW_WIDTH, quality=60):
        frame = self.snapshot()
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def status(self):
        size = None
        if self.frame is not None:
            size = f"{self.frame.shape[1]}x{self.frame.shape[0]}"
        return {"camera": self.name, "camera_ok": self.ok, "camera_size": size, "camera_error": self.error}


class OffCamera(_BaseCamera):
    name = "off"


class UsbCamera(_BaseCamera):
    """Any UVC webcam (the Emeet C100). Reconnects if unplugged."""

    name = "usb"

    def _open(self):
        dev = config.CAMERA_DEVICE
        candidates = [dev] if dev != "auto" else sorted(glob.glob("/dev/video*")) or [0]
        for cand in candidates:
            cap = cv2.VideoCapture(cand, cv2.CAP_V4L2) if isinstance(cand, str) else cv2.VideoCapture(cand)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"[camera] {cand} {frame.shape[1]}x{frame.shape[0]}")
                return cap
            cap.release()
        return None

    def _loop(self):
        cap = None
        while self._running:
            if cap is None:
                cap = self._open()
                if cap is None:
                    self.error = "no webcam found"
                    time.sleep(3)
                    continue
                self.error = None
            ok, frame = cap.read()
            if not ok or frame is None:
                self.error = "webcam stopped sending frames"
                cap.release()
                cap = None
                time.sleep(1)
                continue
            with self.lock:
                self.frame = frame
                self.frame_time = time.time()
        if cap is not None:
            cap.release()


class DemoCamera(_BaseCamera):
    """Shows the saved test photos one after another (changes every 3 s)."""

    name = "demo"

    def __init__(self):
        super().__init__()
        folder = config.BUNDLE_DIR / "test_images"
        self.files = sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        self.index = 0
        if not self.files:
            self.error = f"no photos in {folder}"

    def next_photo(self):
        """Move to the next photo (called after each capture in demo mode)."""
        if self.files:
            self.index = (self.index + 1) % len(self.files)
            self._load()

    def _load(self):
        img = cv2.imread(str(self.files[self.index]))
        if img is not None:
            with self.lock:
                self.frame = img
                self.frame_time = time.time()

    def _loop(self):
        if not self.files:
            return
        self._load()
        last_switch = time.time()
        while self._running:
            time.sleep(0.5)
            with self.lock:
                self.frame_time = time.time()   # still "alive"
            if time.time() - last_switch > 3:
                self.next_photo()
                last_switch = time.time()


def make_camera(kind=None):
    kind = (kind or config.CAMERA).lower()
    return {"usb": UsbCamera, "demo": DemoCamera, "off": OffCamera}.get(kind, OffCamera)()
