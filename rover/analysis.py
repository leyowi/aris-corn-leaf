"""
AI analysis after a mission (the professor's advice: rove first, results after).

When a mission ends, every photo goes through the ARIS 3-stage pipeline
(deployment/edge_inference/edge_pipeline.py, NCNN on the Pi). For each photo:

    - the leaves and their diseases are saved in the database
    - an annotated copy is written next to the photo (<name>_ann.jpg)

It runs in a background thread, so the dashboard stays responsive.
The models load on first use (a few seconds) and stay in memory.
"""

import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from rover import config

CLASS_COLORS = {   # BGR
    "healthy": (80, 185, 60),
    "corn-rust": (40, 110, 230),
    "gray-leaf-spot": (200, 200, 200),
    "northern-corn-leaf-blight": (50, 50, 220),
}
SHORT = {
    "healthy": "Healthy",
    "corn-rust": "Rust",
    "gray-leaf-spot": "Gray leaf spot",
    "northern-corn-leaf-blight": "NCLB",
}


def annotate(img, leaves):
    out = img.copy()
    overlay = img.copy()
    for leaf in leaves:
        pts = np.asarray(leaf["polygon_xy"], dtype=np.int32)
        color = CLASS_COLORS.get(leaf["class_name"], (255, 255, 255))
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(out, [pts], True, color, 3, cv2.LINE_AA)
    out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
    scale = max(0.6, img.shape[1] / 1400)
    for leaf in leaves:
        pts = np.asarray(leaf["polygon_xy"], dtype=np.int32)
        x, y = pts[:, 0].min(), max(pts[:, 1].min() - 8, 20)
        text = f"{SHORT.get(leaf['class_name'], leaf['class_name'])} {leaf['cls_prob']:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        color = CLASS_COLORS.get(leaf["class_name"], (255, 255, 255))
        cv2.rectangle(out, (x, y - th - 8), (x + tw + 8, y + 4), color, -1)
        cv2.putText(out, text, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
    return out


class Analyzer:
    def __init__(self, db):
        self.db = db
        self.jobs = queue.Queue()
        self.pipe = None
        self.lock = threading.Lock()
        self.progress = {"mission_id": None, "done": 0, "total": 0, "state": "idle", "error": None}
        threading.Thread(target=self._worker, name="analysis", daemon=True).start()

    def submit(self, mission_id, redo=False):
        if redo:
            self.db.reset_analysis(mission_id)
        self.db.set_mission_status(mission_id, "analyzing")
        self.jobs.put(mission_id)

    def status(self):
        with self.lock:
            return dict(self.progress)

    def _load_pipeline(self):
        if self.pipe is not None:
            return
        sys.path.insert(0, str(config.EDGE_DIR))
        from edge_pipeline import EdgePipeline  # noqa: E402
        try:
            self.pipe = EdgePipeline(fmt=config.AI_FORMAT, bundle=config.BUNDLE_DIR, threads=config.AI_THREADS)
        except FileNotFoundError:
            print(f"[analysis] {config.AI_FORMAT} models missing, using onnx")
            self.pipe = EdgePipeline(fmt="onnx", bundle=config.BUNDLE_DIR, threads=config.AI_THREADS)

    def _set(self, **kw):
        with self.lock:
            self.progress.update(kw)

    def _worker(self):
        while True:
            mission_id = self.jobs.get()
            try:
                self._run(mission_id)
            except Exception as e:  # keep the worker alive, show the error
                print(f"[analysis] mission {mission_id} failed: {e}")
                self._set(state="error", error=str(e))
                self.db.set_mission_status(mission_id, "ended")

    def _run(self, mission_id):
        captures = [c for c in self.db.get_captures(mission_id) if not c["analyzed"]]
        self._set(mission_id=mission_id, done=0, total=len(captures), state="loading models", error=None)
        if captures:
            self._load_pipeline()
        self._set(state="analyzing")
        t0 = time.time()
        for i, cap in enumerate(captures, 1):
            photo = config.DATA_DIR / cap["photo_path"]
            img = cv2.imread(str(photo))
            leaves_db = []
            if img is not None:
                leaves, _ = self.pipe.predict(img)
                drawn = []
                for leaf in leaves:
                    poly = np.asarray(leaf["polygon"], dtype=np.float32)
                    # fewer points: smaller database, same outline
                    approx = cv2.approxPolyDP(poly.reshape(-1, 1, 2), 2.0, True).reshape(-1, 2)
                    xy = approx.round().astype(int).tolist()
                    drawn.append({**leaf, "polygon_xy": xy})
                    leaves_db.append({"class_name": leaf["class_name"], "cls_prob": round(leaf["cls_prob"], 4),
                                      "conf": round(leaf["conf"], 4), "polygon": json.dumps(xy)})
                ann = annotate(img, drawn)
                cv2.imwrite(str(photo.with_name(photo.stem + "_ann.jpg")), ann,
                            [cv2.IMWRITE_JPEG_QUALITY, 85])
            self.db.save_detections(cap["id"], leaves_db)
            self._set(done=i)
        self.db.set_mission_status(mission_id, "analyzed")
        self._set(state="done", seconds=round(time.time() - t0, 1))
        print(f"[analysis] mission {mission_id}: {len(captures)} photos in {time.time() - t0:.1f} s")
