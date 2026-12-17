"""
SQLite database for missions, GPS tracks, photos and AI results.

One file: rover_data/aris.db. SQLite needs no server, which keeps the
rover fully offline.

Tables
    missions      one row per roving session
    track_points  GPS path of a mission (one point per second)
    captures      photos taken during a mission, with GPS      (Day 2)
    detections    AI results per leaf, filled after the mission (Day 3)
"""

import sqlite3
import threading
from datetime import datetime

from rover import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS missions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    status      TEXT NOT NULL DEFAULT 'running',   -- running | ended | analyzing | analyzed
    notes       TEXT
);

CREATE TABLE IF NOT EXISTS track_points (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id  INTEGER NOT NULL REFERENCES missions(id),
    ts          TEXT NOT NULL,
    lat         REAL NOT NULL,
    lon         REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS captures (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id  INTEGER NOT NULL REFERENCES missions(id),
    ts          TEXT NOT NULL,
    lat         REAL,
    lon         REAL,
    photo_path  TEXT NOT NULL,
    lux         REAL,
    analyzed    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    capture_id  INTEGER NOT NULL REFERENCES captures(id),
    leaf_idx    INTEGER NOT NULL,
    class_name  TEXT NOT NULL,
    cls_prob    REAL,
    conf        REAL,
    polygon     TEXT                                -- JSON list of [x, y]
);

CREATE INDEX IF NOT EXISTS idx_track_mission ON track_points(mission_id);
CREATE INDEX IF NOT EXISTS idx_capture_mission ON captures(mission_id);
CREATE INDEX IF NOT EXISTS idx_det_capture ON detections(capture_id);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path=config.DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()   # web server and control loop share it
        with self.lock:
            self.conn.executescript(SCHEMA)
            # a mission left "running" after a crash or power loss is closed
            self.conn.execute(
                "UPDATE missions SET status='ended', ended_at=? WHERE status='running'",
                (now_iso(),))
            self.conn.execute("UPDATE missions SET status='ended' WHERE status='analyzing'")
            self.conn.commit()

    def _rows(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    # ---------- missions ----------
    def start_mission(self, name):
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO missions (name, started_at) VALUES (?, ?)", (name, now_iso()))
            self.conn.commit()
            return cur.lastrowid

    def end_mission(self, mission_id):
        with self.lock:
            self.conn.execute(
                "UPDATE missions SET status='ended', ended_at=? WHERE id=? AND status='running'",
                (now_iso(), mission_id))
            self.conn.commit()

    def get_mission(self, mission_id):
        rows = self._rows("SELECT * FROM missions WHERE id=?", (mission_id,))
        return rows[0] if rows else None

    def list_missions(self):
        return self._rows("""
            SELECT m.*,
                   (SELECT COUNT(*) FROM track_points t WHERE t.mission_id = m.id) AS n_points,
                   (SELECT COUNT(*) FROM captures c WHERE c.mission_id = m.id) AS n_captures
            FROM missions m ORDER BY m.id DESC""")

    # ---------- GPS track ----------
    def add_track_point(self, mission_id, lat, lon):
        with self.lock:
            self.conn.execute(
                "INSERT INTO track_points (mission_id, ts, lat, lon) VALUES (?, ?, ?, ?)",
                (mission_id, now_iso(), lat, lon))
            self.conn.commit()

    def get_track(self, mission_id):
        return self._rows(
            "SELECT ts, lat, lon FROM track_points WHERE mission_id=? ORDER BY id", (mission_id,))

    # ---------- photos ----------
    def add_capture(self, mission_id, lat, lon, photo_path, lux=None):
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO captures (mission_id, ts, lat, lon, photo_path, lux) VALUES (?, ?, ?, ?, ?, ?)",
                (mission_id, now_iso(), lat, lon, photo_path, lux))
            self.conn.commit()
            return cur.lastrowid

    def get_captures(self, mission_id):
        return self._rows("SELECT * FROM captures WHERE mission_id=? ORDER BY id", (mission_id,))

    def count_captures(self, mission_id):
        return self._rows("SELECT COUNT(*) AS n FROM captures WHERE mission_id=?", (mission_id,))[0]["n"]

    # ---------- AI results ----------
    def save_detections(self, capture_id, leaves):
        """leaves: list of dicts with class_name, cls_prob, conf, polygon (JSON string)."""
        with self.lock:
            self.conn.execute("DELETE FROM detections WHERE capture_id=?", (capture_id,))
            self.conn.executemany(
                "INSERT INTO detections (capture_id, leaf_idx, class_name, cls_prob, conf, polygon) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(capture_id, i, l["class_name"], l["cls_prob"], l["conf"], l["polygon"])
                 for i, l in enumerate(leaves)])
            self.conn.execute("UPDATE captures SET analyzed=1 WHERE id=?", (capture_id,))
            self.conn.commit()

    def get_detections(self, mission_id):
        return self._rows("""
            SELECT d.capture_id, d.leaf_idx, d.class_name, d.cls_prob, d.conf
            FROM detections d JOIN captures c ON c.id = d.capture_id
            WHERE c.mission_id=? ORDER BY d.capture_id, d.leaf_idx""", (mission_id,))

    def set_mission_status(self, mission_id, status):
        with self.lock:
            self.conn.execute("UPDATE missions SET status=? WHERE id=?", (status, mission_id))
            self.conn.commit()

    def reset_analysis(self, mission_id):
        with self.lock:
            self.conn.execute(
                "DELETE FROM detections WHERE capture_id IN (SELECT id FROM captures WHERE mission_id=?)",
                (mission_id,))
            self.conn.execute("UPDATE captures SET analyzed=0 WHERE mission_id=?", (mission_id,))
            self.conn.commit()
