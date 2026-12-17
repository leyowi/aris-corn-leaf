"""
ARIS rover web server (runs on the Raspberry Pi).

Start it from the project folder:

    ARIS_LINK=sim ARIS_CAMERA=demo uvicorn rover.server:app --host 0.0.0.0 --port 8000

On the Pi it starts by itself at boot (deployment/rover/aris-rover.service).

    /                         phone controller + live map
    /results                  missions, results map, photos, CSV
    /ws                       WebSocket: live status out, drive commands in
    /api/...                  REST API (see below)
    /photos/...               saved photos
    /tiles/{z}/{x}/{y}.png    map tiles, cached for offline use
"""

import asyncio
import csv
import io
import urllib.request
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rover import config
from rover.analysis import Analyzer
from rover.camera import make_camera
from rover.controller import RoverController
from rover.db import Database
from rover.esp32_link import make_link

STATUS_PUSH_S = 0.2   # dashboard refresh, 5 times per second
state = {}


@asynccontextmanager
async def lifespan(app):
    config.PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    config.TILES_DIR.mkdir(parents=True, exist_ok=True)
    db = Database()
    analyzer = Analyzer(db)
    camera = make_camera()
    camera.start()
    link = make_link()
    controller = RoverController(link, db, camera, on_mission_end=analyzer.submit)
    controller.start()
    state.update(db=db, analyzer=analyzer, camera=camera, controller=controller)
    print(f"[ARIS] link={link.name} camera={camera.name} ai={config.AI_FORMAT} db={config.DB_PATH}")
    yield
    controller.shutdown()
    camera.stop()


app = FastAPI(title="ARIS Rover", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")
config.PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/photos", StaticFiles(directory=config.PHOTOS_DIR), name="photos")


def ctl() -> RoverController:
    return state["controller"]


def db() -> Database:
    return state["db"]


def full_status():
    s = ctl().status()
    s.update(state["camera"].status())
    s["analysis"] = state["analyzer"].status()
    return s


# ---------- pages ----------
@app.get("/")
def index():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/results")
def results_page():
    return FileResponse(config.STATIC_DIR / "results.html")


# ---------- status, driving ----------
class MissionStart(BaseModel):
    name: str | None = None


class PatrolStart(BaseModel):
    stops: int | None = None
    speed: int | None = None
    drive_s: float | None = None


@app.get("/api/status")
def api_status():
    return full_status()


@app.post("/api/stop")
def api_stop():
    ctl().stop()
    return {"ok": True}


@app.post("/api/patrol/start")
def api_patrol_start(body: PatrolStart):
    ctl().start_patrol(body.stops, body.speed, body.drive_s)
    return {"ok": True, "mission_id": ctl().mission_id}


# ---------- camera ----------
@app.get("/api/camera/preview.jpg")
def api_preview():
    jpg = state["camera"].preview_jpeg()
    if jpg is None:
        raise HTTPException(503, "No camera picture")
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/capture")
def api_capture():
    try:
        return ctl().capture()
    except RuntimeError as e:
        raise HTTPException(400, str(e))


# ---------- missions ----------
@app.post("/api/mission/start")
def api_mission_start(body: MissionStart):
    name = (body.name or "").strip() or datetime.now().strftime("Mission %Y-%m-%d %H:%M")
    return {"mission_id": ctl().start_mission(name), "name": name}


@app.post("/api/mission/end")
def api_mission_end():
    mission_id = ctl().end_mission()
    if mission_id is None:
        raise HTTPException(400, "No mission is running")
    return {"mission_id": mission_id}


@app.get("/api/missions")
def api_missions():
    return db().list_missions()


def _mission_or_404(mission_id):
    m = db().get_mission(mission_id)
    if m is None:
        raise HTTPException(404, "Mission not found")
    return m


@app.get("/api/missions/{mission_id}/track")
def api_track(mission_id: int):
    _mission_or_404(mission_id)
    return db().get_track(mission_id)


@app.get("/api/missions/{mission_id}/results")
def api_results(mission_id: int):
    m = _mission_or_404(mission_id)
    dets = db().get_detections(mission_id)
    by_capture = {}
    for d in dets:
        by_capture.setdefault(d["capture_id"], []).append(d)
    captures = []
    totals = Counter()
    for c in db().get_captures(mission_id):
        leaves = by_capture.get(c["id"], [])
        counts = Counter(l["class_name"] for l in leaves)
        totals.update(counts)
        ann = c["photo_path"].rsplit(".", 1)[0] + "_ann.jpg"
        captures.append({**c, "leaves": leaves, "counts": counts,
                         "photo_url": f"/photos/{c['photo_path'].split('/', 1)[1]}",
                         "annotated_url": f"/photos/{ann.split('/', 1)[1]}" if c["analyzed"] else None})
    return {"mission": m, "track": db().get_track(mission_id), "captures": captures,
            "totals": totals, "analysis": state["analyzer"].status()}


@app.post("/api/missions/{mission_id}/analyze")
def api_analyze(mission_id: int):
    m = _mission_or_404(mission_id)
    if m["status"] == "running":
        raise HTTPException(400, "End the mission first")
    state["analyzer"].submit(mission_id, redo=True)
    return {"ok": True}


@app.get("/api/missions/{mission_id}/export.csv")
def api_export(mission_id: int):
    _mission_or_404(mission_id)
    dets = db().get_detections(mission_id)
    by_capture = {}
    for d in dets:
        by_capture.setdefault(d["capture_id"], []).append(d)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["capture_id", "time", "latitude", "longitude", "photo", "leaf", "disease", "probability"])
    for c in db().get_captures(mission_id):
        leaves = by_capture.get(c["id"], [])
        if not leaves:
            w.writerow([c["id"], c["ts"], c["lat"], c["lon"], c["photo_path"], "", "no leaf found", ""])
        for l in leaves:
            w.writerow([c["id"], c["ts"], c["lat"], c["lon"], c["photo_path"], l["leaf_idx"],
                        l["class_name"], round(l["cls_prob"], 3)])
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="aris_mission_{mission_id}.csv"'})


# ---------- map tiles (cached, so the map works offline later) ----------
@app.get("/tiles/{z}/{x}/{y}.png")
def tiles(z: int, x: int, y: int):
    if not (0 <= z <= 19 and 0 <= x < 2 ** z and 0 <= y < 2 ** z):
        raise HTTPException(404)
    path = config.TILES_DIR / str(z) / str(x) / f"{y}.png"
    if path.exists():
        return FileResponse(path, headers={"Cache-Control": "max-age=86400"})
    try:
        req = urllib.request.Request(config.TILE_URL.format(z=z, x=x, y=y),
                                     headers={"User-Agent": config.TILE_USER_AGENT})
        with urllib.request.urlopen(req, timeout=4) as r:
            data = r.read()
    except Exception:
        raise HTTPException(404, "Tile not cached and no internet")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return Response(data, media_type="image/png")


# ---------- WebSocket: the phone controller ----------
@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()

    async def push_status():
        while True:
            await websocket.send_json({"type": "status", **full_status()})
            await asyncio.sleep(STATUS_PUSH_S)

    pusher = asyncio.create_task(push_status())
    try:
        while True:
            msg = await websocket.receive_json()
            kind = msg.get("type")
            if kind == "drive":
                ctl().drive(msg.get("throttle", 0), msg.get("steering", 0))
            elif kind == "stop":
                ctl().stop()
    except (WebSocketDisconnect, RuntimeError, ValueError):
        pass
    finally:
        # No explicit stop here: in manual mode the rover already stops 0.6 s
        # after the last drive message, and a viewer closing the page must not
        # interrupt an auto patrol.
        pusher.cancel()
