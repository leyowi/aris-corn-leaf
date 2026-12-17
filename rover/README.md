# ARIS rover software (Raspberry Pi 5)

Web server, database, phone controller, auto patrol and after-mission AI analysis.

## Run by hand

```bash
cd ~/ARIS-CORN && source venv-pi5/bin/activate
ARIS_LINK=sim ARIS_CAMERA=demo uvicorn rover.server:app --host 0.0.0.0 --port 8000
```

On the Pi it normally runs as a service (`deployment/rover/setup_pi.sh`), with settings in `~/ARIS-CORN/rover.env`.

| Setting | Values |
|---|---|
| `ARIS_LINK` | `sim` fake robot, `serial` USB to TTL cable on J1, `udp` ESP32 Wi-Fi Robot_AP |
| `ARIS_CAMERA` | `usb` webcam, `demo` saved test photos, `off` |
| `ARIS_AI_FORMAT` | `ncnn` (default), `onnx` |

## Pages

* `/` phone controller: live map, manual driving, auto patrol, photos, camera view
* `/results` missions, results map, annotated photos, CSV export

## Files

| File | Job |
|---|---|
| `config.py` | settings |
| `esp32_link.py` | sim / udp / serial links (serial finds the cable and reconnects) |
| `controller.py` | 10 Hz control loop, dead man switch, stop and go patrol, photos, GPS track |
| `camera.py` | webcam thread (usb), demo photos, preview |
| `analysis.py` | runs the 3-stage pipeline on a mission's photos after it ends |
| `db.py` | SQLite: missions, track points, captures, detections |
| `server.py` | FastAPI app, REST API, WebSocket, offline map tile cache |
| `static/` | controller and results pages (Leaflet served locally) |

Data lives in `rover_data/` (ignored by git).
