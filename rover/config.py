"""
ARIS rover settings.

Change behaviour with environment variables (on the Pi they live in
~/ARIS-CORN/rover.env, read by the auto start service):

    ARIS_LINK=sim      fake robot, no hardware needed (default)
    ARIS_LINK=serial   USB to TTL cable on the J1 header (recommended on the robot)
    ARIS_LINK=udp      ESP32 Wi-Fi "Robot_AP" (engineer's original design)

    ARIS_CAMERA=usb    the Emeet webcam
    ARIS_CAMERA=demo   cycles through the saved test photos (demo mode)
    ARIS_CAMERA=off    no camera
"""

import os
from pathlib import Path

# ---------- paths ----------
ROVER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ROVER_DIR.parent
STATIC_DIR = ROVER_DIR / "static"
BUNDLE_DIR = PROJECT_ROOT / "deployment" / "bundle"
EDGE_DIR = PROJECT_ROOT / "deployment" / "edge_inference"

DATA_DIR = PROJECT_ROOT / "rover_data"          # never goes to GitHub
DB_PATH = DATA_DIR / "aris.db"
PHOTOS_DIR = DATA_DIR / "photos"
TILES_DIR = DATA_DIR / "tiles"                  # offline map cache

# ---------- link to the ESP32 ----------
LINK = os.getenv("ARIS_LINK", "sim").lower()

ESP_IP = os.getenv("ARIS_ESP_IP", "192.168.4.1")  # udp link
ESP_PORT = int(os.getenv("ARIS_ESP_PORT", "4210"))

SERIAL_PORT = os.getenv("ARIS_SERIAL", "auto")    # "auto" finds the USB to TTL cable
SERIAL_BAUD = int(os.getenv("ARIS_BAUD", "115200"))

# ---------- control ----------
SEND_HZ = 10                 # commands per second to the ESP32 (its failsafe is 500 ms)
MANUAL_TIMEOUT_S = 0.6       # phone stops sending -> rover stops (dead man switch)
LINK_LOST_S = 1.5            # no telemetry for this long -> "NO LINK" on the dashboard
TRACK_EVERY_S = 1.0          # save a GPS point to the mission track every second

MAX_THROTTLE = 255
DEFAULT_SPEED = 150          # starting value of the speed slider

# ---------- auto patrol (stop and go) ----------
PATROL_SPEED = int(os.getenv("ARIS_PATROL_SPEED", "140"))
PATROL_DRIVE_S = float(os.getenv("ARIS_PATROL_DRIVE_S", "3"))     # drive this long
PATROL_SETTLE_S = float(os.getenv("ARIS_PATROL_SETTLE_S", "1.5"))  # wait still before the photo
PATROL_STOPS = int(os.getenv("ARIS_PATROL_STOPS", "10"))           # photos per patrol

# ---------- camera ----------
CAMERA = os.getenv("ARIS_CAMERA", "demo").lower()
CAMERA_DEVICE = os.getenv("ARIS_CAMERA_DEVICE", "auto")   # "auto" or e.g. /dev/video0
CAMERA_WIDTH = int(os.getenv("ARIS_CAMERA_WIDTH", "1920"))
CAMERA_HEIGHT = int(os.getenv("ARIS_CAMERA_HEIGHT", "1080"))
PHOTO_QUALITY = 92
PREVIEW_WIDTH = 640

# ---------- AI analysis after a mission ----------
AI_FORMAT = os.getenv("ARIS_AI_FORMAT", "ncnn")   # ncnn is 2x faster on the Pi, onnx is the backup
AI_THREADS = 4

# ---------- map tiles ----------
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
TILE_USER_AGENT = "ARIS-corn-rover/1.0 (student research project; offline cache)"

# ---------- simulator ----------
SIM_START_LAT = float(os.getenv("ARIS_SIM_LAT", "14.5979"))   # Manila area
SIM_START_LON = float(os.getenv("ARIS_SIM_LON", "121.0108"))
SIM_MAX_SPEED_MPS = 0.5      # full throttle speed of the fake rover
SIM_TURN_DPS = 90.0          # full steering turn rate, degrees per second
