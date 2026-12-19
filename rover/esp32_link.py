"""
Talking to the ESP32.

Every link has the same two methods, so the rest of the code does not care
which one is used:

    link.send(cmd)   cmd = {"cmd": "MOVE", "throttle": 120, "steering": 0, "servo": -1}
    link.read()      -> list of telemetry dicts received since the last call
                        {"state": "AUTO", "dist": 45.2, "angle": 90, "lux": 310.5,
                         "lat": 14.67, "lon": 121.04, "estop": 0}

The message format is the one from the PCB engineer's guide.
"""

import json
import math
import re
import random
import socket
import time

from rover import config

# "key":number pairs, used to recover the end of a damaged line
FIELD_RE = re.compile(rb'"(dist|angle|lux|lat|lon|fix|sats|estop)":(-?\d+(?:\.\d+)?)')
INT_FIELDS = {"angle", "fix", "sats", "estop"}


class SimLink:
    """A fake ESP32 + rover. Moves a GPS dot when you drive, so the whole
    dashboard can be built and tested without the robot."""

    name = "sim"

    def __init__(self):
        self.lat = config.SIM_START_LAT
        self.lon = config.SIM_START_LON
        self.heading = 0.0            # degrees, 0 = north
        self.throttle = 0
        self.steering = 0
        self.last_cmd_time = 0.0
        self.last_step = time.time()
        self.angle = 90
        self.angle_dir = 1

    def send(self, cmd):
        self.last_cmd_time = time.time()
        if cmd.get("cmd") == "MOVE":
            self.throttle = int(cmd.get("throttle", 0))
            self.steering = int(cmd.get("steering", 0))
        else:  # STOP or anything else
            self.throttle = 0
            self.steering = 0

    def read(self):
        now = time.time()
        dt = now - self.last_step
        self.last_step = now

        # same safety logic as the real firmware
        if now - self.last_cmd_time > 0.5:
            state = "FAILSAFE"
            t, s = 0, 0
        else:
            state = "AUTO"
            t, s = self.throttle, self.steering

        # skid steer: left = t + s, right = t - s (same as driveRobot())
        left = max(-255, min(255, t + s))
        right = max(-255, min(255, t - s))
        speed = (left + right) / 2 / 255 * config.SIM_MAX_SPEED_MPS
        turn = (left - right) / 2 / 255 * config.SIM_TURN_DPS

        self.heading = (self.heading + turn * dt) % 360
        dist_m = speed * dt
        d_north = dist_m * math.cos(math.radians(self.heading))
        d_east = dist_m * math.sin(math.radians(self.heading))
        self.lat += d_north / 111_320
        self.lon += d_east / (111_320 * math.cos(math.radians(self.lat)))

        # radar servo sweep 30..150, like the firmware
        self.angle += 4 * self.angle_dir
        if self.angle >= 150 or self.angle <= 30:
            self.angle_dir *= -1

        return [{
            "state": state,
            "dist": round(120 + random.uniform(-5, 5), 1),
            "angle": self.angle,
            "lux": round(300 + random.uniform(-10, 10), 1),
            "lat": round(self.lat, 7),
            "lon": round(self.lon, 7),
            "estop": 0,
        }]

    def close(self):
        pass


class UdpLink:
    """ESP32 Wi-Fi access point "Robot_AP" + UDP JSON (engineer's design).
    The Pi must be connected to Robot_AP."""

    name = "udp"

    def __init__(self, ip=config.ESP_IP, port=config.ESP_PORT):
        self.addr = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def send(self, cmd):
        try:
            self.sock.sendto(json.dumps(cmd).encode(), self.addr)
        except OSError:
            pass  # network down; the ESP32 failsafe stops the motors

    def read(self):
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(1024)
            except (BlockingIOError, OSError):
                break
            try:
                out.append(json.loads(data.decode()))
            except (ValueError, UnicodeDecodeError):
                pass  # ignore broken packets
        return out

    def close(self):
        self.sock.close()


class SerialLink:
    """USB to TTL cable -> J1 header (ESP32 GPIO1/GPIO2).
    One JSON message per line, in both directions.
    Finds the cable by itself and reconnects if it is unplugged."""

    name = "serial"

    def __init__(self, port=config.SERIAL_PORT, baud=config.SERIAL_BAUD):
        self.port_setting = port
        self.baud = baud
        self.ser = None
        self.port = None
        self.buffer = b""
        self.next_try = 0.0
        self.full = 0       # complete messages received
        self.partial = 0    # messages that arrived with their start missing
        self.opened_at = 0.0
        self.last_good = 0.0
        self.reopens = 0

    @staticmethod
    def find_port():
        # USB to TTL cables show up as ttyUSB (CP2102, CH340, PL2303, FTDI).
        # ttyACM is the ESP32's own USB port, used only for flashing.
        import glob
        ports = sorted(glob.glob("/dev/ttyUSB*"))
        return ports[0] if ports else None

    def _ensure_open(self):
        if self.ser is not None:
            return True
        if time.time() < self.next_try:
            return False
        self.next_try = time.time() + 2.0
        port = self.find_port() if self.port_setting == "auto" else self.port_setting
        if not port:
            return False
        try:
            import serial  # pyserial
            self.ser = serial.Serial(port, self.baud, timeout=0, write_timeout=0.2)
            self.port = port
            self.buffer = b""
            self.opened_at = time.time()
            print(f"[link] serial open {port} @ {self.baud}")
            return True
        except Exception as e:
            print(f"[link] cannot open {port}: {e}")
            self.ser = None
            return False

    def _drop(self):
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser = None
        print("[link] serial cable lost, retrying")

    def send(self, cmd):
        if not self._ensure_open():
            return
        try:
            self.ser.write((json.dumps(cmd) + "\n").encode())
        except Exception:
            self._drop()

    def read(self):
        out = []
        if not self._ensure_open():
            return out
        try:
            self.buffer += self.ser.read(4096)
        except Exception:
            self._drop()
            return out
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            line = line.strip()
            if not line:
                continue
            msg = None
            if line.startswith(b"{"):
                try:
                    msg = json.loads(line.decode())
                    self.full += 1
                except (ValueError, UnicodeDecodeError):
                    msg = None
            if msg is None:
                # A line whose start was lost (noisy wire): keep the fields that
                # arrived complete, e.g. "lat":14.5,"estop":0
                fields = {k.decode(): float(v) for k, v in FIELD_RE.findall(line)}
                if not fields:
                    continue
                msg = {k: (int(v) if k in INT_FIELDS else v) for k, v in fields.items()}
                msg["_partial"] = True
                self.partial += 1
            out.append(msg)
        if len(self.buffer) > 8192:  # garbage with no newline
            self.buffer = b""
        now = time.time()
        if out:
            self.last_good = now
        elif now - max(self.opened_at, self.last_good) > 3.0:
            # Port open but nothing usable for 3 s: another program may have changed
            # the port settings (for example at boot). Close and open it again,
            # which sets 115200 baud again.
            self.reopens += 1
            print(f"[link] no valid data for 3 s, reopening the port (#{self.reopens})")
            self._drop()
            self.next_try = 0.0
        return out

    def quality(self):
        total = self.full + self.partial
        return None if total == 0 else round(100 * self.full / total)

    def close(self):
        if self.ser is not None:
            self.ser.close()


def make_link(kind=None):
    kind = (kind or config.LINK).lower()
    if kind == "sim":
        return SimLink()
    if kind == "udp":
        return UdpLink()
    if kind == "serial":
        return SerialLink()
    raise ValueError(f"Unknown ARIS_LINK '{kind}' (use sim, udp or serial)")
