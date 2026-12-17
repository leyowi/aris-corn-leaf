#!/bin/bash
# One time setup of the Pi as the ARIS rover computer. Run from ~/ARIS-CORN:
#     bash deployment/rover/setup_pi.sh
# Safe to run again.
set -e
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
echo "== ARIS setup in $ROOT"

# 1. permissions for the serial cable and the webcam
sudo usermod -aG dialout,video "$USER"

# 2. settings file
if [ ! -f rover.env ]; then
  cp deployment/rover/rover.env.example rover.env
  echo "   created rover.env (ARIS_LINK=sim). Change to serial on the robot."
fi

# 3. hotspot profile "ARIS-Rover" (only used when no known Wi-Fi is around)
sudo apt-get install -y dnsmasq-base > /dev/null
if ! nmcli -t -f NAME connection show | grep -qx "ARIS-Hotspot"; then
  sudo nmcli connection add type wifi ifname wlan0 con-name ARIS-Hotspot autoconnect no \
    ssid "ARIS-Rover" 802-11-wireless.mode ap 802-11-wireless.band bg \
    ipv4.method shared ipv4.addresses 10.42.0.1/24 \
    wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp \
    wifi-sec.psk "arisrover2026"
  echo "   hotspot profile created: ARIS-Rover / arisrover2026"
fi

# 4. services: web server + Wi-Fi fallback, both start at boot
chmod +x deployment/rover/wifi_fallback.sh
sudo cp deployment/rover/aris-rover.service /etc/systemd/system/
sudo cp deployment/rover/aris-wifi-fallback.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable aris-rover aris-wifi-fallback
sudo systemctl restart aris-rover
sleep 3
systemctl --no-pager --lines=5 status aris-rover || true
echo "== done. Dashboard: http://$(hostname -I | awk '{print $1}'):8000"
