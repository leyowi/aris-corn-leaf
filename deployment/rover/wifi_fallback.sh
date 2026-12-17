#!/bin/bash
# At boot: wait up to 60 s for a known Wi-Fi (home, client, phone hotspot).
# If none is found, the Pi makes its own Wi-Fi "ARIS-Rover" (dashboard at http://10.42.0.1:8000).
for i in $(seq 1 30); do
  state=$(nmcli -t -f DEVICE,STATE device | grep '^wlan0:' | cut -d: -f2)
  if [ "$state" = "connected" ]; then
    echo "ARIS: joined $(nmcli -t -f NAME,DEVICE connection show --active | grep ':wlan0$' | cut -d: -f1)"
    exit 0
  fi
  sleep 2
done
echo "ARIS: no known Wi-Fi, starting hotspot ARIS-Rover"
nmcli connection up ARIS-Hotspot
