#!/bin/bash
# Build and flash the ESP32 firmware FROM THE PI (so it can be done remotely).
#   bash deployment/rover/esp32_tools.sh install   # once, needs internet, ~15 min
#   bash deployment/rover/esp32_tools.sh compile   # check the firmware builds
#   bash deployment/rover/esp32_tools.sh upload    # ESP32 USB cable plugged into the Pi, robot battery OFF
set -e
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
FQBN="esp32:esp32:esp32s3:PSRAM=disabled,FlashSize=16M,PartitionScheme=app3M_fat9M_16MB,CDCOnBoot=cdc,UploadSpeed=921600"
SKETCH="firmware/aris_esp32"

case "$1" in
  install)
    mkdir -p "$HOME/.local/bin"
    curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh | BINDIR="$HOME/.local/bin" sh
    arduino-cli config init --overwrite
    arduino-cli config add board_manager.additional_urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
    arduino-cli core update-index
    arduino-cli core install esp32:esp32
    arduino-cli lib install "ESP32Servo" "Adafruit VEML7700 Library" "TinyGPSPlus" "ArduinoJson"
    ;;
  compile)
    arduino-cli compile --fqbn "$FQBN" "$SKETCH"
    ;;
  upload)
    PORT=$(ls /dev/ttyACM* 2>/dev/null | head -1)
    [ -z "$PORT" ] && { echo "ESP32 USB not found (/dev/ttyACM*). Plug the ESP32 USB port into the Pi."; exit 1; }
    sudo systemctl stop aris-rover || true
    arduino-cli compile --fqbn "$FQBN" "$SKETCH"
    arduino-cli upload -p "$PORT" --fqbn "$FQBN" "$SKETCH"
    sudo systemctl start aris-rover || true
    echo "Flashed on $PORT. Unplug the ESP32 USB cable before turning the robot battery on."
    ;;
  monitor)
    PORT=$(ls /dev/ttyACM* 2>/dev/null | head -1)
    arduino-cli monitor -p "$PORT" -c baudrate=115200
    ;;
  *) echo "usage: $0 install|compile|upload|monitor"; exit 1 ;;
esac
