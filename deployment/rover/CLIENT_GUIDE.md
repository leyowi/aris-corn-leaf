# ARIS Rover: Setup and Test Guide

This guide is for the first test of the Raspberry Pi on the robot (December 19).
Leouie can help remotely while you do these steps.

## What you need

| Item | Notes |
|---|---|
| Raspberry Pi 5 (with cooler and case) | already set up by Leouie |
| Emeet C100 webcam | plugs into the Pi |
| USB to TTL Serial Debug Cable | already in your parts list, nothing to buy |
| 5V 5A PD power module + USB C cable | powers the Pi on the robot |
| 27W USB C power supply | for testing the Pi on a table |
| A laptop with Arduino IDE | only if the ESP32 is flashed from a laptop |
| A phone | the controller |

You do not need to buy anything if the parts above are complete.
If the cable ends do not fit the J1 header, use 3 female to female jumper wires.

## Step 1: Upload the new ESP32 firmware

The file is `firmware/aris_esp32/aris_esp32.ino`. It is the engineer's firmware with
one addition: the ESP32 can now talk to the Pi through the cable on J1.

1. Lift the robot so the wheels do not touch anything.
2. Turn OFF the robot battery before plugging in the USB cable.
3. In Arduino IDE, select **ESP32S3 Dev Module** and use the engineer's settings,
   with one change: **PSRAM: Disabled**.
4. Upload. Unplug the USB cable after the upload.

Leouie can also upload it remotely from the Pi. In that case, plug the ESP32 USB port
into the Pi and tell him.

## Step 2: Connect the cable from the Pi to the robot (3 wires)

The J1 header on the robot board has 3 pins: **RPI_RX**, **RPI_TX**, **GND**.

| Cable wire (usual color) | Label on the cable | Connect to J1 |
|---|---|---|
| Black | GND | **GND** |
| White | RXD | **RPI_TX** |
| Green | TXD | **RPI_RX** |
| Red | 5V / VCC | **Do not connect.** Tape it. |

The rule: the cable's TX goes to the robot's RX, and the cable's RX goes to the robot's TX.
Plug the USB end of the cable into the Pi.

If the dashboard later shows **NO LINK**, swap the white and green wires.
This is safe and does not damage anything.

## Step 3: Webcam and power

1. Plug the webcam into a **blue** USB port of the Pi.
2. Mount the webcam pointing forward and down at the leaves.
3. Power the Pi from the 5V 5A PD module with the USB C cable.
4. Turn on the robot battery. Wait about 1 minute for the Pi to start.

## Step 4: Open the dashboard on the phone

The Pi starts the dashboard by itself.

* **If the Pi is on your WiFi:** connect the phone to the same WiFi.
  Leouie will send you the address, for example `http://192.168.1.50:8000`.
* **If the Pi finds no known WiFi:** it makes its own WiFi.
  Connect the phone to **ARIS-Rover** (password `arisrover2026`) and open
  **http://10.42.0.1:8000**. The phone may say "no internet". Choose to stay connected.

## Step 5: Test, in this order

Keep the wheels lifted for tests 1 to 4.

1. **Status:** the top of the page should show **Link OK**, **Robot READY**, **Camera OK**.
   GPS shows **FIX** only outdoors with a clear sky.
2. **Forward:** hold ▲. All 4 wheels should turn forward.
   If one side turns backward, tell Leouie which side. It is a one line change.
3. **Turning:** hold ◀ then ▶. The two sides should turn in opposite directions.
4. **Safety:** press the emergency stop button on the robot while holding ▲.
   The wheels must stop, and the page shows **E-STOP**. Release the button.
   Then hold ▲ and close the browser. The wheels must stop within 1 second.
5. **On the floor:** put the robot down. Drive it slowly with the arrows.
   Hold your hand in front of the ultrasonic sensor while it drives forward.
   It should turn away (**AVOIDING**).
6. **Patrol:** tap **Start mission**, set Photos to 3, tap **Auto patrol**.
   The robot drives, stops, takes a photo, and repeats 3 times.
7. **Results:** tap **End mission**, wait for the AI analysis, then open **Results**.
   You should see the photos with the leaves marked and a map (outdoors).

Tap the red **STOP** button at any time to stop the robot.

## If something does not work

| Problem | Try this |
|---|---|
| Page does not open | Check the phone is on the same WiFi as the Pi. Wait 1 minute after power on. |
| **NO LINK** | Swap the white and green wires on J1. Check the black wire is on GND. Check the ESP32 has the new firmware. |
| **E-STOP** all the time | Check the emergency stop button is released. |
| **Camera NONE** | Unplug and plug the webcam again. |
| **GPS NO FIX** | Normal indoors. Go outdoors and wait 1 to 2 minutes. |
| Pi restarts when the motors start | Tell Leouie. The Pi power supply may be too weak. |

To turn off the Pi safely, unplug it only after the robot has stopped and no
mission is running. Avoid unplugging while the AI analysis is running.
