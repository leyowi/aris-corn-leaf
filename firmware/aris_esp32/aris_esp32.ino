/*
 * ARIS rover firmware for the ESP32-S3 (N16R8)
 *
 * Based on the PCB engineer's "Complete Autonomous Robot Firmware".
 * Same pins, same JSON messages, same safety order. Changes:
 *
 *   1. Commands are accepted from TWO links, so either can be used:
 *        - Serial cable on J1 (GPIO1 = RX from Pi, GPIO2 = TX to Pi), 115200 baud
 *          one JSON message per line  <-- recommended
 *        - Wi-Fi "Robot_AP" + UDP port 4210 (original design, kept as a backup)
 *   2. GPS baud rate is found automatically (9600 or 38400; NEO-M10 often ships at 38400).
 *   3. Telemetry also says if the GPS has a fix and how many satellites.
 *
 * Safety order (unchanged):
 *   1. ESTOP     M_EN (GPIO8) LOW            -> stop
 *   2. FAILSAFE  no command for 500 ms       -> stop
 *   3. AVOID     obstacle < 25 cm and moving forward -> pivot away
 *   4. AUTO      follow the Pi's throttle / steering
 *
 * Serial Monitor (115200 baud): "ARIS rover ready." at start, then "ARIS running | ..." every 2 s.
 *
 * Arduino IDE: board "ESP32S3 Dev Module", Flash 16MB, Partition "16M Flash (3MB APP/9.9MB FATFS)",
 * PSRAM "Disabled" (GPIO37 is wired to the GPS SDA line; PSRAM is not needed).
 * Libraries: Adafruit VEML7700 Library, TinyGPSPlus, ArduinoJson (7.x). ESP32Servo is no longer needed.
 *
 * v1.2: the ESP32-S3 has only 8 PWM (LEDC) channels. The 8 motor pins used all of them, so the
 * servo took over a motor's channel and that motor kept running ("stuck forward", STOP not working).
 * Now both motors of a side share channels (they always get the same command): 4 motor channels,
 * and the servo gets its own channel 4.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <Adafruit_VEML7700.h>
#include <TinyGPS++.h>

// ================= PINS =================
#define M1_IN1 4
#define M1_IN2 5
#define M2_IN1 6
#define M2_IN2 7
#define M3_IN1 15
#define M3_IN2 16
#define M4_IN1 17
#define M4_IN2 18

// Set to -1 if a side spins backward when commanded forward
#define LEFT_SIDE_DIR  1
#define RIGHT_SIDE_DIR 1

#define M_EN_PIN       8
#define TRIG_PIN       9
#define ECHO_PIN       10
#define SERVO_PIN      11
#define VEML_SDA_PIN   39
#define VEML_SCL_PIN   40
#define GPS_RX_PIN     42   // NEO_TX
#define GPS_TX_PIN     41   // NEO_RX
#define PI_RX_PIN      1    // J1 RPI_RX: data from the Pi
#define PI_TX_PIN      2    // J1 RPI_TX: data to the Pi

// ================= SETTINGS =================
const char* AP_SSID = "Robot_AP";
const char* AP_PASS = "robot1234";
const int   UDP_PORT = 4210;
const long  PI_BAUD = 115200;

const unsigned long FAILSAFE_TIMEOUT_MS = 500;
const float OBSTACLE_STOP_CM = 25.0;
const long  GPS_BAUDS[] = {9600, 38400};

// ================= OBJECTS & STATE =================
WiFiUDP udp;
IPAddress rpiIP;
uint16_t rpiPort = 0;
bool udpPeer = false;

HardwareSerial piSerial(1);
HardwareSerial gpsSerial(2);
char lineBuf[256];
size_t lineLen = 0;

Adafruit_VEML7700 veml;
TinyGPSPlus gps;

bool vemlReady = false;
float distanceCm = 400.0;
float luxValue = 0.0;
double gpsLat = 0.0, gpsLon = 0.0;
int gpsBaudIdx = 0;
unsigned long gpsBaudStart = 0;
bool gpsBaudLocked = false;

String currentState = "FAILSAFE";
int cmdThrottle = 0, cmdSteering = 0, cmdServo = -1;
int servoAngle = 90, servoDir = 1;
unsigned long lastCommandTime = 0, lastSensorTime = 0, lastTelemetryTime = 0, lastStatusPrint = 0;
bool everHeardPi = false;

// ================= MOTORS (DRV8871 skid steer) =================
// PWM channels (the ESP32-S3 has 8). Left motors share channels 0/1, right motors 2/3.
#define CH_LEFT_IN1   0
#define CH_LEFT_IN2   1
#define CH_RIGHT_IN1  2
#define CH_RIGHT_IN2  3
#define CH_SERVO      4
const int MOTOR_PWM_FREQ = 1000, MOTOR_PWM_RES = 8;     // 0..255
const int SERVO_PWM_FREQ = 50,   SERVO_PWM_RES = 14;    // 20 ms period, 0..16383
bool pwmOk = true;

void attachPwm(int pin, int freq, int res, int channel) {
  if (!ledcAttachChannel(pin, freq, res, channel)) {
    pwmOk = false;
    if (Serial) Serial.printf("[PWM] ERROR: pin %d could not use channel %d\n", pin, channel);
  }
  ledcWrite(pin, 0);
}

// one side = two motors driven together; writing one pin sets its whole channel
void writeSide(int pinIn1, int pinIn2, int pwm) {
  pwm = constrain(pwm, -255, 255);
  if (pwm > 0)      { ledcWrite(pinIn1, pwm); ledcWrite(pinIn2, 0); }
  else if (pwm < 0) { ledcWrite(pinIn1, 0);   ledcWrite(pinIn2, -pwm); }
  else              { ledcWrite(pinIn1, 0);   ledcWrite(pinIn2, 0); }
}

void driveRobot(int throttle, int steering) {
  int leftPWM  = constrain(throttle + steering, -255, 255) * LEFT_SIDE_DIR;
  int rightPWM = constrain(throttle - steering, -255, 255) * RIGHT_SIDE_DIR;
  writeSide(M1_IN1, M1_IN2, leftPWM);    // also drives M2 (same channels)
  writeSide(M3_IN1, M3_IN2, rightPWM);   // also drives M4
}

void servoWrite(int angle) {
  angle = constrain(angle, 0, 180);
  uint32_t us = 500 + (uint32_t)angle * (2400 - 500) / 180;          // 500..2400 us pulse
  uint32_t duty = us * ((1UL << SERVO_PWM_RES) - 1) / 20000UL;         // of a 20 ms period
  ledcWrite(SERVO_PIN, duty);
}

void stopAllMotors() { driveRobot(0, 0); }

// ================= SENSORS =================
float readUltrasonic() {
  digitalWrite(TRIG_PIN, LOW);  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH); delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  long duration = pulseIn(ECHO_PIN, HIGH, 12000);   // ~200 cm max
  if (duration == 0) return 400.0;
  return (duration * 0.0343) / 2.0;
}

void readGps() {
  while (gpsSerial.available() > 0) gps.encode(gpsSerial.read());

  // find the GPS baud rate: if no valid sentence after 3 s, try the other rate
  if (!gpsBaudLocked) {
    if (gps.passedChecksum() > 0) {
      gpsBaudLocked = true;
      if (Serial) Serial.printf("[GPS] baud %ld OK\n", GPS_BAUDS[gpsBaudIdx]);
    } else if (millis() - gpsBaudStart > 3000) {
      gpsBaudIdx = (gpsBaudIdx + 1) % 2;
      gpsSerial.updateBaudRate(GPS_BAUDS[gpsBaudIdx]);
      gpsBaudStart = millis();
      if (Serial) Serial.printf("[GPS] trying baud %ld\n", GPS_BAUDS[gpsBaudIdx]);
    }
  }

  if (gps.location.isValid() && gps.location.age() < 5000) {
    gpsLat = gps.location.lat();
    gpsLon = gps.location.lng();
  } else {
    gpsLat = 0.0;   // 0 means "no fix" for the Pi
    gpsLon = 0.0;
  }
}

// ================= COMMANDS (from serial or UDP) =================
bool handleCommand(const char* text) {
  JsonDocument doc;
  if (deserializeJson(doc, text)) {
    stopAllMotors();          // malformed message: safety stop
    return false;
  }
  lastCommandTime = millis();
  everHeardPi = true;
  const char* cmd = doc["cmd"] | "STOP";
  if (strcmp(cmd, "MOVE") == 0) {
    cmdThrottle = doc["throttle"] | 0;
    cmdSteering = doc["steering"] | 0;
    cmdServo    = doc["servo"] | -1;
  } else if (strcmp(cmd, "SEARCH") == 0) {
    cmdThrottle = 0; cmdSteering = 110; cmdServo = -1;
  } else {
    cmdThrottle = 0; cmdSteering = 0; cmdServo = -1;
  }
  return true;
}

void readSerialLink() {
  while (piSerial.available() > 0) {
    char c = piSerial.read();
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) {
        lineBuf[lineLen] = '\0';
        handleCommand(lineBuf);
        lineLen = 0;
      }
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    } else {
      lineLen = 0;            // too long: drop it
    }
  }
}

void readUdpLink() {
  int packetSize = udp.parsePacket();
  if (packetSize <= 0) return;
  char buffer[256];
  int len = udp.read(buffer, sizeof(buffer) - 1);
  if (len <= 0) return;
  buffer[len] = '\0';
  if (handleCommand(buffer)) {
    rpiIP = udp.remoteIP();
    rpiPort = udp.remotePort();
    udpPeer = true;
  }
}

void sendTelemetry() {
  JsonDocument doc;
  doc["state"] = currentState;
  doc["dist"]  = round(distanceCm * 10.0) / 10.0;
  doc["angle"] = servoAngle;
  doc["lux"]   = round(luxValue * 10.0) / 10.0;
  doc["lat"]   = serialized(String(gpsLat, 7));
  doc["lon"]   = serialized(String(gpsLon, 7));
  doc["fix"]   = (gpsLat != 0.0) ? 1 : 0;
  doc["sats"]  = gps.satellites.isValid() ? gps.satellites.value() : 0;
  doc["estop"] = (digitalRead(M_EN_PIN) == LOW) ? 1 : 0;

  char out[300];
  size_t n = serializeJson(doc, out, sizeof(out));

  piSerial.write((uint8_t*)out, n);   // serial link (always)
  piSerial.write('\n');

  if (udpPeer) {                       // UDP link (if the Pi talked over Wi-Fi)
    udp.beginPacket(rpiIP, rpiPort);
    udp.write((uint8_t*)out, n);
    udp.endPacket();
  }
}

// ================= SETUP & LOOP =================
void setup() {
  Serial.begin(115200);               // USB debug messages (Serial Monitor)
  unsigned long waitStart = millis();  // give the Serial Monitor up to 2 s to connect,
  while (!Serial && millis() - waitStart < 2000) delay(10);  // so the first message is not lost
  pinMode(M_EN_PIN, INPUT);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  digitalWrite(TRIG_PIN, LOW);

  attachPwm(M1_IN1, MOTOR_PWM_FREQ, MOTOR_PWM_RES, CH_LEFT_IN1);
  attachPwm(M2_IN1, MOTOR_PWM_FREQ, MOTOR_PWM_RES, CH_LEFT_IN1);
  attachPwm(M1_IN2, MOTOR_PWM_FREQ, MOTOR_PWM_RES, CH_LEFT_IN2);
  attachPwm(M2_IN2, MOTOR_PWM_FREQ, MOTOR_PWM_RES, CH_LEFT_IN2);
  attachPwm(M3_IN1, MOTOR_PWM_FREQ, MOTOR_PWM_RES, CH_RIGHT_IN1);
  attachPwm(M4_IN1, MOTOR_PWM_FREQ, MOTOR_PWM_RES, CH_RIGHT_IN1);
  attachPwm(M3_IN2, MOTOR_PWM_FREQ, MOTOR_PWM_RES, CH_RIGHT_IN2);
  attachPwm(M4_IN2, MOTOR_PWM_FREQ, MOTOR_PWM_RES, CH_RIGHT_IN2);
  stopAllMotors();

  attachPwm(SERVO_PIN, SERVO_PWM_FREQ, SERVO_PWM_RES, CH_SERVO);
  servoWrite(90);

  Wire.begin(VEML_SDA_PIN, VEML_SCL_PIN);
  vemlReady = veml.begin(&Wire);

  gpsSerial.begin(GPS_BAUDS[0], SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);
  gpsBaudStart = millis();

  piSerial.begin(PI_BAUD, SERIAL_8N1, PI_RX_PIN, PI_TX_PIN);

  WiFi.softAP(AP_SSID, AP_PASS);
  WiFi.setSleep(false);
  udp.begin(UDP_PORT);

  if (Serial) Serial.printf("ARIS rover ready (v1.2). PWM: %s. Serial link on GPIO%d/%d, Wi-Fi %s. Light sensor: %s\n",
                pwmOk ? "OK" : "ERROR",
                PI_RX_PIN, PI_TX_PIN, AP_SSID, vemlReady ? "OK" : "missing");
}

void loop() {
  unsigned long now = millis();

  readSerialLink();
  readUdpLink();
  readGps();

  if (now - lastSensorTime >= 40) {
    lastSensorTime = now;
    if (cmdServo >= 0 && cmdServo <= 180) {
      servoAngle = cmdServo;
    } else {
      servoAngle += servoDir * 4;
      if (servoAngle >= 150) { servoAngle = 150; servoDir = -1; }
      if (servoAngle <= 30)  { servoAngle = 30;  servoDir = 1; }
    }
    servoWrite(servoAngle);
    distanceCm = readUltrasonic();
    if (vemlReady) luxValue = veml.readLux();
  }

  if (digitalRead(M_EN_PIN) == LOW) {
    currentState = "ESTOP";
    stopAllMotors();
  } else if (now - lastCommandTime > FAILSAFE_TIMEOUT_MS) {
    currentState = "FAILSAFE";
    stopAllMotors();
  } else if (distanceCm < OBSTACLE_STOP_CM && cmdThrottle > 0) {
    currentState = "AVOID";
    driveRobot(0, 140);                // pivot right until clear
  } else {
    currentState = "AUTO";
    driveRobot(cmdThrottle, cmdSteering);
  }

  // a status line in the Serial Monitor every 2 s, to check the robot without the dashboard
  if (now - lastStatusPrint >= 2000) {
    lastStatusPrint = now;
    if (Serial) {
      Serial.printf("ARIS running | PWM %s | state %s | Pi commands: %s | GPS %s, %d satellites | obstacle %.0f cm\n",
                    pwmOk ? "OK" : "ERROR",
                    currentState.c_str(),
                    (now - lastCommandTime < 1000) ? "YES" : (everHeardPi ? "lost" : "none yet"),
                    (gpsLat != 0.0) ? "FIX" : "no fix",
                    gps.satellites.isValid() ? (int)gps.satellites.value() : 0,
                    distanceCm);
    }
  }

  if (now - lastTelemetryTime >= 100) {
    lastTelemetryTime = now;
    sendTelemetry();
  }
}
