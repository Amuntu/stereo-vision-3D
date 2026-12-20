/*
 * Turntable firmware - Arduino Uno + TB6600 + NEMA17
 * ---------------------------------------------------
 * Library: AccelStepper (Arduino IDE -> Library Manager -> "AccelStepper" by Mike McCauley)
 *
 * Wiring (TB6600 "common cathode": all minus inputs to Arduino GND):
 *   PUL+ -> D3      PUL- -> GND
 *   DIR+ -> D4      DIR- -> GND
 *   ENA+ -> D5      ENA- -> GND     (or leave ENA unconnected = always enabled)
 *   A+/A-/B+/B- -> motor coils, VCC/GND -> 12-24 V supply
 * TB6600 DIP switches: set micro-steps to the same value as `microsteps` in config.yaml,
 * and the current to the motor's rated current (typ. 1.0-1.7 A for a NEMA17).
 *
 * Serial protocol (115200 baud, newline terminated) - one command per line:
 *   PING            -> PONG
 *   SPEED <sps>     -> OK SPEED <sps>          max speed, micro-steps/s
 *   ACCEL <sps2>    -> OK ACCEL <sps2>
 *   EN <0|1>        -> OK EN <0|1>
 *   MOVE <steps>    -> OK MOVE <steps>, then DONE <pos> when motion has finished
 *   POS             -> POS <pos>
 *   ZERO            -> OK ZERO                 current position becomes 0
 *   STOP            -> OK STOP, then DONE <pos> (decelerates)
 * Anything else     -> ERR <reason>
 */
#include <AccelStepper.h>

// ---------------------------------------------------------------- pins
const uint8_t PIN_STEP = 3;
const uint8_t PIN_DIR  = 4;
const uint8_t PIN_EN   = 5;

// Most TB6600 boards: ENA input energised (HIGH with common cathode) = driver DISABLED.
// If your motor is free-wheeling when it should hold, swap these two values.
const uint8_t EN_ACTIVE   = LOW;   // level that ENABLES the driver
const uint8_t EN_INACTIVE = HIGH;

const bool INVERT_DIR = false;     // flip if the plate turns the "wrong" way

AccelStepper stepper(AccelStepper::DRIVER, PIN_STEP, PIN_DIR);

char   lineBuf[48];
uint8_t lineLen = 0;
bool   moving = false;

void setEnabled(bool on) {
  digitalWrite(PIN_EN, on ? EN_ACTIVE : EN_INACTIVE);
}

void handleCommand(char *cmd) {
  char *arg = strchr(cmd, ' ');
  if (arg) { *arg = '\0'; arg++; }

  if (!strcmp(cmd, "PING")) {
    Serial.println(F("PONG"));
  } else if (!strcmp(cmd, "SPEED") && arg) {
    float v = atof(arg);
    if (v <= 0) { Serial.println(F("ERR bad speed")); return; }
    stepper.setMaxSpeed(v);
    Serial.print(F("OK SPEED ")); Serial.println(v, 0);
  } else if (!strcmp(cmd, "ACCEL") && arg) {
    float a = atof(arg);
    if (a <= 0) { Serial.println(F("ERR bad accel")); return; }
    stepper.setAcceleration(a);
    Serial.print(F("OK ACCEL ")); Serial.println(a, 0);
  } else if (!strcmp(cmd, "EN") && arg) {
    bool on = atoi(arg) != 0;
    setEnabled(on);
    Serial.print(F("OK EN ")); Serial.println(on ? 1 : 0);
  } else if (!strcmp(cmd, "MOVE") && arg) {
    long steps = atol(arg);
    if (moving) { Serial.println(F("ERR busy")); return; }
    setEnabled(true);
    stepper.move(steps);
    moving = (steps != 0);
    Serial.print(F("OK MOVE ")); Serial.println(steps);
    if (!moving) { Serial.print(F("DONE ")); Serial.println(stepper.currentPosition()); }
  } else if (!strcmp(cmd, "POS")) {
    Serial.print(F("POS ")); Serial.println(stepper.currentPosition());
  } else if (!strcmp(cmd, "ZERO")) {
    if (moving) { Serial.println(F("ERR busy")); return; }
    stepper.setCurrentPosition(0);
    Serial.println(F("OK ZERO"));
  } else if (!strcmp(cmd, "STOP")) {
    stepper.stop();
    Serial.println(F("OK STOP"));
  } else {
    Serial.println(F("ERR unknown command"));
  }
}

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      lineBuf[lineLen] = '\0';
      if (lineLen) handleCommand(lineBuf);
      lineLen = 0;
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = toupper(c);
    }
  }
}

void setup() {
  pinMode(PIN_EN, OUTPUT);
  setEnabled(true);
  stepper.setPinsInverted(INVERT_DIR, false, false);
  stepper.setMinPulseWidth(5);       // TB6600 needs >= 2.5 us pulses
  stepper.setMaxSpeed(1600);
  stepper.setAcceleration(1200);
  Serial.begin(115200);
  Serial.println(F("READY TURNTABLE 1.0"));
}

void loop() {
  readSerial();
  stepper.run();                     // non-blocking: serial stays responsive while moving
  if (moving && stepper.distanceToGo() == 0) {
    moving = false;
    Serial.print(F("DONE ")); Serial.println(stepper.currentPosition());
  }
}
