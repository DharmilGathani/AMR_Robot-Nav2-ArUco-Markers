// ============================================================
// pi_communication.ino  -  ESP32 AMR motor controller (v2)
// ESP32 + Cytron MDD10A + 2x quadrature hall encoders
// ESP32 Arduino core 3.x (ledcAttach / ledcWrite)
//
// Commands from Raspberry Pi (newline terminated):
//   CMD,left_pwm,right_pwm              Open-loop PWM -255..255 (tests only)
//   RPM,left_rpm,right_rpm              Closed-loop wheel speed, signed RPM (no reply)
//   STOP                                Immediate stop (no ramp)
//   RESET                               Zero encoder counters
//   PIDL,kp,ki,kd   PIDR,kp,ki,kd       PID gains per wheel
//   FF,ks_l,kv_l,ks_r,kv_r              Feedforward: PWM = ks + kv * |rpm|
//   ACC,rpm_per_s                       Target acceleration limit (0 = off)
//   DIR,mrev_l,mrev_r,esign_l,esign_r   Motor reverse (0/1), encoder sign (+1/-1)
//   GYRO,sign,scale                     Gyro yaw sign (+1/-1) and scale factor
//   GYROCAL                             Re-init gyro + measure bias (robot still!)
//   SWAP,enc,mot                        Software cable swap (0/1): enc=swap the two
//                                       encoders, mot=swap the two motor outputs
//   WD,0 / WD,1                         Disable / enable watchdog (500 ms)
//   SAVE                                Store settings in flash (survive reboot)
//   DEFAULTS                            Erase stored settings, load defaults
//   GET                                 Print settings
//
// Telemetry:
//   ENC,left,right      Signed counts, forward = increasing (20 Hz)
//   IMU,yaw_rad,rate_radps,ok   Integrated gyro yaw, CCW positive (20 Hz)
//   RPM_FB,TARGET_L=..,TARGET_R=..,ACTUAL_L=..,ACTUAL_R=..,PWM_L=..,PWM_R=.. (10 Hz)
//   WARN,WATCHDOG       Motors stopped because commands stopped arriving
//
// Setup order: DIR test -> FF sweep -> PID step tests -> SAVE  (use pid_tune.py)
// ============================================================

#include <Arduino.h>
#include <math.h>
#include <Preferences.h>
#include <Wire.h>

// ---------------- MPU6050 (gyro) ----------------
#define IMU_SDA   4
#define IMU_SCL   5
#define MPU_ADDR  0x68
const float GYRO_LSB_PER_DPS = 65.5f;            // +-500 deg/s range
const unsigned long IMU_INTERVAL_US = 5000;      // 200 Hz gyro integration

// ---------------- MOTOR PINS ----------------
// If the direction test says "motor outputs swapped", swap these two pairs.
#define LEFT_PWM   25
#define LEFT_DIR   26
#define RIGHT_PWM  27
#define RIGHT_DIR  32

// ---------------- ENCODER PINS ----------------
// If the direction test says "encoders swapped", swap these two pairs.
#define LEFT_A   22
#define LEFT_B   23
#define RIGHT_A  34
#define RIGHT_B  35

#define PWM_FREQ 20000
#define PWM_RES  8

// ---------------- ENCODER ----------------
const float LEFT_CPR  = 269.6f;   // counts per WHEEL revolution
const float RIGHT_CPR = 268.4f;

// ---------------- LOOP TIMING ----------------
const unsigned long PID_INTERVAL_MS     = 100;  // 10 Hz speed loop
const unsigned long ENC_INTERVAL_MS     = 50;   // 20 Hz encoder telemetry
const unsigned long FB_INTERVAL_MS      = 100;  // 10 Hz RPM telemetry
const unsigned long WATCHDOG_TIMEOUT_MS = 500;  // Pi streams commands at 20 Hz

const float RPM_FILTER         = 0.5f;   // 1.0 = no filtering
const float INTEGRAL_LIMIT_PWM = 80.0f;  // max PWM contribution of the I-term
const float MAX_RPM            = 300.0f;

// ---------------- WHEEL STATE ----------------
struct Wheel {
  // configuration (saved to flash)
  bool  motorReverse;
  int   encSign;
  float kp, ki, kd;
  float ks, kv;
  // runtime state
  float cmdRPM;      // requested by Pi
  float targetRPM;   // after acceleration ramp
  float rpm;         // measured (filtered)
  float prevRPM;
  float integral;
  long  prevCount;
  int   pwm;
};

Wheel L;
Wheel R;
float accelLimit = 150.0f;  // RPM per second

volatile long leftCount  = 0;
volatile long rightCount = 0;

enum ControlMode { OPEN_LOOP, PID_MODE };
ControlMode controlMode = OPEN_LOOP;

bool watchdogEnabled = true;
unsigned long lastPIDUpdate   = 0;
unsigned long lastEncSend     = 0;
unsigned long lastFbSend      = 0;
unsigned long lastCommandTime = 0;

// ---------------- CABLE SWAP (software) ----------------
bool swapEnc = false;   // left wheel reads the right encoder pins and vice versa
bool swapMot = false;   // left command goes to the right motor pins and vice versa

// ---------------- GYRO STATE ----------------
bool   imuOk = false;
int    gyroSign = 1;          // set with GYRO command (imutest)
float  gyroScale = 1.0f;      // set with GYRO command (3-turn test)
float  gyroBiasRaw = 0.0f;
double imuYaw = 0.0;          // integrated yaw, rad, unwrapped
float  gyroRate = 0.0f;       // rad/s
unsigned long lastImuMicros = 0;
unsigned long stillSince = 0;
bool   stillTiming = false;
int    imuErrors = 0;
unsigned long lastImuCheck = 0;
unsigned long imuResets = 0;   // times the MPU had to be re-woken (motor noise / brown-out)

Preferences prefs;
String rxBuffer;

// ============================================================
// SETTINGS (defaults + flash storage)
// ============================================================
void loadDefaults()
{
  L.motorReverse = false;  R.motorReverse = false;
  L.encSign = -1;          R.encSign = 1;
  L.kp = 0.5f;  L.ki = 1.5f;  L.kd = 0.0f;
  R.kp = 0.5f;  R.ki = 1.5f;  R.kd = 0.0f;
  L.ks = 30.0f; L.kv = 0.70f;
  R.ks = 30.0f; R.kv = 0.70f;
  accelLimit = 150.0f;
  gyroSign = 1;
  gyroScale = 1.0f;
  swapEnc = false;
  swapMot = false;
}

void loadSettings()
{
  loadDefaults();
  prefs.begin("amr", true);
  if (prefs.getBool("valid", false)) {
    L.motorReverse = prefs.getBool("mrL", L.motorReverse);
    R.motorReverse = prefs.getBool("mrR", R.motorReverse);
    L.encSign = prefs.getInt("esL", L.encSign);
    R.encSign = prefs.getInt("esR", R.encSign);
    L.kp = prefs.getFloat("kpL", L.kp);  L.ki = prefs.getFloat("kiL", L.ki);
    L.kd = prefs.getFloat("kdL", L.kd);
    R.kp = prefs.getFloat("kpR", R.kp);  R.ki = prefs.getFloat("kiR", R.ki);
    R.kd = prefs.getFloat("kdR", R.kd);
    L.ks = prefs.getFloat("ksL", L.ks);  L.kv = prefs.getFloat("kvL", L.kv);
    R.ks = prefs.getFloat("ksR", R.ks);  R.kv = prefs.getFloat("kvR", R.kv);
    accelLimit = prefs.getFloat("acc", accelLimit);
    gyroSign = prefs.getInt("gSign", gyroSign);
    gyroScale = prefs.getFloat("gScale", gyroScale);
    swapEnc = prefs.getBool("swEnc", swapEnc);
    swapMot = prefs.getBool("swMot", swapMot);
  }
  prefs.end();
}

void saveSettings()
{
  prefs.begin("amr", false);
  prefs.putBool("mrL", L.motorReverse);  prefs.putBool("mrR", R.motorReverse);
  prefs.putInt("esL", L.encSign);        prefs.putInt("esR", R.encSign);
  prefs.putFloat("kpL", L.kp);  prefs.putFloat("kiL", L.ki);  prefs.putFloat("kdL", L.kd);
  prefs.putFloat("kpR", R.kp);  prefs.putFloat("kiR", R.ki);  prefs.putFloat("kdR", R.kd);
  prefs.putFloat("ksL", L.ks);  prefs.putFloat("kvL", L.kv);
  prefs.putFloat("ksR", R.ks);  prefs.putFloat("kvR", R.kv);
  prefs.putFloat("acc", accelLimit);
  prefs.putInt("gSign", gyroSign);
  prefs.putFloat("gScale", gyroScale);
  prefs.putBool("swEnc", swapEnc);
  prefs.putBool("swMot", swapMot);
  prefs.putBool("valid", true);
  prefs.end();
}

void clearSettings()
{
  prefs.begin("amr", false);
  prefs.clear();
  prefs.end();
  loadDefaults();
}

// ============================================================
// ENCODER INTERRUPTS (interrupt on A, B gives direction)
// ============================================================
void IRAM_ATTR leftEncoderISR()
{
  if (digitalRead(LEFT_A) == digitalRead(LEFT_B)) leftCount++;
  else leftCount--;
}

void IRAM_ATTR rightEncoderISR()
{
  if (digitalRead(RIGHT_A) == digitalRead(RIGHT_B)) rightCount++;
  else rightCount--;
}

void readRawCounts(long &left, long &right)
{
  noInterrupts();
  long a = leftCount;
  long b = rightCount;
  interrupts();
  if (swapEnc) { left = b; right = a; }
  else         { left = a; right = b; }
}

// ============================================================
// MOTOR OUTPUT
// ============================================================
void setMotor(int pwmPin, int dirPin, int value, bool reverseMotor)
{
  value = constrain(value, -255, 255);
  if (reverseMotor) value = -value;

  if (value == 0) {
    ledcWrite(pwmPin, 0);
    return;
  }
  digitalWrite(dirPin, (value > 0) ? HIGH : LOW);
  ledcWrite(pwmPin, abs(value));
}

void applyOutputs(int leftPWM, int rightPWM)
{
  if (swapMot) {
    setMotor(RIGHT_PWM, RIGHT_DIR, leftPWM, L.motorReverse);
    setMotor(LEFT_PWM, LEFT_DIR, rightPWM, R.motorReverse);
  } else {
    setMotor(LEFT_PWM, LEFT_DIR, leftPWM, L.motorReverse);
    setMotor(RIGHT_PWM, RIGHT_DIR, rightPWM, R.motorReverse);
  }
  L.pwm = leftPWM;
  R.pwm = rightPWM;
}

void resetWheel(Wheel &w)
{
  w.cmdRPM = 0.0f;
  w.targetRPM = 0.0f;
  w.integral = 0.0f;
  w.prevRPM = w.rpm;
}

void hardStop()
{
  resetWheel(L);
  resetWheel(R);
  applyOutputs(0, 0);
  controlMode = OPEN_LOOP;
}

void resetEncoders()
{
  noInterrupts();
  leftCount = 0;
  rightCount = 0;
  interrupts();
  L.prevCount = 0;  R.prevCount = 0;
  L.rpm = 0.0f;     R.rpm = 0.0f;
  L.prevRPM = 0.0f; R.prevRPM = 0.0f;
}

// ============================================================
// SPEED MEASUREMENT, RAMP, PID
// ============================================================
void measureWheel(Wheel &w, long rawCount, float cpr, float dt)
{
  long delta = rawCount - w.prevCount;
  w.prevCount = rawCount;
  float raw = ((float)delta / cpr) * (60.0f / dt) * (float)w.encSign;
  w.rpm = RPM_FILTER * raw + (1.0f - RPM_FILTER) * w.rpm;
}

void rampTarget(Wheel &w, float dt)
{
  float next;
  if (accelLimit <= 0.0f) {
    next = w.cmdRPM;
  } else {
    float step = accelLimit * dt;
    float diff = w.cmdRPM - w.targetRPM;
    if (diff > step)  diff = step;
    if (diff < -step) diff = -step;
    next = w.targetRPM + diff;
  }
  // Direction change: old integral is wrong for the new direction.
  if ((next > 0.0f && w.targetRPM < 0.0f) || (next < 0.0f && w.targetRPM > 0.0f)) {
    w.integral = 0.0f;
  }
  w.targetRPM = next;
}

int computePWM(Wheel &w, float dt)
{
  if (fabsf(w.targetRPM) < 0.5f) {
    w.integral = 0.0f;
    w.prevRPM = w.rpm;
    return 0;
  }

  float error = w.targetRPM - w.rpm;

  // Feedforward: static friction offset + slope
  float ff = w.ks + w.kv * fabsf(w.targetRPM);
  if (w.targetRPM < 0.0f) ff = -ff;

  // Derivative on measurement (no kick when the target changes)
  float dMeas = (w.rpm - w.prevRPM) / dt;
  w.prevRPM = w.rpm;

  float pTerm = w.kp * error;
  float dTerm = -w.kd * dMeas;

  // Anti-windup: do not integrate while saturated in the same direction
  float trial = ff + pTerm + w.ki * w.integral + dTerm;
  bool pushingIntoLimit = (trial >= 255.0f && error > 0.0f) ||
                          (trial <= -255.0f && error < 0.0f);
  if (w.ki > 0.0001f) {
    if (!pushingIntoLimit) {
      w.integral += error * dt;
      float lim = INTEGRAL_LIMIT_PWM / w.ki;
      w.integral = constrain(w.integral, -lim, lim);
    }
  } else {
    w.integral = 0.0f;
  }

  float out = ff + pTerm + w.ki * w.integral + dTerm;
  out = constrain(out, -255.0f, 255.0f);

  // Never drive against the requested direction (prevents chatter)
  if (w.targetRPM > 0.0f && out < 0.0f) out = 0.0f;
  if (w.targetRPM < 0.0f && out > 0.0f) out = 0.0f;

  return (int)lroundf(out);
}

void updateControl()
{
  unsigned long now = millis();
  unsigned long elapsed = now - lastPIDUpdate;
  if (elapsed < PID_INTERVAL_MS) return;

  float dt = elapsed / 1000.0f;
  lastPIDUpdate = now;

  long rl, rr;
  readRawCounts(rl, rr);
  measureWheel(L, rl, LEFT_CPR, dt);
  measureWheel(R, rr, RIGHT_CPR, dt);

  if (controlMode != PID_MODE) return;

  rampTarget(L, dt);
  rampTarget(R, dt);
  applyOutputs(computePWM(L, dt), computePWM(R, dt));
}

// ============================================================
// MPU6050 GYRO (Z axis only - robot moves on a flat floor)
// ============================================================
bool mpuWrite(uint8_t reg, uint8_t value)
{
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool mpuRead(uint8_t reg, uint8_t *buf, uint8_t len)
{
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, len) != len) return false;
  for (uint8_t i = 0; i < len; i++) buf[i] = Wire.read();
  return true;
}

bool mpuReadGz(int16_t &gz)
{
  uint8_t b[2];
  if (!mpuRead(0x47, b, 2)) return false;   // GYRO_ZOUT_H, GYRO_ZOUT_L
  gz = (int16_t)(((uint16_t)b[0] << 8) | b[1]);
  return true;
}

// Fast re-configuration without reset or delays (used for recovery while driving)
bool imuWake()
{
  bool ok = mpuWrite(0x6B, 0x01);   // wake up, clock = gyro X PLL
  ok = ok && mpuWrite(0x19, 4);
  ok = ok && mpuWrite(0x1A, 3);
  ok = ok && mpuWrite(0x1B, 0x08);
  int16_t test;
  return ok && mpuReadGz(test);
}

bool imuInit()
{
  Wire.begin(IMU_SDA, IMU_SCL, 100000);   // 100 kHz: more robust against motor noise
  Wire.setTimeOut(5);
  delay(20);
  if (!mpuWrite(0x6B, 0x80)) return false;  // device reset
  delay(100);
  mpuWrite(0x6B, 0x01);   // wake up, clock = gyro X PLL
  delay(20);
  mpuWrite(0x19, 4);      // sample rate 1 kHz / (1+4) = 200 Hz
  mpuWrite(0x1A, 3);      // digital low-pass ~44 Hz
  mpuWrite(0x1B, 0x08);   // gyro +-500 deg/s
  mpuWrite(0x1C, 0x00);   // accel +-2 g
  uint8_t who = 0;
  mpuRead(0x75, &who, 1);
  Serial.printf("IMU_WHOAMI,0x%02X\n", who);  // 0x68 genuine; clones may differ
  int16_t test;
  return mpuReadGz(test);
}

// Robot must be still. Blocks for about 1.5 s.
void imuCalibrate()
{
  if (!imuOk) return;
  long sum = 0;
  int n = 0;
  for (int i = 0; i < 300; i++) {
    int16_t gz;
    if (mpuReadGz(gz)) { sum += gz; n++; }
    delay(5);
  }
  if (n > 0) gyroBiasRaw = (float)sum / n;
  imuYaw = 0.0;
  lastImuMicros = micros();
  Serial.printf("IMU_CAL,bias_raw=%.2f,samples=%d\n", gyroBiasRaw, n);
}

void updateIMU()
{
  // Health check every 300 ms: if the MPU6050 fell asleep (power dip resets it)
  // or stopped answering (I2C noise), wake it up again. Bias is kept.
  if (millis() - lastImuCheck > 300) {
    lastImuCheck = millis();
    uint8_t pm = 0xFF;
    bool readOk = mpuRead(0x6B, &pm, 1);
    if (!readOk || (pm & 0x40) || !imuOk) {
      bool ok = imuWake();
      if (ok) {
        imuResets++;
        if (!imuOk) Serial.println("IMU_RECOVERED");
        else Serial.println("WARN,IMU_REWOKEN");
        imuOk = true;
        imuErrors = 0;
        lastImuMicros = micros();
      } else if (imuOk) {
        imuOk = false;
        Serial.println("WARN,IMU_LOST");
      }
    }
  }

  if (!imuOk) return;
  unsigned long now = micros();
  unsigned long elapsed = now - lastImuMicros;
  if (elapsed < IMU_INTERVAL_US) return;
  lastImuMicros = now;
  float dt = elapsed * 1e-6f;

  int16_t raw;
  if (!mpuReadGz(raw)) {
    if (++imuErrors > 20) {
      imuOk = false;
      Serial.println("WARN,IMU_LOST");
    }
    return;
  }
  imuErrors = 0;

  // Standing still (motors off, wheels not turning): learn bias, freeze yaw.
  bool still = (L.pwm == 0 && R.pwm == 0 && fabsf(L.rpm) < 0.5f && fabsf(R.rpm) < 0.5f);
  if (still) {
    if (!stillTiming) { stillTiming = true; stillSince = millis(); }
  } else {
    stillTiming = false;
  }
  if (still && (millis() - stillSince > 500)) {
    gyroBiasRaw += 0.002f * ((float)raw - gyroBiasRaw);
    gyroRate = 0.0f;
    return;
  }

  gyroRate = ((float)raw - gyroBiasRaw) / GYRO_LSB_PER_DPS * DEG_TO_RAD
             * gyroScale * (float)gyroSign;
  imuYaw += (double)gyroRate * dt;
}

// ============================================================
// SERIAL COMMANDS
// ============================================================
int parseValues(const String &cmd, float *values, int maxValues)
{
  int comma = cmd.indexOf(',');
  if (comma < 0) return 0;

  int count = 0;
  int start = comma + 1;
  while (start <= (int)cmd.length() && count < maxValues) {
    int next = cmd.indexOf(',', start);
    String token = (next < 0) ? cmd.substring(start) : cmd.substring(start, next);
    token.trim();
    if (token.length() == 0) return 0;
    values[count++] = token.toFloat();
    if (next < 0) break;
    start = next + 1;
  }
  return count;
}

void printSettings()
{
  Serial.printf(
      "SETTINGS,KP_L=%.3f,KI_L=%.3f,KD_L=%.3f,KS_L=%.2f,KV_L=%.4f,"
      "KP_R=%.3f,KI_R=%.3f,KD_R=%.3f,KS_R=%.2f,KV_R=%.4f,"
      "ACC=%.1f,MREV_L=%d,MREV_R=%d,ESIGN_L=%d,ESIGN_R=%d,WD=%d,"
      "CPR_L=%.1f,CPR_R=%.1f,IMU_OK=%d,GSIGN=%d,GSCALE=%.4f,SWAP_ENC=%d,SWAP_MOT=%d,IMU_RESETS=%lu\n",
      L.kp, L.ki, L.kd, L.ks, L.kv,
      R.kp, R.ki, R.kd, R.ks, R.kv,
      accelLimit, L.motorReverse ? 1 : 0, R.motorReverse ? 1 : 0,
      L.encSign, R.encSign, watchdogEnabled ? 1 : 0,
      LEFT_CPR, RIGHT_CPR, imuOk ? 1 : 0, gyroSign, gyroScale,
      swapEnc ? 1 : 0, swapMot ? 1 : 0, imuResets);
}

void processCommand(String command)
{
  command.trim();
  if (command.length() == 0) return;

  float v[5] = {0, 0, 0, 0, 0};
  lastCommandTime = millis();

  // ---- most frequent command first, silent ----
  if (command.startsWith("RPM,")) {
    if (parseValues(command, v, 2) == 2) {
      if (controlMode != PID_MODE) {
        resetWheel(L);
        resetWheel(R);
        controlMode = PID_MODE;
      }
      L.cmdRPM = constrain(v[0], -MAX_RPM, MAX_RPM);
      R.cmdRPM = constrain(v[1], -MAX_RPM, MAX_RPM);
      return;
    }
  }
  else if (command == "STOP") {
    hardStop();
    Serial.println("OK,STOP");
    return;
  }
  else if (command.startsWith("CMD,")) {
    if (parseValues(command, v, 2) == 2) {
      resetWheel(L);
      resetWheel(R);
      controlMode = OPEN_LOOP;
      applyOutputs(constrain((int)v[0], -255, 255), constrain((int)v[1], -255, 255));
      return;
    }
  }
  else if (command == "RESET") {
    resetEncoders();
    Serial.println("OK,RESET");
    return;
  }
  else if (command == "GET") {
    printSettings();
    return;
  }
  else if (command == "SAVE") {
    saveSettings();
    Serial.println("OK,SAVE");
    printSettings();
    return;
  }
  else if (command == "DEFAULTS") {
    hardStop();
    clearSettings();
    Serial.println("OK,DEFAULTS");
    printSettings();
    return;
  }
  else if (command.startsWith("WD,")) {
    if (parseValues(command, v, 1) == 1) {
      watchdogEnabled = (v[0] != 0.0f);
      Serial.printf("OK,WD,%d\n", watchdogEnabled ? 1 : 0);
      return;
    }
  }
  else if (command.startsWith("ACC,")) {
    if (parseValues(command, v, 1) == 1) {
      accelLimit = constrain(v[0], 0.0f, 5000.0f);
      printSettings();
      return;
    }
  }
  else if (command.startsWith("PIDL,")) {
    if (parseValues(command, v, 3) == 3) {
      L.kp = v[0]; L.ki = v[1]; L.kd = v[2]; L.integral = 0.0f;
      printSettings();
      return;
    }
  }
  else if (command.startsWith("PIDR,")) {
    if (parseValues(command, v, 3) == 3) {
      R.kp = v[0]; R.ki = v[1]; R.kd = v[2]; R.integral = 0.0f;
      printSettings();
      return;
    }
  }
  else if (command.startsWith("FF,")) {
    if (parseValues(command, v, 4) == 4) {
      L.ks = constrain(v[0], 0.0f, 200.0f);  L.kv = constrain(v[1], 0.0f, 10.0f);
      R.ks = constrain(v[2], 0.0f, 200.0f);  R.kv = constrain(v[3], 0.0f, 10.0f);
      printSettings();
      return;
    }
  }
  else if (command.startsWith("GYRO,")) {
    if (parseValues(command, v, 2) == 2) {
      gyroSign = (v[0] < 0.0f) ? -1 : 1;
      gyroScale = constrain(v[1], 0.5f, 1.5f);
      printSettings();
      return;
    }
  }
  else if (command.startsWith("SWAP,")) {
    if (parseValues(command, v, 2) == 2) {
      hardStop();
      swapEnc = (v[0] != 0.0f);
      swapMot = (v[1] != 0.0f);
      resetEncoders();
      printSettings();
      return;
    }
  }
  else if (command == "GYROCAL") {
    hardStop();
    imuOk = imuInit();
    imuCalibrate();
    printSettings();
    return;
  }
  else if (command.startsWith("DIR,")) {
    if (parseValues(command, v, 4) == 4) {
      hardStop();
      L.motorReverse = (v[0] != 0.0f);
      R.motorReverse = (v[1] != 0.0f);
      L.encSign = (v[2] < 0.0f) ? -1 : 1;
      R.encSign = (v[3] < 0.0f) ? -1 : 1;
      resetEncoders();
      printSettings();
      return;
    }
  }

  Serial.print("ERR,");
  Serial.println(command);
}

void readSerial()
{
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (rxBuffer.length() > 0) {
        processCommand(rxBuffer);
        rxBuffer = "";
      }
    } else if (rxBuffer.length() < 80) {
      rxBuffer += c;
    } else {
      rxBuffer = "";  // overlong line: drop it
    }
  }
}

// ============================================================
// TELEMETRY
// ============================================================
void sendEncoderTelemetry()
{
  long left, right;
  readRawCounts(left, right);
  Serial.printf("ENC,%ld,%ld\n", left * L.encSign, right * R.encSign);
}

void sendIMUTelemetry()
{
  Serial.printf("IMU,%.6f,%.4f,%d\n", imuYaw, gyroRate, imuOk ? 1 : 0);
}

void sendRPMTelemetry()
{
  Serial.printf("RPM_FB,TARGET_L=%.1f,TARGET_R=%.1f,ACTUAL_L=%.1f,ACTUAL_R=%.1f,PWM_L=%d,PWM_R=%d\n",
                L.targetRPM, R.targetRPM, L.rpm, R.rpm, L.pwm, R.pwm);
}

// ============================================================
// SETUP / LOOP
// ============================================================
void setup()
{
  Serial.begin(115200);
  rxBuffer.reserve(80);

  memset(&L, 0, sizeof(L));
  memset(&R, 0, sizeof(R));
  loadSettings();

  pinMode(LEFT_DIR, OUTPUT);
  pinMode(RIGHT_DIR, OUTPUT);
  bool lOk = ledcAttach(LEFT_PWM, PWM_FREQ, PWM_RES);
  bool rOk = ledcAttach(RIGHT_PWM, PWM_FREQ, PWM_RES);

  pinMode(LEFT_A, INPUT);
  pinMode(LEFT_B, INPUT);
  pinMode(RIGHT_A, INPUT);
  pinMode(RIGHT_B, INPUT);
  attachInterrupt(digitalPinToInterrupt(LEFT_A), leftEncoderISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(RIGHT_A), rightEncoderISR, CHANGE);

  hardStop();

  // Gyro: robot must stand still for ~2 s after power-up / port open
  imuOk = imuInit();
  if (imuOk) {
    imuCalibrate();
  } else {
    Serial.println("WARN,IMU_NOT_FOUND");
  }

  unsigned long now = millis();
  lastPIDUpdate = now;
  lastEncSend = now;
  lastFbSend = now;
  lastCommandTime = now;

  Serial.println("ESP32_AMR_PID_READY");
  Serial.printf("PWM_READY,L=%d,R=%d\n", lOk ? 1 : 0, rOk ? 1 : 0);
  printSettings();
}

void loop()
{
  readSerial();
  updateControl();
  updateIMU();

  if (watchdogEnabled && (millis() - lastCommandTime > WATCHDOG_TIMEOUT_MS)) {
    if (controlMode == PID_MODE || L.pwm != 0 || R.pwm != 0) {
      hardStop();
      Serial.println("WARN,WATCHDOG");
    }
  }

  unsigned long now = millis();
  if (now - lastEncSend >= ENC_INTERVAL_MS) {
    lastEncSend = now;
    sendEncoderTelemetry();
    sendIMUTelemetry();
  }
  if (now - lastFbSend >= FB_INTERVAL_MS) {
    lastFbSend = now;
    sendRPMTelemetry();
  }
}

