// ESP32-CAM (AI Thinker) + TB6612FNG. Camera -> network -> Algorithm 1 -> motors.
// Before the first drive, lift the wheels off the ground and check motor direction.
#include <Arduino.h>
#include <WebServer.h>
#include <WiFi.h>
#include <esp_camera.h>

#include "controller.h"
#include "roadnet_weights.h"
#if __has_include("secrets.h")
#include "secrets.h"  // #define WIFI_NAME "..." and #define WIFI_PASSWORD "..."
#endif

// TB6612FNG inputs. Tie PWMA, PWMB and STBY to 3V3; speed is set by PWM on the IN pins.
static const int PINS[4] = {14, 15, 13, 2};  // left IN1, IN2, right IN1, IN2
enum { L1, L2, R1, R2 };
static const int FIRST_CHANNEL = 2;  // PWM channels 2 to 5. The camera clock uses channel 0.
static const float CRUISE = 0.40f;          // duty cycle, 0..1
static const float SPEED_AT_CRUISE = 0.30f;  // m/s. Measure this on your car; there is no wheel sensor.

static Controller control;
static RoadOutput result;
static float *bufA, *bufB, *bufSave;
static WebServer server(80);
static String status_json = "{}";
static bool moving = true;

static void pwm(int i, int value) { ledcWrite(FIRST_CHANNEL + i, value); }

static void wheel(int p1, int p2, float duty) {  // negative is reverse
  const int v = constrain(int(fabsf(duty) * 255), 0, 255);
  pwm(p1, duty > 0 ? v : 0);
  pwm(p2, duty < 0 ? v : 0);
}

// Plugging: reverse the motors briefly, then short them.
static void brake_now() {
  if (moving) {
    wheel(L1, L2, -0.6f);
    wheel(R1, R2, -0.6f);
    delay(60);
  }
  for (int i = 0; i < 4; i++) pwm(i, 255);
  moving = false;
}

static void stop_forever(const char *why) {
  brake_now();
  for (;;) { Serial.println(why); delay(2000); }
}

static bool start_camera() {
  camera_config_t c = {};
  c.pin_pwdn = 32; c.pin_reset = -1; c.pin_xclk = 0; c.pin_sccb_sda = 26; c.pin_sccb_scl = 27;
  c.pin_d7 = 35; c.pin_d6 = 34; c.pin_d5 = 39; c.pin_d4 = 36; c.pin_d3 = 21; c.pin_d2 = 19; c.pin_d1 = 18; c.pin_d0 = 5;
  c.pin_vsync = 25; c.pin_href = 23; c.pin_pclk = 22;
  c.xclk_freq_hz = 20000000;
  c.ledc_timer = LEDC_TIMER_0; c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_GRAYSCALE;
  c.frame_size = FRAMESIZE_96X96;
  c.fb_count = 1;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  return esp_camera_init(&c) == ESP_OK;
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 4; i++) {
    ledcSetup(FIRST_CHANNEL + i, 1000, 8);
    ledcAttachPin(PINS[i], FIRST_CHANNEL + i);
  }
  wheel(L1, L2, 0);
  wheel(R1, R2, 0);
  bufA = (float *)ps_malloc(NN_BUFFER * sizeof(float));
  bufB = (float *)ps_malloc(NN_BUFFER * sizeof(float));
  bufSave = (float *)ps_malloc(NN_SAVE * sizeof(float));
  if (!bufA || !bufB || !bufSave) stop_forever("No PSRAM");
  if (!start_camera()) stop_forever("Camera failed");
  control.fixed_gap_m = 0.5f;  // the paper's trial setting; set to 0 for the three-second rule
#ifdef WIFI_NAME
  WiFi.begin(WIFI_NAME, WIFI_PASSWORD);
  for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) delay(250);
  Serial.println(WiFi.localIP());
  server.on("/", [] { server.send(200, "application/json", status_json); });
  server.begin();
#endif
}

void loop() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb || fb->len != 96 * 96) {  // blind: do not keep driving
    if (fb) esp_camera_fb_return(fb);
    brake_now();
    return;
  }
  const uint32_t t0 = millis();
  run_network(ROADNET, ROADNET_LAYERS, fb->buf, bufA, bufB, bufSave, &result);
  esp_camera_fb_return(fb);
  Object found[16];
  const int n = decode_grid(result.grid, found, 16);
  const float d = nearest_in_path(found, n);
  const bool left = result.lines[0] > 0, right = result.lines[1] > 0;
  const Command cmd = control.step(left, right, d, SPEED_AT_CRUISE);
  if (cmd.brake) {
    brake_now();
  } else {
    moving = true;
    wheel(L1, L2, cmd.steer < 0 ? CRUISE * 0.5f : CRUISE);
    wheel(R1, R2, cmd.steer > 0 ? CRUISE * 0.5f : CRUISE);
  }
  char line[160];
  snprintf(line, sizeof line, "{\"ms\":%lu,\"objects\":%d,\"distance_m\":%.2f,\"left\":%d,\"right\":%d,\"steer\":%d,\"brake\":%d}",
           (unsigned long)(millis() - t0), n, d, left, right, cmd.steer, cmd.brake);
  Serial.println(line);
  status_json = line;
#ifdef WIFI_NAME
  server.handleClient();
#endif
}
