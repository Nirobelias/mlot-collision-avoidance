// Algorithm 1 in C++. Same logic as mlot/controller.py; tests/test_firmware.py compares them.
#pragma once
#include <math.h>

struct Object {
  int cls;  // 0 pedestrian, 1 car, 2 motorcycle
  float x, y, height, score;
};

static const float FOCAL_PX = 74.0f;                       // measure for your lens: pixels * distance / size
static const float REAL_HEIGHT_CM[3] = {17.f, 14.f, 16.f};  // heights of your obstacles

inline float distance_cm(const Object &o) { return FOCAL_PX * REAL_HEIGHT_CM[o.cls] / (o.height < 1 ? 1 : o.height); }
inline float side_cm(const Object &o) { return (o.x - 48.f) * distance_cm(o) / FOCAL_PX; }

inline int decode_grid(const float *g, Object *out, int max_out, float conf = 0.5f) {
  float best[144];
  int cls[144], n = 0;
  for (int i = 0; i < 144; i++) {
    cls[i] = 0;
    for (int c = 1; c < 3; c++)
      if (g[c * 144 + i] > g[cls[i] * 144 + i]) cls[i] = c;
    best[i] = 1.f / (1.f + expf(-g[cls[i] * 144 + i]));
  }
  for (int y = 0; y < 12; y++)
    for (int x = 0; x < 12; x++) {
      const int i = y * 12 + x;
      if (best[i] < conf) continue;
      bool peak = true;
      for (int v = y - 1; v <= y + 1 && peak; v++)
        for (int u = x - 1; u <= x + 1; u++)
          if (v >= 0 && v < 12 && u >= 0 && u < 12 && best[v * 12 + u] > best[i]) { peak = false; break; }
      if (!peak || n >= max_out) continue;
      const float lh = g[3 * 144 + i] > 3.f ? 3.f : g[3 * 144 + i];
      out[n++] = {cls[i], (x + .5f + g[4 * 144 + i]) * 8, (y + .5f + g[5 * 144 + i]) * 8, 16.f * expf(lh), best[i]};
    }
  return n;
}

// Metres to the nearest object in the car's path, or -1.
inline float nearest_in_path(const Object *o, int n, float half_width_cm = 13.f) {
  float d = -1;
  for (int i = 0; i < n; i++)
    if (fabsf(side_cm(o[i])) < half_width_cm && (d < 0 || distance_cm(o[i]) / 100 < d)) d = distance_cm(o[i]) / 100;
  return d;
}

struct Command {
  int steer;  // -1 left, 0 straight, 1 right
  bool brake, takeover;
};

struct Controller {
  float headway_s = 3.0f;    // t in S_d = t V_c
  float fixed_gap_m = 0.0f;  // above 0 replaces the rule, as in the paper's 50 cm trial
  float release = 1.1f;
  bool paper_order = false;
  bool braking = false;

  Command step(bool left, bool right, float distance_m, float v) {
    const int steer = (right && !left) ? -1 : (left && !right) ? 1 : 0;
    if (!paper_order || (left && right)) {
      const float gap = (fixed_gap_m > 0 ? fixed_gap_m : headway_s * v) * (braking ? release : 1.0f);
      braking = distance_m >= 0 && distance_m < gap;
    } else {
      braking = false;
    }
    return {steer, braking, braking || steer != 0};
  }
};
