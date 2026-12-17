// A minimal network runner: convolutions, skip connections and one dense layer.
// No libraries, no allocation after the caller provides the two work buffers.
#pragma once
#include <math.h>
#include <string.h>

enum Op { CONV, SAVE, ADD, GRID, DENSE };

struct Layer {
  Op op;
  int in, out, k, stride, depthwise, relu6;
  const float *w, *b;
};

struct RoadOutput {
  float grid[6 * 12 * 12];  // three class scores, log height, x offset, y offset
  float lines[2];           // above 0 means the left / right road line is visible
};

// Floats needed in each work buffer: the largest activation, 48 channels at 24x24... plus 48x48x32.
static const int NN_BUFFER = 48 * 24 * 24 > 32 * 48 * 48 ? 48 * 24 * 24 : 32 * 48 * 48;
static const int NN_SAVE = 32 * 24 * 24;

inline void conv2d(const Layer &L, const float *x, int n, float *y, int *n_out) {
  const int m = (n + L.stride - 1) / L.stride, r = L.k / 2;
  if (L.k == 1) {
    const int size = n * n;
    for (int o = 0; o < L.out; o++) {
      float *d = y + o * size;
      for (int i = 0; i < size; i++) d[i] = L.b[o];
      for (int c = 0; c < L.in; c++) {
        const float w = L.w[o * L.in + c];
        const float *s = x + c * size;
        for (int i = 0; i < size; i++) d[i] += w * s[i];
      }
    }
  } else {
    const int per = L.depthwise ? 1 : L.in;
    for (int o = 0; o < L.out; o++)
      for (int v = 0; v < m; v++)
        for (int u = 0; u < m; u++) {
          float a = L.b[o];
          for (int c = 0; c < per; c++) {
            const float *w = L.w + (o * per + c) * L.k * L.k;
            const float *s = x + (L.depthwise ? o : c) * n * n;
            for (int j = -r; j <= r; j++) {
              const int yy = v * L.stride + j;
              if (yy < 0 || yy >= n) continue;
              for (int i = -r; i <= r; i++) {
                const int xx = u * L.stride + i;
                if (xx < 0 || xx >= n) continue;
                a += w[(j + r) * L.k + i + r] * s[yy * n + xx];
              }
            }
          }
          y[(o * m + v) * m + u] = a;
        }
  }
  if (L.relu6)
    for (int i = 0; i < L.out * m * m; i++) y[i] = y[i] < 0 ? 0 : y[i] > 6 ? 6 : y[i];
  *n_out = m;
}

// image: 96x96 grey bytes. a, b: NN_BUFFER floats each. save: NN_SAVE floats.
inline void run_network(const Layer *net, int layers, const unsigned char *image, float *a, float *b, float *save,
                        RoadOutput *out) {
  int n = 96, ch = 1;
  for (int i = 0; i < n * n; i++) a[i] = image[i] / 127.5f - 1.0f;
  for (int l = 0; l < layers; l++) {
    const Layer &L = net[l];
    if (L.op == SAVE) {
      memcpy(save, a, sizeof(float) * ch * n * n);
    } else if (L.op == ADD) {
      for (int i = 0; i < ch * n * n; i++) a[i] += save[i];
    } else if (L.op == GRID) {
      int m;
      conv2d(L, a, n, out->grid, &m);
    } else if (L.op == DENSE) {
      for (int o = 0; o < L.out; o++) {
        float s = L.b[o];
        for (int i = 0; i < L.in; i++) s += L.w[o * L.in + i] * a[i];
        out->lines[o] = s;
      }
    } else {
      int m;
      conv2d(L, a, n, b, &m);
      float *t = a; a = b; b = t;
      n = m; ch = L.out;
    }
  }
}
