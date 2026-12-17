// Runs the firmware's network and controller on a PC. Reads raw 96x96 images from stdin.
#include <cstdio>
#include <vector>

#include "include/controller.h"
#include "include/roadnet_weights.h"

int main() {
  std::vector<unsigned char> img(96 * 96);
  std::vector<float> a(NN_BUFFER), b(NN_BUFFER), s(NN_SAVE);
  RoadOutput out;
  Object found[16];
  Controller c;
  c.fixed_gap_m = 0.5f;
  while (fread(img.data(), 1, img.size(), stdin) == img.size()) {
    run_network(ROADNET, ROADNET_LAYERS, img.data(), a.data(), b.data(), s.data(), &out);
    const float d = nearest_in_path(found, decode_grid(out.grid, found, 16));
    const Command k = c.step(out.lines[0] > 0, out.lines[1] > 0, d, 0.3f);
    for (float v : out.grid) printf("%.5f ", v);
    printf("%.5f %.5f %.5f %d %d %d\n", out.lines[0], out.lines[1], d, k.steer, k.brake, k.takeover);
  }
}
