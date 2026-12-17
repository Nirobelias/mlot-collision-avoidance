"""Network outputs to objects with a distance. Needs only NumPy and ONNX Runtime."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .scene import CLASSES, F, SHAPES, SIZE

STRIDE = 8
MODEL = Path(__file__).resolve().parent.parent / "models" / "roadnet.onnx"


@dataclass
class Found:
    cls: int
    x: float
    y: float
    height: float
    score: float

    @property
    def name(self):
        return CLASSES[self.cls]

    @property
    def distance_cm(self):
        """Single-camera distance from pixel height: D = f H / h."""
        return F * SHAPES[self.name]["height_cm"] / max(self.height, 1.0)

    @property
    def side_cm(self):
        return (self.x - SIZE / 2) * self.distance_cm / F


def decode(grid, conf=.5):
    """Peaks of the 12x12 class map, best first."""
    p = 1 / (1 + np.exp(-grid[:3]))
    best, cls = p.max(0), p.argmax(0)
    out = []
    for gy, gx in zip(*np.nonzero(best >= conf)):
        s = best[gy, gx]
        if s < best[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2].max():
            continue
        lh, ox, oy = grid[3:, gy, gx]
        out.append(Found(int(cls[gy, gx]), float((gx + .5 + ox) * STRIDE), float((gy + .5 + oy) * STRIDE),
                         float(16 * np.exp(min(lh, 3.0))), float(s)))
    return sorted(out, key=lambda f: -f.score)


class Eyes:
    """96x96 grey image in; objects and road lines out."""

    def __init__(self, path=MODEL, conf=.5):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.log_severity_level = 3; o.intra_op_num_threads = 1
        self.net, self.conf = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"]), conf

    def __call__(self, img):
        x = img.astype(np.float32)[None, None] / 127.5 - 1
        grid, lines = self.net.run(None, {"image": x})
        return decode(grid[0], self.conf), bool(lines[0, 0] > 0), bool(lines[0, 1] > 0)


def nearest_in_path(found, half_width_cm=13.0):
    """Distance in metres to the closest object the car would hit, or None."""
    d = [f.distance_cm for f in found if abs(f.side_cm) < half_width_cm]
    return min(d) / 100 if d else None
