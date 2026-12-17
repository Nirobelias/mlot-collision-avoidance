"""What a 96x96 camera on a model car sees. Used to train the network and to test it in a loop.

Units are centimetres. The camera sits CAM_H above the road, tilted down by PITCH.
The browser demo draws the same shapes from shapes.json.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

SIZE = 96
F = 74.0                    # focal length in pixels, about a 66 degree lens
CAM_H = 10.0
PITCH = np.deg2rad(6.0)
HALF_ROAD = 15.0            # road lines are at x = -15 and +15
LOOK_Y = 63                 # a line counts as visible if it crosses this image row
SHAPES = json.loads(Path(__file__).with_name("shapes.json").read_text())
CLASSES = list(SHAPES)      # pedestrian, car, motorcycle
SS = 4                      # drawn at 4x and averaged down


@dataclass
class Thing:
    cls: int
    x: float                # sideways, cm
    z: float                # ahead, cm
    variant: int = 0
    shades: tuple = (40, 120, 200, 20)
    scale: float = 1.0

    @property
    def height(self):
        return SHAPES[CLASSES[self.cls]]["height_cm"] * self.scale


@dataclass
class View:
    offset: float = 0.0     # car position across the road, cm
    yaw: float = 0.0        # radians, positive to the right
    things: list = field(default_factory=list)
    road: float = 105
    sky: float = 190
    grass: float = 135
    line: float = 235


def project(x, y, z, view):
    """Road coordinates (x right, y up, z ahead) to image pixels."""
    x = x - view.offset
    c, s = np.cos(view.yaw), np.sin(view.yaw)
    x, z = c * x - s * z, s * x + c * z
    y = y - CAM_H
    cp, sp = np.cos(PITCH), np.sin(PITCH)
    y, z = cp * y + sp * z, -sp * y + cp * z
    z = np.maximum(z, 1.0)
    return SIZE / 2 + F * x / z, SIZE / 2 - F * y / z


def ground_row(z, view=None):
    return float(project(0, 0, z, view or View())[1])


def lines_visible(view):
    """Whether the left and right road lines cross row LOOK_Y inside the image."""
    out = []
    for side in (-1, 1):
        z = np.linspace(8, 120, 225)
        u, v = project(np.full_like(z, side * HALF_ROAD), np.zeros_like(z), z, view)
        out.append(bool(0 <= np.interp(LOOK_Y, v[::-1], u[::-1]) < SIZE))
    return out


def _fill(img, u, v, shade):
    pts = np.stack([u, v], 1) * SS * 16
    cv2.fillPoly(img, [np.clip(pts, -3e5, 3e5).astype(np.int32)], float(shade), cv2.LINE_AA, 4)


def draw(view, rng=None):
    """Returns the image as uint8 and, for each thing in view, (class, centre x, centre y, pixel height)."""
    n = SIZE * SS
    img = np.full((n, n), view.sky, np.uint8)
    hz = SIZE / 2 - F * np.tan(PITCH)
    img[int(max(0, hz) * SS):] = int(view.grass)
    if rng is not None:
        for _ in range(rng.integers(0, 7)):  # scenery behind the road
            x, w, h = rng.uniform(-10, 100), rng.uniform(3, 25), rng.uniform(3, 34)
            cv2.rectangle(img, (int(x * SS), int((hz - h) * SS)), (int((x + w) * SS), int((hz + rng.uniform(0, 3)) * SS)), float(rng.uniform(20, 235)), -1)
    z = np.array([7., 15, 40, 120, 600])
    strip = lambda a, b, shade: _fill(img, *[np.concatenate(p) for p in zip(project(np.full(5, a), 0 * z, z, view), [q[::-1] for q in project(np.full(5, b), 0 * z, z, view)])], shade)
    strip(-HALF_ROAD - 3, HALF_ROAD + 3, view.road)
    for s in (-1, 1):
        strip(s * HALF_ROAD - .9, s * HALF_ROAD + .9, view.line)
    labels = []
    for t in sorted(view.things, key=lambda t: -t.z):
        H = t.height
        for prim in SHAPES[CLASSES[t.cls]]["variants"][t.variant]:
            if prim[0] == "poly":
                p = np.array(prim[2])
            else:
                a = np.linspace(0, 2 * np.pi, 20)
                p = np.stack([prim[2] + prim[4] * np.cos(a), prim[3] + prim[5] * np.sin(a)], 1)
            _fill(img, *project(t.x + p[:, 0] * H, p[:, 1] * H, np.full(len(p), t.z), view), t.shades[prim[1]])
        u, v = project(np.full(2, t.x), np.array([0, H]), np.full(2, t.z), view)
        labels.append((t.cls, float(u.mean()), float(v.mean()), float(v[0] - v[1])))
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA), labels


def camera_noise(img, rng):
    x = img.astype(np.float32)
    if rng.random() < .5:
        x = cv2.GaussianBlur(x, (3, 3), float(rng.uniform(.3, 1.0)))
    if rng.random() < .3:  # shadow across the view
        a, b = np.sort(rng.uniform(0, SIZE, 2)).astype(int)
        x[:, a:b] *= rng.uniform(.6, .95)
    x = (x - 128) * rng.uniform(.55, 1.2) + 128 + rng.uniform(-40, 35)
    return (x + rng.normal(0, rng.uniform(.5, 8), x.shape)).clip(0, 255).astype(np.uint8)


def random_thing(rng, z=None):
    c = int(rng.integers(3))
    z = float(np.exp(rng.uniform(np.log(18), np.log(170)))) if z is None else z
    body = rng.uniform(30, 245)
    shades = (rng.uniform(10, 110), body, rng.uniform(130, 250), rng.uniform(5, 60))
    return Thing(c, float(rng.uniform(-13, 13)), z, int(rng.integers(len(SHAPES[CLASSES[c]]["variants"]))), shades,
                 float(rng.uniform(.97, 1.03)))


def random_view(rng):
    v = View(float(rng.normal(0, 7)), float(rng.normal(0, .12)), [], float(rng.uniform(50, 130)), float(rng.uniform(120, 245)),
             float(rng.uniform(60, 200)), float(rng.uniform(190, 255)))
    for _ in range(rng.choice([0, 1, 1, 1, 2])):
        t = random_thing(rng)
        if all(abs(t.x - o.x) > 12 or t.z < o.z * .6 for o in v.things):
            v.things.append(t)
    return v
