"""Draws docs/camera.png: four generated camera views with the network's estimates."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlot.detect import Eyes  # noqa: E402
from mlot.scene import SHAPES, camera_noise, draw, random_thing, random_view  # noqa: E402

rng, eyes, row, k = np.random.default_rng(77), Eyes(), [], 4
for cls, z, x in [(0, 45, -4), (1, 70, 3), (2, 38, 5), (1, 42, -5)]:
    view = random_view(rng)
    view.offset, view.yaw = float(rng.normal(0, 3)), 0
    t = random_thing(rng, z)
    t.cls, t.x, t.variant, view.things = cls, x, 0, [t]
    img = camera_noise(draw(view, rng)[0], rng)
    big = cv2.cvtColor(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    for b in eyes(img)[0]:
        w = b.height * SHAPES[b.name]["width"] / 2 + 1
        p, q = (int((b.x - w) * k), int((b.y - b.height / 2) * k)), (int((b.x + w) * k), int((b.y + b.height / 2) * k))
        cv2.rectangle(big, p, q, (26, 198, 255), 2)
        text = f"{b.name} {b.distance_cm:.0f} cm (true {z})"
        cv2.rectangle(big, (6, 6), (12 + 9 * len(text), 32), (26, 198, 255), -1)
        cv2.putText(big, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
    row += [big, np.full((96 * k, 8, 3), 255, np.uint8)]
cv2.imwrite(str(Path(__file__).with_name("camera.png")), np.hstack(row[:-1]))
