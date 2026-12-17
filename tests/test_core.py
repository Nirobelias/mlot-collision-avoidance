import subprocess
from pathlib import Path

import numpy as np
import pytest

from mlot.controller import Controller, Steer
from mlot.detect import Eyes, nearest_in_path
from mlot.physics import MU_DRY, MU_WET, braking_distance, fit_distance, paper_distance_cm, safe_distance, stopping_time
from mlot.scene import CLASSES, Thing, View, camera_noise, draw, lines_visible, random_view
from mlot.simulate import drive

ROOT = Path(__file__).resolve().parent.parent


# The computed columns of Table 2 in the paper (deceleration 3.919 m/s^2)
@pytest.mark.parametrize("v,time,dist", [(.6, .1531, .046), (.5, .128, .0321), (.4, .102, .021), (.3, .077, .012)])
def test_table_2(v, time, dist):
    assert braking_distance(v, MU_WET) == pytest.approx(dist, abs=.0007)
    assert stopping_time(v, MU_WET) == pytest.approx(time, abs=.0007)


def test_equations():
    assert safe_distance(.6) == pytest.approx(1.8)
    assert paper_distance_cm(0) == 116.67
    assert braking_distance(1, MU_DRY) < braking_distance(1, MU_WET)


def test_fit_distance_recovers_known_values():
    h = [20, 30, 45, 60]
    (a, b), _ = fit_distance(h, [paper_distance_cm(x) for x in h])
    assert (a, b) == pytest.approx((-1.1333, 116.67), rel=1e-6)
    assert fit_distance(h, [1200 / x for x in h])[1] == pytest.approx(1200)


def test_lane_keeping():
    c = Controller()
    assert c.step(True, True, None, .5).steer == Steer.STRAIGHT
    assert c.step(False, True, None, .5).steer == Steer.LEFT
    assert c.step(True, False, None, .5).steer == Steer.RIGHT


def test_braking_and_handing_back():
    c = Controller(fixed_gap_m=.5)
    assert not c.step(True, True, .6, .5).brake
    assert c.step(True, True, .49, .5).brake
    assert c.step(True, True, .52, .5).brake          # inside the release margin
    assert not c.step(True, True, .56, .5).takeover   # clear again, driver has control


def test_brakes_without_road_lines_unless_paper_order():
    assert Controller(fixed_gap_m=.5).step(False, False, .2, .5).brake
    assert not Controller(fixed_gap_m=.5, paper_order=True).step(False, False, .2, .5).brake


def test_drawn_height_matches_pinhole():
    for c in range(3):
        t = Thing(c, 0, 60)
        _, [(cls, x, y, h)] = draw(View(things=[t]))
        assert cls == c and x == pytest.approx(48, abs=.5)
        assert 74 * t.height / h == pytest.approx(60, rel=.05)


def test_lines_leave_the_picture():
    assert lines_visible(View()) == [True, True]
    assert lines_visible(View(offset=12)) == [True, False] or lines_visible(View(offset=12)) == [False, True]


@pytest.fixture(scope="module")
def eyes():
    return Eyes()


def test_network_sees_each_class(eyes):
    rng = np.random.default_rng(0)
    right = 0
    for i in range(60):
        t = Thing(i % 3, 0, float(rng.uniform(30, 80)), i % 2)
        found, left, rt = eyes(camera_noise(draw(View(things=[t]))[0], rng))
        right += bool(found) and found[0].name == CLASSES[t.cls] and abs(found[0].distance_cm - t.z) < .25 * t.z
    assert right >= 54


def test_stops_with_a_short_delay(eyes):
    for c in range(3):
        r = drive(eyes, v=.4, cls=c, latency_s=.2, seed=c)
        assert r.stopped and 20 < r.gap_cm < 60


def test_does_not_brake_on_an_empty_road(eyes):
    rng = np.random.default_rng(1)
    seen = [nearest_in_path(eyes(camera_noise(draw(View())[0], rng))[0]) for _ in range(50)]
    assert all(d is None or d > .5 for d in seen)


def test_firmware_matches_python(eyes, tmp_path):
    """Compile the ESP32 network and controller for this computer and compare every output."""
    exe = tmp_path / "host"
    subprocess.run(["g++", "-O2", "-o", exe, ROOT / "firmware" / "host_check.cpp"], check=True)
    rng = np.random.default_rng(5)
    imgs = [camera_noise(draw(random_view(rng), rng)[0], rng) for _ in range(40)]
    out = subprocess.run([exe], input=b"".join(i.tobytes() for i in imgs), capture_output=True, check=True).stdout.decode()
    con = Controller(fixed_gap_m=.5)
    for img, line in zip(imgs, out.strip().splitlines()):
        got = np.array(line.split(), float)
        x = img.astype(np.float32)[None, None] / 127.5 - 1
        grid, lines = eyes.net.run(None, {"image": x})
        assert np.abs(got[:864] - grid.ravel()).max() < 5e-3
        assert np.abs(got[864:866] - lines.ravel()).max() < 5e-3
        found, left, right = eyes(img)
        d = nearest_in_path(found)
        cmd = con.step(left, right, d, .3)
        assert got[866] == pytest.approx(-1 if d is None else d, abs=1e-3)
        assert got[867:].astype(int).tolist() == [int(cmd.steer), int(cmd.brake), int(cmd.takeover)]
