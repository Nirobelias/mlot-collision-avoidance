"""The whole loop: the car moves, the camera sees, the network answers late, the brakes work."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .controller import Controller
from .detect import nearest_in_path
from .physics import MU_WET, deceleration
from .scene import Thing, View, camera_noise, draw


@dataclass
class Result:
    stopped: bool
    hit: bool
    gap_cm: float            # space left in front of the car
    brake_at_cm: float       # true distance when the brakes came on
    trace: list


def drive(eyes, v=.4, cls=0, start_cm=170.0, latency_s=.797, frame_s=.1, mu=MU_WET, controller=None, seed=0,
          obstacle_speed=0.0, offset=0.0, seconds=20.0, keep_frames=False):
    """One run towards one obstacle. `latency_s` is camera-to-brake delay; the paper measured 797 ms."""
    rng = np.random.default_rng(seed)
    con = controller or Controller(fixed_gap_m=.5)
    shades = (float(rng.uniform(15, 100)), float(rng.uniform(40, 240)), float(rng.uniform(140, 245)), 25.0)
    thing = Thing(cls, float(rng.uniform(-3, 3)), start_cm, int(rng.integers(2)), shades)
    look = dict(road=float(rng.uniform(60, 125)), sky=float(rng.uniform(150, 235)), grass=float(rng.uniform(100, 190)))
    speed, x, t, dt = v, offset, 0.0, .01
    waiting, brake, steer, brake_at, trace = deque(), False, 0, float("nan"), []
    next_frame, a = 0.0, deceleration(mu)
    while t < seconds:
        if t >= next_frame:
            next_frame += frame_s
            img = camera_noise(draw(View(x, 0.0, [thing] if thing.z > 4 else [], **look), None)[0], rng)
            found, left, right = eyes(img)
            waiting.append((t + latency_s, left, right, nearest_in_path(found)))
            trace.append(dict(t=t, z=thing.z, v=speed, seen=nearest_in_path(found), brake=brake, x=x, **({"img": img} if keep_frames else {})))
        while waiting and waiting[0][0] <= t:
            _, left, right, d = waiting.popleft()
            cmd = con.step(left, right, d, v)
            if cmd.brake and not brake and np.isnan(brake_at):
                brake_at = thing.z
            brake, steer = cmd.brake, int(cmd.steer)
        speed = max(0.0, speed - a * dt) if brake else min(v, speed + a * .25 * dt)
        x += steer * .25 * speed * 100 * dt
        thing.z += (obstacle_speed - speed) * 100 * dt
        t += dt
        if thing.z <= 0:
            return Result(False, True, 0.0, brake_at, trace)
        if speed == 0 and brake and obstacle_speed == 0:
            return Result(True, False, thing.z, brake_at, trace)
    return Result(False, False, thing.z, brake_at, trace)
