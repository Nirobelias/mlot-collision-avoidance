"""Algorithm 1 of the paper: keep the lane, then brake for obstacles.

One change. In the paper's pseudo-code obstacles are only checked once both road
lines are visible, so a car that has lost a line would not brake. Here braking is
checked on every frame. Set paper_order=True for the original order.

firmware/include/controller.h is the same logic in C++; tests compare the two.
"""
from dataclasses import dataclass
from enum import IntEnum

from .physics import safe_distance


class Steer(IntEnum):
    LEFT = -1
    STRAIGHT = 0
    RIGHT = 1


@dataclass
class Command:
    steer: Steer
    brake: bool
    takeover: bool  # True while the system, not the driver, is in control


@dataclass
class Controller:
    headway_s: float = 3.0      # t in eq. 1
    fixed_gap_m: float = 0.0    # > 0 replaces eq. 1, as in the paper's 50 cm trial
    release: float = 1.1        # let go only when the gap is 10% larger, so the brake does not chatter
    paper_order: bool = False
    braking: bool = False

    def safe_gap(self, v):
        return self.fixed_gap_m if self.fixed_gap_m > 0 else safe_distance(v, self.headway_s)

    def step(self, left, right, distance_m, v):
        """left/right: road lines seen. distance_m: nearest obstacle ahead, or None. v: own speed, m/s."""
        steer = Steer.STRAIGHT
        if right and not left:
            steer = Steer.LEFT
        elif left and not right:
            steer = Steer.RIGHT
        if not self.paper_order or (left and right):
            gap = self.safe_gap(v) * (self.release if self.braking else 1.0)
            self.braking = distance_m is not None and distance_m < gap
        else:
            self.braking = False
        return Command(steer, self.braking, self.braking or steer != Steer.STRAIGHT)
