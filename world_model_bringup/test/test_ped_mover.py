"""The irregular pedestrian walk: repeatable, inside the corridor, and irregular."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gz_ped_mover import WANDER_X, irregular_walk  # noqa: E402


def test_irregular_walk():
    stops = backs = crossings = 0
    for seed in range(1, 21):
        ped = {"x": 5.0, "y0": -3.0 if seed % 2 else 3.0, "speed": 0.7}
        walk = irregular_walk(random.Random(seed), ped, 120.0)
        assert walk == irregular_walk(random.Random(seed), ped, 120.0)
        assert walk[-1][0] >= 120.0
        t, x, y, last, wall = 0.0, 0.0, ped["y0"], 0.0, ped["y0"]
        for end, vx, vy in walk:
            assert end > t
            x, y = x + vx * (end - t), y + vy * (end - t)
            t = end
            assert abs(x) <= WANDER_X + 1e-9 and abs(y) <= 3.1
            assert (vx * vx + vy * vy) ** 0.5 <= 0.7 * 1.6 + 1e-9
            stops += vx == vy == 0.0
            backs += vy * last < 0 and abs(y) < 2.0
            last = vy or last
            if abs(y) > 2.95 and y * wall < 0:
                crossings, wall = crossings + 1, y
    assert stops > 100 and backs > 20 and crossings > 40
