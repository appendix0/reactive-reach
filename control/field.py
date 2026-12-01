"""Field-QP upper layer: a hand-designed, straight-line task-space velocity field (no learning).

Not the path-optimised field of Lee et al. 2025; closest to that paper's linear baseline.

A speed-profiled attractor toward the target plus target-velocity feed-forward.
It has no repulsive term: obstacle avoidance belongs to the QP layer, exactly as
for the learned TS-QP arm.
"""
import numpy as np


def field_velocity(p_ee, p_target, v_target, speed, slow_radius, v_max, feedforward=True):
    err = p_target - p_ee
    e = np.linalg.norm(err)
    if e < 1e-9:
        v = np.zeros(3)
    else:
        mag = speed if e > slow_radius else speed * (1.0 - (1.0 - e / slow_radius) ** 2)
        v = mag * err / e
    if feedforward:
        v = v + v_target
    n = np.linalg.norm(v)
    return v if n <= v_max else v * (v_max / n)
