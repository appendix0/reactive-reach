"""Independent feasibility witness for a static scene (BLUEPRINT 7).

A joint-space RRT-Connect finds a path that keeps the sphere model at least the QP's
safety margin from every obstacle, then the path is replayed through the simulator
with direct joint-velocity commands. A scene has a witness only if that replay
reaches the target, holds it, and never touches an obstacle, inside the episode limit.
None of this uses the field, the QP or a learned policy.
"""
from dataclasses import replace

import numpy as np

from control.dls import dls
from control.kinematics import NV
from .config import HOME_Q, QD_MAX, Config
from .reach_env import ReachEnv


def clearance(kin, q, obstacles) -> float:
    kin.update(q)
    pts = kin.sphere_points()
    return min((np.linalg.norm(pts - np.asarray(o["pos"]), axis=1) - kin.sphere_radius - o["radius"]).min()
               for o in obstacles) if obstacles else np.inf


class Planner:
    def __init__(self, env: ReachEnv, obstacles, buffer=0.005, step=0.15, resolution=0.03):
        self.kin, self.obstacles = env.kin, obstacles
        self.lo = env.q_lo + env.cfg.joint_margin
        self.hi = env.q_hi - env.cfg.joint_margin
        self.min_clear = env.cfg.margin + buffer
        self.step, self.res = step, resolution

    def free(self, q) -> bool:
        return bool(np.all(q >= self.lo) and np.all(q <= self.hi)
                    and clearance(self.kin, q, self.obstacles) >= self.min_clear)

    def edge_free(self, a, b) -> bool:
        n = max(int(np.ceil(np.abs(b - a).max() / self.res)), 1)
        return all(self.free(a + (b - a) * i / n) for i in range(1, n + 1))

    def goal_config(self, target, rng, tries=60):
        """Collision-free joint configuration with the end effector on the target."""
        for _ in range(tries):
            q = np.clip(np.array(HOME_Q) + rng.uniform(-0.8, 0.8, NV), self.lo, self.hi)
            for _ in range(200):
                self.kin.update(q)
                err = target - self.kin.ee_pos()
                if np.linalg.norm(err) < 0.002:
                    break
                q = np.clip(q + dls(self.kin.ee_jac(), err, 1e-3), self.lo, self.hi)
            self.kin.update(q)
            if np.linalg.norm(target - self.kin.ee_pos()) < 0.005 and self.free(q):
                return q
        return None

    def _extend(self, tree, parents, q_to):
        i = int(np.argmin([np.abs(q - q_to).max() for q in tree]))
        d = q_to - tree[i]
        dist = np.abs(d).max()
        q_new = q_to if dist <= self.step else tree[i] + d * (self.step / dist)
        if not self.edge_free(tree[i], q_new):
            return None
        tree.append(q_new)
        parents.append(i)
        return len(tree) - 1

    def plan(self, q_start, q_goal, rng, max_iters=4000):
        ta, pa, tb, pb = [q_start], [-1], [q_goal], [-1]
        for it in range(max_iters):
            q_rand = rng.uniform(self.lo, self.hi)
            ia = self._extend(ta, pa, q_rand)
            if ia is not None:
                ib = self._extend(tb, pb, ta[ia])
                while ib is not None and np.abs(tb[ib] - ta[ia]).max() > 1e-9:
                    ib = self._extend(tb, pb, ta[ia])
                if ib is not None:
                    path_a, path_b = [], []
                    while ia != -1:
                        path_a.append(ta[ia])
                        ia = pa[ia]
                    while ib != -1:
                        path_b.append(tb[ib])
                        ib = pb[ib]
                    path = path_a[::-1] + path_b[1:]
                    if not np.allclose(path[0], q_start):
                        path = path[::-1]
                    return self.shortcut(path, rng), it + 1
            ta, pa, tb, pb = tb, pb, ta, pa
        return None, max_iters

    def shortcut(self, path, rng, tries=150):
        path = list(path)
        for _ in range(tries):
            if len(path) < 3:
                break
            i, j = sorted(rng.choice(len(path), 2, replace=False))
            if j - i > 1 and self.edge_free(path[i], path[j]):
                path = path[:i + 1] + path[j:]
        return path


def replay(scene, path, cfg: Config, speed_fraction=0.5):
    """Drive the path through the simulator with joint-velocity commands; return episode stats."""
    env = ReachEnv("e2e", replace(cfg, policy_repeat=1))
    env.reset(seed=0, options={"scene": scene})
    step_max = speed_fraction * QD_MAX * cfg.ctrl_dt
    waypoints = []
    for a, b in zip(path[:-1], path[1:]):
        n = max(int(np.ceil((np.abs(b - a) / step_max).max())), 1)
        waypoints += [a + (b - a) * k / n for k in range(1, n + 1)]
    info, done, k = {}, False, 0
    while not done:
        wp = waypoints[min(k, len(waypoints) - 1)]
        qd = (wp - env.q_target) / cfg.ctrl_dt
        _, _, term, trunc, info = env.step(np.clip(qd / (cfg.e2e_scale * QD_MAX), -1, 1))
        done, k = term or trunc, k + 1
    return info["episode_stats"], len(waypoints) * cfg.ctrl_dt


def find_witness(scene, cfg: Config, rng, env=None) -> dict:
    """Returns a record with status 'witness' | 'no_goal' | 'timeout' | 'replay_failed'."""
    env = env or ReachEnv("e2e", cfg)
    planner = Planner(env, scene["obstacles"])
    q0 = np.asarray(scene["q0"], float)
    if not planner.free(q0):
        return dict(status="start_in_collision")
    q_goal = planner.goal_config(np.asarray(scene["target"], float), rng)
    if q_goal is None:
        return dict(status="no_goal")
    path, iters = planner.plan(q0, q_goal, rng)
    if path is None:
        return dict(status="timeout", rrt_iters=iters)
    stats, duration = replay(scene, path, cfg)
    return dict(status="witness" if stats["success"] else "replay_failed", rrt_iters=iters,
                waypoints=len(path), path_duration_s=duration, replay_steps=stats["steps"],
                replay_contact_substeps=stats["contact_substeps"], replay_final_dist=stats["final_dist"],
                path=[np.asarray(p).tolist() for p in path])
