"""Joint-space QP constraint layer, shared by TS-QP and Field-QP.

    min over (qd, s)   ||J qd - v||^2 + lam ||qd||^2 + w2 s^2 + w1 s
    s.t.  d_k + H n_k^T (J_k qd - v_obs) >= eps - s     every robot sphere x present obstacle
          lo <= qd <= hi     velocity limits intersected with the joint-limit rows
                             q_min + delta <= q + qd H <= q_max - delta
          s >= 0

n_k points from the obstacle to the robot sphere, so the row bounds the predicted
relative approach over the horizon H, including the obstacle's own motion. The
single slack s keeps the problem feasible; s above tolerance is reported, never hidden.
With no active constraint the solution equals damped least squares (control/dls.py).
"""
import time
from dataclasses import dataclass

import numpy as np
import qpsolvers



@dataclass
class QPResult:
    qd: np.ndarray
    slack: float
    failed: bool
    rows: int
    t_build: float
    t_solve: float
    min_dist: float


class QPLayer:
    def __init__(self, kin, q_lo, q_hi, qd_max, lam, horizon, margin,
                 joint_margin, slack_w_quad, slack_w_lin, solver="daqp",
                 use_obstacle_velocity=True):
        self.kin = kin
        self.q_lo, self.q_hi, self.qd_max = np.asarray(q_lo), np.asarray(q_hi), np.asarray(qd_max)
        self.lam, self.H, self.eps, self.delta = lam, horizon, margin, joint_margin
        self.w2, self.w1 = slack_w_quad, slack_w_lin
        self.solver = solver
        self.use_obstacle_velocity = use_obstacle_velocity

    def build(self, q, jac, v, obstacles):
        """obstacles: iterable of (centre, velocity, radius). kin.update(q) must be current."""
        NV = jac.shape[1]
        n = NV + 1
        P = np.zeros((n, n))
        P[:NV, :NV] = 2.0 * (jac.T @ jac + self.lam * np.eye(NV))
        P[NV, NV] = 2.0 * self.w2
        c = np.zeros(n)
        c[:NV] = -2.0 * jac.T @ v
        c[NV] = self.w1

        lo = np.maximum(-self.qd_max, (self.q_lo + self.delta - q) / self.H)
        hi = np.minimum(self.qd_max, (self.q_hi - self.delta - q) / self.H)
        lb = np.append(np.minimum(lo, hi), 0.0)
        ub = np.append(np.maximum(lo, hi), np.inf)

        G, h, min_dist = [], [], np.inf
        pts = self.kin.sphere_points()
        for centre, vel, radius in obstacles:
            diff = pts - centre
            norm = np.linalg.norm(diff, axis=1)
            dist = norm - self.kin.sphere_radius - radius
            min_dist = min(min_dist, dist.min())
            normal = diff / np.maximum(norm, 1e-9)[:, None]
            v_obs = vel if self.use_obstacle_velocity else np.zeros(3)
            for k in range(self.kin.n_spheres):
                jk = self.kin.point_jac(pts[k], self.kin.sphere_body[k])
                row = np.empty(n)
                row[:NV] = -self.H * (normal[k] @ jk)
                row[NV] = -1.0
                G.append(row)
                h.append(dist[k] - self.eps - self.H * (normal[k] @ v_obs))
        G = np.array(G) if G else None
        h = np.array(h) if h else None
        return P, c, G, h, lb, ub, min_dist

    def solve(self, q, jac, v, obstacles) -> QPResult:
        t0 = time.perf_counter()
        P, c, G, h, lb, ub, min_dist = self.build(q, jac, v, obstacles)
        t1 = time.perf_counter()
        x = qpsolvers.solve_qp(P, c, G, h, lb=lb, ub=ub, solver=self.solver)
        t2 = time.perf_counter()
        rows = 0 if G is None else len(h)
        NV = jac.shape[1]
        if x is None:
            return QPResult(np.zeros(NV), 0.0, True, rows, t1 - t0, t2 - t1, min_dist)
        return QPResult(x[:NV], float(max(x[NV], 0.0)), False, rows, t1 - t0, t2 - t1, min_dist)
