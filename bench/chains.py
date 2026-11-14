"""Scaling of the QP constraint layer with DoF and with collision rows (BLUEPRINT 8, tier 2).

Synthetic serial chains stand in for higher-DoF robots. The timed path is exactly the
one used on the Panda: kinematics -> QP build (control/qp.py, Python) -> QP solve.
Two one-factor sweeps by default; --grid adds the full DoF x rows grid.

    taskset -c 3 python bench/chains.py --out bench/results/scaling_<host>_<date>
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import provenance, write_json  # noqa: E402
from control.qp import QPLayer  # noqa: E402
from envs.config import Config  # noqa: E402

AXES = ["0 0 1", "0 1 0", "1 0 0"]


def chain_xml(dof: int, reach: float = 1.2) -> str:
    seg = reach / dof
    body, close = "", ""
    for i in range(dof):
        body += (f'<body name="b{i}" pos="{0 if i == 0 else seg} 0 0">'
                 f'<joint name="j{i}" type="hinge" axis="{AXES[i % 3]}" range="-3.1 3.1"/>'
                 f'<geom type="capsule" fromto="0 0 0 {seg} 0 0" size="0.03" contype="0" conaffinity="0"/>')
        close += "</body>"
    body += f'<site name="ee" pos="{seg} 0 0"/>'
    return f'<mujoco><worldbody>{body}{close}</worldbody></mujoco>'


class ChainKinematics:
    """Same interface as control.kinematics.Kinematics, for an N-DoF chain with `rows` points."""

    def __init__(self, dof: int, rows: int, reach: float = 1.2):
        self.model = mujoco.MjModel.from_xml_string(chain_xml(dof, reach))
        self.data = mujoco.MjData(self.model)
        self.nv, self.site = dof, self.model.site("ee").id
        frac = (np.arange(rows) + 0.5) / rows * dof            # points spread along the chain
        self.sphere_body = np.minimum(frac.astype(int), dof - 1) + 1
        self.sphere_local = np.zeros((rows, 3))
        self.sphere_local[:, 0] = (frac % 1.0) * reach / dof
        self.sphere_radius = np.full(rows, 0.05)
        self.n_spheres = rows
        self._jp = np.zeros((3, dof))

    def update(self, q):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def ee_jac(self):
        mujoco.mj_jacSite(self.model, self.data, self._jp, None, self.site)
        return self._jp.copy()

    def sphere_points(self):
        rot = self.data.xmat[self.sphere_body].reshape(-1, 3, 3)
        return self.data.xpos[self.sphere_body] + np.einsum("nij,nj->ni", rot, self.sphere_local)

    def point_jac(self, point, body):
        mujoco.mj_jac(self.model, self.data, self._jp, None, point, body)
        return self._jp.copy()


def time_cell(dof, rows, solver, samples, cfg, seed=0):
    rng = np.random.default_rng(seed)
    kin = ChainKinematics(dof, rows)
    qp = QPLayer(kin, np.full(dof, -3.1), np.full(dof, 3.1), np.full(dof, 2.0), cfg.dls_lambda,
                 cfg.horizon, cfg.margin, cfg.joint_margin, cfg.slack_w_quad, cfg.slack_w_lin, solver)
    t_kin, t_build, t_solve, fails, active = [], [], [], 0, []
    for i in range(samples + 20):
        q = rng.uniform(-1, 1, dof) * 2.0 / np.sqrt(dof)
        v = rng.uniform(-0.3, 0.3, 3)
        kin.update(q)
        k = rng.integers(rows)
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        centre = kin.sphere_points()[k] + u * (0.05 + 0.06 + rng.uniform(0.0, 0.15))
        obstacle = [(centre, rng.uniform(0, 0.1) * u, 0.06)]
        t0 = time.perf_counter()
        kin.update(q)
        jac = kin.ee_jac()
        t1 = time.perf_counter()
        res = qp.solve(q, jac, v, obstacle)
        if i < 20:                                   # warm-up, not recorded
            continue
        t_kin.append(t1 - t0)
        t_build.append(res.t_build)
        t_solve.append(res.t_solve)
        fails += res.failed
        active.append(res.min_dist < cfg.margin + cfg.horizon * 0.5)
    us = lambda a, p: float(np.percentile(np.asarray(a) * 1e6, p))
    total = np.asarray(t_kin) + np.asarray(t_build) + np.asarray(t_solve)
    return dict(dof=dof, rows=rows, solver=solver, samples=samples, fails=fails,
                near_obstacle_frac=float(np.mean(active)),
                kin_p50=us(t_kin, 50), build_p50=us(t_build, 50), build_p99=us(t_build, 99),
                solve_p50=us(t_solve, 50), solve_p99=us(t_solve, 99), solve_max=us(t_solve, 100),
                total_p50=us(total, 50), total_p99=us(total, 99), total_max=us(total, 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--solvers", default="daqp,quadprog,osqp")
    ap.add_argument("--dofs", default="7,14,28")
    ap.add_argument("--rows", default="10,50,150,300")
    ap.add_argument("--fixed-rows", type=int, default=50)
    ap.add_argument("--fixed-dof", type=int, default=7)
    ap.add_argument("--grid", action="store_true")
    args = ap.parse_args()
    cfg = Config()
    dofs, rows = [int(x) for x in args.dofs.split(",")], [int(x) for x in args.rows.split(",")]
    cells = {(d, args.fixed_rows) for d in dofs} | {(args.fixed_dof, r) for r in rows}
    if args.grid:
        cells |= {(d, r) for d in dofs for r in rows}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for dof, r in sorted(cells):
        for solver in args.solvers.split(","):
            res = time_cell(dof, r, solver, args.samples, cfg)
            results.append(res)
            print(f"dof {dof:3d} rows {r:4d} {solver:9s} build p50 {res['build_p50']:8.0f}us  "
                  f"solve p50 {res['solve_p50']:8.0f} p99 {res['solve_p99']:8.0f}  "
                  f"total p99 {res['total_p99']:8.0f}us  fails {res['fails']}", flush=True)
    with open(out / "scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    write_json(out / "meta.json", provenance(cfg, sweep=dict(dofs=dofs, rows=rows, grid=args.grid,
                                                             fixed_rows=args.fixed_rows,
                                                             fixed_dof=args.fixed_dof)))


if __name__ == "__main__":
    main()
