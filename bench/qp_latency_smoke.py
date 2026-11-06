"""Smoke: per-step joint-space QP latency on the Menagerie Panda (paper 2605.03363 form).
min ||J v - v_des||^2 + lam ||v||^2
s.t. qmin <= q + v H <= qmax, |v| <= vmax, d_k + (dd_k/dq) v H >= eps  (sphere obstacles x link points)
"""
import sys, time, numpy as np, mujoco, qpsolvers
m = mujoco.MjModel.from_xml_path("third_party/menagerie/franka_emika_panda/panda_nohand.xml")
d = mujoco.MjData(m); nv = 7
q0 = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785]); d.qpos[:nv] = q0
mujoco.mj_forward(m, d)
ee = m.nbody - 1
links = list(range(2, m.nbody))           # link points = body origins
obst = [(np.array([0.5, 0.1, 0.4]), 0.08), (np.array([0.4, -0.2, 0.6]), 0.06)]
H, eps, lam = 0.05, 0.05, 1e-3
qmin, qmax = m.jnt_range[:nv, 0], m.jnt_range[:nv, 1]; vmax = np.full(nv, 2.0)
jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
def build(v_des):
    mujoco.mj_jacBody(m, d, jp, jr, ee); J = jp[:, :nv]
    P = 2 * (J.T @ J + lam * np.eye(nv)); c = -2 * J.T @ v_des
    G, h = [], []
    for b in links:
        mujoco.mj_jacBody(m, d, jp, jr, b); Jb = jp[:, :nv].copy(); p = d.xpos[b]
        for o, r in obst:
            n = p - o; dist = np.linalg.norm(n) - r; n /= np.linalg.norm(n)
            G.append(-(n @ Jb) * H); h.append(dist - eps)
    G = np.vstack(G + [np.eye(nv) * H, -np.eye(nv) * H])
    q = d.qpos[:nv]; h = np.concatenate([h, qmax - q, q - qmin])
    return P, c, G, h, -vmax, vmax
rng = np.random.default_rng(0); N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
probs = []
for _ in range(N):
    d.qpos[:nv] = q0 + rng.normal(0, 0.2, nv); mujoco.mj_forward(m, d)
    probs.append(build(rng.normal(0, 0.3, 3)))
tb = []
for _ in range(500):
    t = time.perf_counter(); build(np.zeros(3)); tb.append(time.perf_counter() - t)
print(f"build (jacobians+assembly): p50 {np.median(tb)*1e6:.0f}us p99 {np.percentile(tb,99)*1e6:.0f}us  rows={len(probs[0][3])}")
for s in ["daqp", "quadprog", "proxqp", "osqp"]:
    ts, fail = [], 0
    for P, c, G, h, lb, ub in probs:
        t = time.perf_counter(); x = qpsolvers.solve_qp(P, c, G, h, lb=lb, ub=ub, solver=s); ts.append(time.perf_counter() - t)
        fail += x is None
    ts = np.array(ts) * 1e6
    print(f"{s:9s} p50 {np.median(ts):7.0f}us  p99 {np.percentile(ts,99):7.0f}us  max {ts.max():7.0f}us  fail {fail}/{N}")
