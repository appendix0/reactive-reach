"""Checks on the constraint layer that the comparison depends on (BLUEPRINT 4, 5)."""
import mujoco
import numpy as np
import pytest

from control.dls import dls
from control.field import field_velocity
from control.kinematics import NV
from envs.config import HOME_Q, QD_MAX, Config
from envs.reach_env import ReachEnv

CFG = Config()


@pytest.fixture(scope="module")
def env():
    e = ReachEnv("ts_qp")
    e.reset(seed=0)
    return e


def random_q(env, rng):
    return np.array(HOME_Q) + rng.uniform(-0.3, 0.3, NV)


def test_dls_equals_qp_when_no_constraint_is_active(env):
    """TS-DLS and TS-QP must be the same controller away from every constraint."""
    rng, checked = np.random.default_rng(0), 0
    for _ in range(200):
        q = random_q(env, rng)
        env.kin.update(q)
        jac = env.kin.ee_jac()
        v = rng.uniform(-0.2, 0.2, 3)
        qd_dls = dls(jac, v, CFG.dls_lambda)
        P, c, G, h, lb, ub, _ = env.qp.build(q, jac, v, [])
        if np.any(qd_dls <= lb[:NV] + 1e-6) or np.any(qd_dls >= ub[:NV] - 1e-6):
            continue                                   # a bound is active: not this test
        res = env.qp.solve(q, jac, v, [])
        assert not res.failed and res.slack == pytest.approx(0, abs=1e-9)
        np.testing.assert_allclose(res.qd, qd_dls, atol=1e-6)
        checked += 1
    assert checked > 150


def test_dls_equals_qp_with_distant_obstacles(env):
    rng = np.random.default_rng(1)
    far = [(np.array([2.0, 2.0, 2.0]), np.zeros(3), 0.05), (np.array([-2.0, 1.0, 1.0]), np.zeros(3), 0.08)]
    for _ in range(50):
        q = random_q(env, rng)
        env.kin.update(q)
        jac, v = env.kin.ee_jac(), rng.uniform(-0.1, 0.1, 3)
        res = env.qp.solve(q, jac, v, far)
        assert res.rows == 2 * env.kin.n_spheres
        np.testing.assert_allclose(res.qd, dls(jac, v, CFG.dls_lambda), atol=1e-6)


def test_distance_gradient_matches_finite_differences(env):
    """The collision row uses n^T J_k as d(distance)/dq; check it numerically."""
    rng, eps = np.random.default_rng(2), 1e-6
    for _ in range(20):
        q = random_q(env, rng)
        centre = rng.uniform([0.2, -0.4, 0.1], [0.7, 0.4, 0.8])
        env.kin.update(q)
        pts = env.kin.sphere_points()
        for k in rng.choice(env.kin.n_spheres, 4, replace=False):
            n = (pts[k] - centre) / np.linalg.norm(pts[k] - centre)
            analytic = n @ env.kin.point_jac(pts[k], env.kin.sphere_body[k])
            numeric = np.zeros(NV)
            for j in range(NV):
                dq = np.zeros(NV)
                dq[j] = eps
                env.kin.update(q + dq)
                d_plus = np.linalg.norm(env.kin.sphere_points()[k] - centre)
                env.kin.update(q - dq)
                d_minus = np.linalg.norm(env.kin.sphere_points()[k] - centre)
                numeric[j] = (d_plus - d_minus) / (2 * eps)
            env.kin.update(q)
            np.testing.assert_allclose(analytic, numeric, atol=1e-5)


def test_approaching_sphere_needs_the_relative_velocity_row(env):
    """A sphere closing on a still arm: the static row is satisfied by standing still,
    the relative-motion row is not and makes the arm retreat."""
    q = np.array(HOME_Q)
    env.kin.update(q)
    jac, pts = env.kin.ee_jac(), env.kin.sphere_points()
    k = env.kin.n_spheres - 1                               # a wrist sphere
    direction = np.array([1.0, 0.0, 0.0])
    radius, gap, speed = 0.05, 0.05, 0.4                    # gap > margin, gap - H*speed < margin
    centre = pts[k] + direction * (env.kin.sphere_radius[k] + radius + gap)
    obstacle = [(centre, -direction * speed, radius)]
    normal = -direction                                     # obstacle -> robot sphere
    jk = env.kin.point_jac(pts[k], env.kin.sphere_body[k])

    assert gap > CFG.margin and gap - CFG.horizon * speed < CFG.margin
    env.qp.use_obstacle_velocity = False
    static = env.qp.solve(q, jac, np.zeros(3), obstacle)
    env.qp.use_obstacle_velocity = True
    moving = env.qp.solve(q, jac, np.zeros(3), obstacle)

    np.testing.assert_allclose(static.qd, 0, atol=1e-7)     # static row sees no danger
    assert not moving.failed
    retreat = normal @ jk @ moving.qd                       # robot sphere speed away from obstacle
    assert retreat > 0.05
    predicted_gap = gap + CFG.horizon * (retreat - speed)
    assert predicted_gap >= CFG.margin - moving.slack - 1e-6


def test_qp_stays_feasible_and_reports_slack_inside_an_obstacle(env):
    q = np.array(HOME_Q)
    env.kin.update(q)
    centre = env.kin.sphere_points()[-1]                    # obstacle centred on a robot sphere
    res = env.qp.solve(q, env.kin.ee_jac(), np.zeros(3), [(centre, np.zeros(3), 0.06)])
    assert not res.failed
    assert res.slack > CFG.slack_tol
    assert np.all(np.abs(res.qd) <= QD_MAX + 1e-9)


def test_qp_respects_joint_limit_rows(env):
    rng = np.random.default_rng(3)
    q = np.array(HOME_Q)
    q[3] = env.q_hi[3] - CFG.joint_margin - 0.001           # 1 mrad from the padded limit
    env.kin.update(q)
    for _ in range(20):
        res = env.qp.solve(q, env.kin.ee_jac(), rng.uniform(-0.5, 0.5, 3), [])
        assert q[3] + res.qd[3] * CFG.horizon <= env.q_hi[3] - CFG.joint_margin + 1e-7


def test_sphere_model_is_conservative_against_simulator_geometry(env):
    """Sphere-model clearance must not exceed the mesh clearance MuJoCo collides with."""
    m, rng, worst = env.model, np.random.default_rng(4), np.inf
    data = mujoco.MjData(m)
    mesh_geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] in env.robot_bodies
                  and m.body(m.geom_bodyid[g]).name != "link0"]
    og = env.obs_geom[0]
    for _ in range(2000):
        q = random_q(env, rng)
        centre, radius = rng.uniform([0.15, -0.5, 0.05], [0.8, 0.5, 0.9]), rng.uniform(0.04, 0.08)
        data.qpos[:NV] = q
        data.mocap_pos[env.obs_mocap[0]] = centre
        m.geom_size[og, 0] = radius
        mujoco.mj_forward(m, data)
        mesh = min(mujoco.mj_geomDistance(m, data, g, og, 1.0, None) for g in mesh_geoms)
        env.kin.update(q)
        model = (np.linalg.norm(env.kin.sphere_points() - centre, axis=1) - env.kin.sphere_radius - radius).min()
        if mesh < 0.5:
            worst = min(worst, mesh - model)
    assert worst > -0.003, f"sphere model under-covers the meshes by {-worst * 1000:.1f} mm"


def test_field_profile():
    p, t = np.zeros(3), np.array([0.5, 0.0, 0.0])
    far = field_velocity(p, t, np.zeros(3), 0.3, 0.1, 0.5)
    np.testing.assert_allclose(far, [0.3, 0, 0])
    assert np.linalg.norm(field_velocity(t, t, np.zeros(3), 0.3, 0.1, 0.5)) == 0
    np.testing.assert_allclose(field_velocity(t, t, np.array([0.1, 0, 0]), 0.3, 0.1, 0.5), [0.1, 0, 0])
    assert np.linalg.norm(field_velocity(p, t, np.array([0.4, 0, 0]), 0.3, 0.1, 0.5)) == pytest.approx(0.5)
