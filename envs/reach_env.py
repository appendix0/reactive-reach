"""Reactive reaching with the Panda: one environment, three lower layers.

    arm = "e2e"     action = 7-D joint velocity (scaled, clipped)
    arm = "ts_dls"  action = 3-D EE velocity -> damped least squares
    arm = "ts_qp"   action = 3-D EE velocity -> joint-space QP (limits, collisions)

Everything else is identical across arms: observation, reward, scene sampling,
and the low level (qd -> integrated position target -> Menagerie PD actuators).
Field-QP is the "ts_qp" arm driven by control.field instead of a learned policy.
"""
import time
from collections import deque

import gymnasium as gym
import mujoco
import numpy as np

from control.dls import dls
from control.field import field_velocity
from control.kinematics import NV, Kinematics
from control.qp import QPLayer
from .config import HOME_Q, MAX_OBS, QD_MAX, Config
from .model import PARK, build_model, set_sphere_radius

ARMS = ("e2e", "ts_dls", "ts_qp")

# observation layout (identical for every arm)
SL_Q, SL_QD = slice(0, 7), slice(7, 14)
SL_EE, SL_TGT, SL_TGT_V = slice(14, 17), slice(17, 20), slice(20, 23)
SL_OBS = slice(23, 23 + 8 * MAX_OBS)       # per slot: centre 3, velocity 3, radius 1, present 1
SL_PREV = slice(23 + 8 * MAX_OBS, 30 + 8 * MAX_OBS)
OBS_DIM = 30 + 8 * MAX_OBS


def _unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def sample_scene(rng, cfg: Config, kin: Kinematics, q_lo, q_hi) -> dict:
    """Draw one scene. Returned as plain data so evaluation sets can be frozen and replayed."""
    lo, hi = np.array(cfg.ws_lo), np.array(cfg.ws_hi)
    q0 = np.clip(np.array(HOME_Q) + rng.uniform(-cfg.init_q_noise, cfg.init_q_noise, NV),
                 q_lo + 2 * cfg.joint_margin, q_hi - 2 * cfg.joint_margin)
    kin.update(q0)
    ee, pts = kin.ee_pos(), kin.sphere_points()
    while True:
        tgt = rng.uniform(lo, hi)
        if np.linalg.norm(tgt - ee) > 0.10:
            break
    speed = (cfg.target_speed_override if cfg.target_speed_override >= 0
             else rng.uniform(*cfg.target_speed))
    tgt_v = speed * _unit(rng)

    n_obs = int(rng.choice(len(cfg.obs_count_probs), p=cfg.obs_count_probs))
    obstacles = []
    for _ in range(n_obs):
        for _try in range(50):
            r = rng.uniform(*cfg.obs_radius)
            if rng.random() < cfg.obs_on_path_prob:
                p = ee + rng.uniform(0.3, 0.7) * (tgt - ee) + rng.normal(0, 0.05, 3)
            else:
                p = rng.uniform(lo, hi)
            clear_robot = (np.linalg.norm(pts - p, axis=1) - kin.sphere_radius - r).min()
            clear_tgt = np.linalg.norm(tgt - p) - r
            clear_others = min([np.linalg.norm(p - o["pos"]) - r - o["radius"] for o in obstacles],
                               default=np.inf)
            if min(clear_robot, clear_tgt, clear_others) > cfg.spawn_clearance and np.all(p > lo - 0.1) \
                    and np.all(p < hi + 0.1):
                v = (rng.uniform(0, cfg.obs_speed_max) * _unit(rng)
                     if rng.random() < cfg.obs_move_prob else np.zeros(3))
                obstacles.append({"pos": p, "vel": v, "radius": float(r)})
                break
    return {"q0": q0, "target": tgt, "target_vel": tgt_v, "obstacles": obstacles}


class ReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, arm: str = "ts_qp", cfg: Config = Config(), visual: bool = False):
        assert arm in ARMS, arm
        self.arm, self.cfg = arm, cfg
        self.model = build_model(cfg.physics_dt, visual)
        self.data = mujoco.MjData(self.model)
        self.kin = Kinematics(self.model, cfg.spheres_per_link)
        self.q_lo, self.q_hi = self.model.jnt_range[:NV, 0].copy(), self.model.jnt_range[:NV, 1].copy()
        self.qp = QPLayer(self.kin, self.q_lo, self.q_hi, QD_MAX, cfg.dls_lambda, cfg.horizon,
                          cfg.margin, cfg.joint_margin, cfg.slack_w_quad, cfg.slack_w_lin, cfg.solver)
        m = self.model
        self.obs_geom = [m.geom(f"obstacle{i}").id for i in range(MAX_OBS)]
        self.obs_mocap = [m.body_mocapid[m.body(f"obstacle{i}").id] for i in range(MAX_OBS)]
        self.tgt_mocap = m.body_mocapid[m.body("target").id]
        self.robot_bodies = {m.body(f"link{i}").id for i in range(8)}
        self.push_bodies = [m.body(f"link{i}").id for i in range(2, 8)]
        self.lo, self.hi = np.array(cfg.ws_lo), np.array(cfg.ws_hi)
        centre = 0.5 * (self.lo + self.hi)
        off, scale = np.zeros(OBS_DIM), np.ones(OBS_DIM)
        off[SL_Q], scale[SL_Q] = 0.5 * (self.q_lo + self.q_hi), 0.5 * (self.q_hi - self.q_lo)
        scale[SL_QD] = scale[SL_PREV] = QD_MAX
        for sl in (SL_EE, SL_TGT):
            off[sl], scale[sl] = centre, cfg.pos_scale
        scale[SL_TGT_V] = max(cfg.target_speed[1], 1e-6)
        for i in range(MAX_OBS):
            a = SL_OBS.start + 8 * i
            off[a:a + 3], scale[a:a + 3] = centre, cfg.pos_scale
            scale[a + 3:a + 6], scale[a + 6] = cfg.obs_speed_max, cfg.obs_radius[1]
        self.obs_off, self.obs_scale = off, scale
        adim = NV if arm == "e2e" else 3
        self.action_space = gym.spaces.Box(-1.0, 1.0, (adim,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        cfg, rng = self.cfg, self.np_random
        scene = (options or {}).get("scene") or sample_scene(rng, cfg, self.kin, self.q_lo, self.q_hi)
        self.scene = scene
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:NV] = scene["q0"]
        self.data.ctrl[:NV] = scene["q0"]
        self.q_target = np.array(scene["q0"], dtype=float)
        self.tgt, self.tgt_v = np.array(scene["target"], float), np.array(scene["target_vel"], float)
        self.o_pos = np.tile(PARK, (MAX_OBS, 1)) + np.arange(MAX_OBS)[:, None] * [1.0, 0, 0]
        self.o_vel, self.o_rad = np.zeros((MAX_OBS, 3)), np.full(MAX_OBS, 0.05)
        self.o_present = np.zeros(MAX_OBS, bool)
        for i, o in enumerate(scene["obstacles"][:MAX_OBS]):
            self.o_pos[i], self.o_vel[i], self.o_rad[i] = o["pos"], o["vel"], o["radius"]
            self.o_present[i] = True
        for i in range(MAX_OBS):
            set_sphere_radius(self.model, self.obs_geom[i], self.o_rad[i])
        self._write_mocap()
        mujoco.mj_forward(self.model, self.data)
        self.prev_qd = np.zeros(NV)
        self.t = self.hold = 0
        self.kin.update(self.data.qpos[:NV])
        self.prev_dist = float(np.linalg.norm(self.kin.ee_pos() - self.tgt))
        self.stats = dict(contact_steps=0, contact_substeps=0, limit_steps=0, slack_events=0,
                          solver_fails=0, max_slack=0.0, min_clearance=np.inf, dist_sum=0.0)
        self.delay = deque([self.q_target.copy()] * cfg.delay_steps, maxlen=max(cfg.delay_steps, 1))
        self.push_t = int(rng.integers(100, 400)) if cfg.push_force > 0 else -1
        self.push_body = int(rng.choice(self.push_bodies))
        self.push_dir = _unit(rng)
        return self._obs(), {}

    def _write_mocap(self):
        for i in range(MAX_OBS):
            self.data.mocap_pos[self.obs_mocap[i]] = self.o_pos[i]
        self.data.mocap_pos[self.tgt_mocap] = self.tgt

    def _obs(self):
        q = self.data.qpos[:NV]
        self.kin.update(q)
        self.ee = self.kin.ee_pos()
        slots = np.zeros((MAX_OBS, 8))
        for i in np.flatnonzero(self.o_present):
            slots[i] = np.concatenate([self.o_pos[i], self.o_vel[i], [self.o_rad[i], 1.0]])
        raw = np.concatenate([q, self.data.qvel[:NV], self.ee, self.tgt, self.tgt_v,
                              slots.ravel(), self.prev_qd])
        if self.cfg.normalize_obs:
            raw = (raw - self.obs_off) / self.obs_scale
            for i in np.flatnonzero(~self.o_present):          # absent slots stay all-zero
                raw[SL_OBS.start + 8 * i:SL_OBS.start + 8 * i + 8] = 0.0
        return raw.astype(np.float32)

    def unscale(self, obs: np.ndarray) -> np.ndarray:
        """Observation back in physical units (absent obstacle slots are not meaningful)."""
        obs = np.asarray(obs, dtype=float)
        return obs * self.obs_scale + self.obs_off if self.cfg.normalize_obs else obs

    def obstacles(self):
        return [(self.o_pos[i].copy(), self.o_vel[i].copy(), self.o_rad[i])
                for i in np.flatnonzero(self.o_present)]

    # ------------------------------------------------------------ lower layer
    def lower_layer(self, action: np.ndarray):
        """Map the upper-layer command to a joint velocity. Timed as one control tick."""
        cfg = self.cfg
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        t0 = time.perf_counter()
        tick = dict(t_kin=0.0, t_build=0.0, t_solve=0.0, slack=0.0, failed=False, rows=0)
        if self.arm == "e2e":
            qd = a * cfg.e2e_scale * QD_MAX
        else:
            q = self.data.qpos[:NV].copy()
            self.kin.update(q)
            jac = self.kin.ee_jac()
            tick["t_kin"] = time.perf_counter() - t0
            v = a * cfg.v_max
            if self.arm == "ts_dls":
                qd = dls(jac, v, cfg.dls_lambda)
            else:
                res = self.qp.solve(q, jac, v, self.obstacles())
                qd = res.qd
                tick.update(t_build=res.t_build, t_solve=res.t_solve, slack=res.slack,
                            failed=res.failed, rows=res.rows)
        qd = np.clip(qd, -QD_MAX, QD_MAX)
        tick["t_lower"] = time.perf_counter() - t0
        return qd, tick

    # ------------------------------------------------------------------- step
    def _bounce(self, p, v, dt):
        p = p + v * dt
        out = (p < self.lo) & (v < 0) | (p > self.hi) & (v > 0)
        v = np.where(out, -v, v)
        return p, v

    def step(self, action):
        """One policy step: the command is held for cfg.policy_repeat control ticks while the
        lower layer re-solves every tick."""
        total, ticks = 0.0, []
        for _ in range(self.cfg.policy_repeat):
            obs, reward, terminated, truncated, info = self._tick(action)
            total += reward
            ticks.append(info["tick"])
            if terminated or truncated:
                break
        info["ticks"] = ticks
        return obs, total, terminated, truncated, info

    def _tick(self, action):
        cfg, m, d = self.cfg, self.model, self.data
        qd, tick = self.lower_layer(action)
        self.q_target = np.clip(self.q_target + qd * cfg.ctrl_dt, self.q_lo, self.q_hi)
        if cfg.delay_steps > 0:
            d.ctrl[:NV] = self.delay[0]
            self.delay.append(self.q_target.copy())
        else:
            d.ctrl[:NV] = self.q_target

        pushing = cfg.push_force > 0 and self.push_t <= self.t < self.push_t + round(cfg.push_s / cfg.ctrl_dt)
        d.xfrc_applied[:] = 0.0
        if pushing:
            d.xfrc_applied[self.push_body, :3] = cfg.push_force * self.push_dir

        contact_substeps = 0
        for _ in range(cfg.substeps):
            self.tgt, self.tgt_v = self._bounce(self.tgt, self.tgt_v, cfg.physics_dt)
            for i in np.flatnonzero(self.o_present):
                self.o_pos[i], self.o_vel[i] = self._bounce(self.o_pos[i], self.o_vel[i], cfg.physics_dt)
            self._write_mocap()
            mujoco.mj_step(m, d)
            contact_substeps += self._robot_obstacle_contact()

        prev_qd, self.prev_qd = self.prev_qd, qd
        obs = self._obs()
        dist = float(np.linalg.norm(self.ee - self.tgt))
        self.hold = self.hold + 1 if dist < cfg.success_radius else 0
        self.t += 1
        q = d.qpos[:NV]
        limit = bool(np.any((q - self.q_lo < cfg.limit_touch) | (self.q_hi - q < cfg.limit_touch)))
        slack_event = tick["slack"] > cfg.slack_tol

        s = self.stats
        s["contact_steps"] += contact_substeps > 0
        s["contact_substeps"] += contact_substeps
        s["limit_steps"] += limit
        s["slack_events"] += slack_event
        s["solver_fails"] += tick["failed"]
        s["max_slack"] = max(s["max_slack"], tick["slack"])
        s["dist_sum"] += dist
        if self.o_present.any():
            pts = self.kin.sphere_points()
            for i in np.flatnonzero(self.o_present):
                clr = (np.linalg.norm(pts - self.o_pos[i], axis=1) - self.kin.sphere_radius - self.o_rad[i]).min()
                s["min_clearance"] = min(s["min_clearance"], float(clr))

        held = self.hold >= cfg.hold_steps
        success = held and s["contact_substeps"] == 0      # the evaluation's definition, exactly
        reward = (-dist + cfg.w_progress * (self.prev_dist - dist)
                  - cfg.w_collision * (contact_substeps > 0)
                  - cfg.w_smooth * float(np.sum((qd - prev_qd) ** 2))
                  + cfg.success_bonus * success)
        self.prev_dist = dist
        terminated, truncated = held, self.t >= cfg.max_steps
        info = dict(dist=dist, contact=contact_substeps > 0, limit=limit, tick=tick, pushing=pushing)
        if terminated or truncated:
            info["episode_stats"] = dict(
                s, steps=self.t, held=bool(held), collided=s["contact_substeps"] > 0,
                success=bool(success),
                final_dist=dist, mean_dist=s["dist_sum"] / self.t, n_obstacles=int(self.o_present.sum()))
        return obs, reward, terminated, truncated, info

    def _robot_obstacle_contact(self) -> int:
        d, m = self.data, self.model
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = c.geom1, c.geom2
            if (g1 in self.obs_geom and m.geom_bodyid[g2] in self.robot_bodies) or \
               (g2 in self.obs_geom and m.geom_bodyid[g1] in self.robot_bodies):
                return 1
        return 0

    # --------------------------------------------------------------- Field-QP
    def field_action(self, obs: np.ndarray) -> np.ndarray:
        """The hand-designed upper layer, written against the same observation a policy sees."""
        cfg, obs = self.cfg, self.unscale(obs)
        v = field_velocity(obs[SL_EE], obs[SL_TGT], obs[SL_TGT_V], cfg.field_speed,
                           cfg.field_slow_radius, cfg.v_max, cfg.field_feedforward)
        return (v / cfg.v_max).astype(np.float32)
