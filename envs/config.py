"""Single source of every constant in the study (BLUEPRINT.md sections 4-8).

Values marked PILOT are provisional. They are frozen in the preregistration
before any comparison run and must not be tuned per arm.
"""
from dataclasses import dataclass, asdict, field
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def panda_xml() -> str:
    """Menagerie Panda (arm only). Override the location with REACH_MENAGERIE."""
    base = os.environ.get("REACH_MENAGERIE")
    candidates = [Path(base)] if base else []
    candidates += [ROOT / "third_party" / "menagerie",
                   Path.home() / "reactive-reach" / "third_party" / "menagerie"]
    for c in candidates:
        p = c / "franka_emika_panda" / "panda_nohand.xml"
        if p.exists():
            return str(p)
    raise FileNotFoundError("Menagerie Panda not found; set REACH_MENAGERIE")


# Franka datasheet joint velocity limits (rad/s).
PANDA_QD_MAX = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
HOME_Q = (0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853)
MAX_OBS = 2          # obstacle slots, fixed for policy and QP alike


@dataclass(frozen=True)
class Config:
    # --- timing (BLUEPRINT 5) ---
    physics_dt: float = 0.002          # 500 Hz
    substeps: int = 5                  # control (lower layer) at 100 Hz
    policy_repeat: int = 4             # control ticks per policy decision: policy at 25 Hz
    episode_s: float = 8.0

    # --- task ---
    success_radius: float = 0.02       # m
    hold_s: float = 0.5
    ws_lo: tuple = (0.30, -0.30, 0.25)  # target / obstacle box (m)
    ws_hi: tuple = (0.60, 0.30, 0.65)
    target_speed: tuple = (0.0, 0.15)  # m/s, uniform
    init_q_noise: float = 0.25         # rad, uniform around HOME_Q
    obs_radius: tuple = (0.04, 0.08)   # m
    obs_speed_max: float = 0.10        # m/s
    obs_move_prob: float = 0.5
    obs_on_path_prob: float = 0.5      # placed near the EE-target segment
    obs_count_probs: tuple = (1 / 3, 1 / 3, 1 / 3)   # P(0), P(1), P(2)
    spawn_clearance: float = 0.06      # m, robot/target to obstacle surface at t=0

    # --- lower layers (shared by TS-DLS, TS-QP, Field-QP) ---
    v_max: float = 0.5                 # m/s, task-space command scale
    dls_lambda: float = 1e-2           # shared by DLS and the QP (PILOT)
    e2e_scale: float = 0.3             # E2E action -> fraction of PANDA_QD_MAX (pilot p7)

    # --- QP constraint layer ---
    horizon: float = 0.10              # H (s) in the linearised rows (PILOT)
    margin: float = 0.03               # epsilon, safety distance (m) (PILOT)
    joint_margin: float = 0.05         # rad kept from each joint limit
    slack_w_quad: float = 1e4
    slack_w_lin: float = 1e2
    slack_tol: float = 1e-4            # m; slack above this is a logged event
    solver: str = "daqp"
    spheres_per_link: tuple = (0, 3, 3, 2, 2, 3, 2, 2)   # link0..link7

    # --- hand-designed field (Field-QP) ---
    field_speed: float = 0.30          # m/s far from the target
    field_slow_radius: float = 0.10    # m, speed profile radius
    field_feedforward: bool = True

    # --- observation scaling (fixed constants, same for every arm) ---
    normalize_obs: bool = True         # positions about the workspace centre / pos_scale, etc.
    pos_scale: float = 0.3             # m

    # --- reward (PILOT) ---
    w_progress: float = 100.0          # per metre of distance closed in a tick (shaping term)
    w_collision: float = 1.0           # per control step with robot-obstacle contact
    w_smooth: float = 0.005            # on ||delta qd_executed||^2, (rad/s)^2
    success_bonus: float = 5.0
    limit_touch: float = 0.01          # rad; closer than this counts as a limit event

    # --- perturbations (evaluation only; all off in training) ---
    push_force: float = 0.0            # N, applied for push_s at a random link
    push_s: float = 0.1
    delay_steps: int = 0               # control steps of actuator delay
    target_speed_override: float = -1.0   # m/s; <0 keeps target_speed

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:12]

    @property
    def ctrl_dt(self) -> float:
        return self.physics_dt * self.substeps

    @property
    def max_steps(self) -> int:
        return int(round(self.episode_s / self.ctrl_dt))

    @property
    def hold_steps(self) -> int:
        return int(round(self.hold_s / self.ctrl_dt))


QD_MAX = np.array(PANDA_QD_MAX)
