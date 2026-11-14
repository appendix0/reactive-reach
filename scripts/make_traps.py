"""Generate the frozen trap evaluation set (BLUEPRINT 7, tier 3).

Geometry rule "gate": a static target behind a pair of static spheres whose gap is
narrower than the wrist. The pair straddles the straight line from the end effector
to the target, so the direct route is closed and a way round exists.

A candidate is kept if and only if an independent witness exists (envs/witness.py).
No controller under test is consulted. Every candidate, kept or replaced, is logged.

    python scripts/make_traps.py --seed 20261114 --n 10 --out scenes/traps_v1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import config_from_overrides, provenance
from control.kinematics import NV
from envs.config import HOME_Q
from envs.reach_env import ReachEnv
from envs.witness import clearance, find_witness

RULE = dict(name="gate", reach=(0.30, 0.45), along=(0.40, 0.60), radius=(0.06, 0.08),
            gap=(0.02, 0.06), static=True, max_candidates_per_scene=40)


def candidate(rng, env):
    cfg, kin = env.cfg, env.kin
    lo, hi = np.array(cfg.ws_lo), np.array(cfg.ws_hi)
    q0 = np.array(HOME_Q) + rng.uniform(-cfg.init_q_noise, cfg.init_q_noise, NV)
    kin.update(q0)
    ee = kin.ee_pos()
    while True:
        target = rng.uniform(lo, hi)
        if RULE["reach"][0] <= np.linalg.norm(target - ee) <= RULE["reach"][1]:
            break
    axis = (target - ee) / np.linalg.norm(target - ee)
    side = np.cross(axis, rng.normal(size=3))
    side /= np.linalg.norm(side)
    mid = ee + rng.uniform(*RULE["along"]) * (target - ee)
    gap = rng.uniform(*RULE["gap"])
    obstacles = []
    for sign in (+1, -1):
        r = rng.uniform(*RULE["radius"])
        obstacles.append({"pos": (mid + sign * side * (r + gap / 2)).tolist(), "vel": [0.0, 0.0, 0.0],
                          "radius": float(r)})
    scene = {"q0": q0.tolist(), "target": target.tolist(), "target_vel": [0.0, 0.0, 0.0],
             "obstacles": obstacles, "gap": float(gap)}
    start_clear = clearance(kin, q0, obstacles)
    target_clear = min(np.linalg.norm(target - np.array(o["pos"])) - o["radius"] for o in obstacles)
    return scene, float(start_clear), float(target_clear)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = config_from_overrides([])
    env, rng = ReachEnv("e2e", cfg), np.random.default_rng(args.seed)
    scenes, log = [], []
    while len(scenes) < args.n:
        for attempt in range(RULE["max_candidates_per_scene"]):
            scene, start_clear, target_clear = candidate(rng, env)
            if start_clear < cfg.spawn_clearance:
                record = dict(status="start_too_close")
            else:
                record = find_witness(scene, cfg, rng, env)
            entry = dict(slot=len(scenes), attempt=attempt, start_clearance=start_clear,
                         target_clearance=target_clear, **{k: v for k, v in record.items() if k != "path"})
            log.append(entry)
            print(json.dumps(entry), flush=True)
            if record["status"] == "witness":
                scenes.append(dict(scene, witness=record))
                break
        else:
            raise SystemExit(f"no witness in {RULE['max_candidates_per_scene']} candidates; rule too strict")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(rule=RULE, seed=args.seed, scenes=scenes, log=log,
                                   meta=provenance(cfg)), indent=1))
    kept = [e for e in log if e["status"] == "witness"]
    print(f"kept {len(kept)} of {len(log)} candidates -> {out}")


if __name__ == "__main__":
    main()
