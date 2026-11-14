"""Roll a policy out on seeded scenes; write per-episode outcomes and per-tick timings.

Scene i is drawn from seed0 + i and is identical for every arm, so results pair by seed.

    python scripts/rollout.py --arm ts_qp --policy field --episodes 200 --out runs/eval/field_qp
    python scripts/rollout.py --arm e2e --policy runs/e2e/s0/model.zip --episodes 200 --out ...
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import ROOT, config_from_overrides, provenance, write_json
from envs.reach_env import ReachEnv

TICK_KEYS = ("t_policy", "t_kin", "t_build", "t_solve", "t_lower", "rows", "slack")


def make_policy(spec: str, env: ReachEnv):
    """Returns act(obs) -> action. Learned policies run the actor network directly, 1 thread."""
    if spec == "field":
        assert env.arm == "ts_qp", "the field drives the ts_qp arm"
        return env.field_action
    if spec == "random":
        return lambda obs: env.action_space.sample()
    if spec == "zero":
        return lambda obs: np.zeros(env.action_space.shape, np.float32)
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    model = SAC("MlpPolicy", env, device="cpu") if spec == "untrained" else SAC.load(spec, device="cpu")
    actor = model.policy.actor

    def act(obs):
        with torch.no_grad():
            return actor(torch.as_tensor(obs[None]), deterministic=True)[0].numpy()
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["e2e", "ts_dls", "ts_qp"])
    ap.add_argument("--policy", required=True, help="field | random | zero | untrained | path to SAC .zip")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=100000, help="evaluation seeds start here")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", help="frozen scene file from scripts/make_traps.py (overrides seeds)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = config_from_overrides(args.set)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = ReachEnv(args.arm, cfg)
    env.action_space.seed(args.seed0)
    act = make_policy(args.policy, env)
    scenes = json.loads(Path(args.scenes).read_text())["scenes"] if args.scenes else None
    n = len(scenes) if scenes else args.episodes

    ticks = {k: [] for k in TICK_KEYS}
    episodes, t_start = [], time.time()
    with open(out / "episodes.jsonl", "w") as f:
        for i in range(n):
            if scenes:
                obs, _ = env.reset(seed=args.seed0 + i, options={"scene": scenes[i]})
            else:
                obs, _ = env.reset(seed=args.seed0 + i)
            done = False
            while not done:
                t0 = time.perf_counter()
                action = act(obs)
                t_policy = time.perf_counter() - t0
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
                for j, tick in enumerate(info["ticks"]):          # the policy runs on the first tick
                    ticks["t_policy"].append(t_policy if j == 0 else 0.0)
                    for k in TICK_KEYS[1:]:
                        ticks[k].append(tick[k])
            ep = dict(info["episode_stats"], episode=i, seed=args.seed0 + i)
            episodes.append(ep)
            f.write(json.dumps(ep, default=float) + "\n")

    np.savez_compressed(out / "ticks.npz", **{k: np.asarray(v) for k, v in ticks.items()})
    succ = np.mean([e["success"] for e in episodes])
    coll = np.mean([e["collided"] for e in episodes])
    total = (np.asarray(ticks["t_policy"]) + np.asarray(ticks["t_lower"])) * 1e6
    summary = dict(
        arm=args.arm, policy=args.policy, episodes=n, steps=len(total),
        success_rate=float(succ), collision_episode_rate=float(coll),
        held_rate=float(np.mean([e["held"] for e in episodes])),
        limit_episode_rate=float(np.mean([e["limit_steps"] > 0 for e in episodes])),
        slack_events=int(sum(e["slack_events"] for e in episodes)),
        solver_fails=int(sum(e["solver_fails"] for e in episodes)),
        mean_dist=float(np.mean([e["mean_dist"] for e in episodes])),
        tick_us=dict(p50=float(np.percentile(total, 50)), p99=float(np.percentile(total, 99)),
                     max=float(total.max())),
        wall_s=time.time() - t_start)
    write_json(out / "summary.json", summary)
    write_json(out / "meta.json", provenance(cfg, seed0=args.seed0, scenes=args.scenes))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
