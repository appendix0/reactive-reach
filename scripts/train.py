"""Train one SAC policy on one arm. Same hyper-parameters, network and budget for every arm.

    python scripts/train.py --arm ts_qp --seed 0 --steps 100000 --out runs/campaign/ts_qp/s0

--steps counts policy decisions; one decision is Config.policy_repeat control ticks.

Writes into --out: meta.json (provenance), train_episodes.jsonl (every training episode),
eval.jsonl (deterministic policy on fixed held-out scenes), model.zip, done.json, and the
learning process with standard tools: tb/ (TensorBoard: SB3's own training metrics plus the
evaluation and episode metrics below), checkpoints/ (SB3 CheckpointCallback) and videos/
(the checkpoint rendered on two held-out scenes).
The replay buffer stores the raw policy command for every arm; the lower layer
(clip / DLS / QP) is part of the environment.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback

from common import config_from_overrides, provenance, write_json
from envs.reach_env import ReachEnv

# gamma is per policy decision (25 Hz): 0.96 keeps a ~1 s horizon. See docs/DECISIONS.md 14-16.
SAC_KWARGS = dict(learning_rate=3e-4, buffer_size=300_000, learning_starts=2_000, batch_size=256,
                  tau=0.005, gamma=0.96, train_freq=1, gradient_steps=1, ent_coef="auto_0.1",
                  policy_kwargs=dict(net_arch=[256, 256]))
EVAL_SEED0 = 50_000          # held-out scenes used for the learning curve


def evaluate(model, env, episodes):
    actor, out = model.policy.actor, []
    for i in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED0 + i)
        done = False
        while not done:
            with torch.no_grad():
                action = actor(torch.as_tensor(obs[None]), deterministic=True)[0].numpy()
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        out.append(info["episode_stats"])
    return out


EPISODE_KEYS = ("success", "held", "collided", "contact_steps", "limit_steps", "slack_events",
                "final_dist", "mean_dist", "steps")


def render_checkpoint(ckpt: Path, video: Path, arm: str, overrides, episodes: int = 2):
    """Draw a saved checkpoint on the first held-out scenes, in a separate process (OpenGL)."""
    cmd = [sys.executable, str(Path(__file__).with_name("render.py")), "--arm", arm, "--policy", str(ckpt),
           "--episodes", str(episodes), "--seed0", str(EVAL_SEED0), "--out", str(video)]
    for kv in overrides:
        cmd += ["--set", kv]
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if not video.exists():
        print(f"video for {ckpt.name} failed: {res.stderr[-300:]}", flush=True)


class Logger(BaseCallback):
    def __init__(self, out: Path, eval_env, eval_every, eval_episodes, ticks_per_decision,
                 checkpoint_every=0, video=False, arm="", overrides=()):
        super().__init__()
        self.out, self.eval_env = out, eval_env
        self.eval_every, self.eval_episodes = eval_every, eval_episodes
        self.ticks = ticks_per_decision
        self.checkpoint_every, self.video, self.arm, self.overrides = checkpoint_every, video, arm, overrides
        self.t0 = time.time()

    def _on_training_start(self):
        self.f_train = open(self.out / "train_episodes.jsonl", "w")
        self.f_eval = open(self.out / "eval.jsonl", "w")

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode_stats" in info:
                s = info["episode_stats"]
                self.f_train.write(json.dumps(dict(s, t=self.num_timesteps), default=float) + "\n")
                for k in EPISODE_KEYS:                      # averaged and written by SB3's logger
                    self.logger.record_mean(f"episode/{k}", float(s[k]))
        if self.num_timesteps % self.eval_every == 0:
            eps = evaluate(self.model, self.eval_env, self.eval_episodes)
            row = dict(t=self.num_timesteps, wall_s=time.time() - self.t0,
                       success=float(np.mean([e["success"] for e in eps])),
                       held=float(np.mean([e["held"] for e in eps])),
                       collided=float(np.mean([e["collided"] for e in eps])),
                       contact_steps=float(np.mean([e["contact_steps"] for e in eps])),
                       limit_steps=float(np.mean([e["limit_steps"] for e in eps])),
                       slack_events=float(np.mean([e["slack_events"] for e in eps])),
                       mean_dist=float(np.mean([e["mean_dist"] for e in eps])),
                       final_dist=float(np.mean([e["final_dist"] for e in eps])))
            self.f_eval.write(json.dumps(row) + "\n")
            self.f_eval.flush()
            self.f_train.flush()
            for k, v in row.items():
                if k not in ("t", "wall_s"):
                    self.logger.record(f"eval/{k}", v)
            self.logger.record("eval/control_ticks", self.num_timesteps * self.ticks)
            self.logger.record("time/wall_s", row["wall_s"])
            self.logger.dump(self.num_timesteps)
            print(json.dumps(row), flush=True)
        if self.video and self.checkpoint_every and self.num_timesteps % self.checkpoint_every == 0:
            ckpt = self.out / "checkpoints" / f"sac_{self.num_timesteps}_steps.zip"
            if ckpt.exists():
                render_checkpoint(ckpt, self.out / "videos" / f"step_{self.num_timesteps:07d}.mp4",
                                  self.arm, self.overrides)
        return True

    def _on_training_end(self):
        self.f_train.close()
        self.f_eval.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["e2e", "ts_dls", "ts_qp"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=100_000, help="policy decisions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--learning-starts", type=int, default=SAC_KWARGS["learning_starts"])
    ap.add_argument("--ent-coef", default=SAC_KWARGS["ent_coef"], help="pilot use only")
    ap.add_argument("--gamma", type=float, default=SAC_KWARGS["gamma"], help="pilot use only")
    ap.add_argument("--checkpoint-every", type=int, default=10_000, help="decisions; 0 disables")
    ap.add_argument("--no-video", action="store_true", help="skip rendering each checkpoint")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    torch.set_num_threads(1)
    cfg = config_from_overrides(args.set)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kwargs = dict(SAC_KWARGS, learning_starts=args.learning_starts, ent_coef=args.ent_coef,
                  gamma=args.gamma)
    write_json(out / "meta.json", provenance(cfg, arm=args.arm, seed=args.seed, steps=args.steps,
                                             sac=kwargs, eval_seed0=EVAL_SEED0,
                                             eval_episodes=args.eval_episodes, algo="SB3 SAC"))
    env, eval_env = ReachEnv(args.arm, cfg), ReachEnv(args.arm, cfg)
    env.reset(seed=args.seed)
    model = SAC("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
                tensorboard_log=str(out / "tb"), **kwargs)
    callbacks = [Logger(out, eval_env, args.eval_every, args.eval_episodes, cfg.policy_repeat,
                        args.checkpoint_every, not args.no_video, args.arm, args.set)]
    if args.checkpoint_every:
        callbacks.insert(0, CheckpointCallback(args.checkpoint_every, str(out / "checkpoints"), name_prefix="sac"))
    t0 = time.time()
    model.learn(args.steps, callback=CallbackList(callbacks), tb_log_name=f"{args.arm}_s{args.seed}")
    model.save(out / "model.zip")
    write_json(out / "done.json", dict(steps=args.steps, wall_s=time.time() - t0,
                                       steps_per_s=args.steps / (time.time() - t0)))


if __name__ == "__main__":
    main()
