"""Run the challenge grid in challenge/2026-12-01_forks.md. Reuses trained policies; no training.

    python challenge/run_forks.py --campaign ~/reactive-reach/runs/campaign --out ~/reactive-reach/runs/challenge --dry-run
    python challenge/run_forks.py --campaign ~/reactive-reach/runs/campaign --out ~/reactive-reach/runs/challenge --workers 4

Every job writes <out>/<cell>/<arm>/s<seed>/episodes.jsonl and meta.json. Finished jobs are
skipped, so re-running resumes. Failures are written as failed.json, never dropped.
"""
import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

ARMS, SEEDS, EPISODES = ("e2e", "ts_dls", "ts_qp"), (0, 1, 2), 200


def jobs(campaign: Path):
    out = []
    for radius in ("0.02", "0.01", "0.03"):                       # F1 x F2 (base cell comes from the campaign)
        for hold in ("0.5", "0.25", "1.0"):
            if (radius, hold) == ("0.02", "0.5"):
                continue
            cell = f"measure_r{radius}_h{hold}"
            for arm in ARMS:
                for s in SEEDS:
                    out.append(dict(cell=cell, arm=arm, seed=s, policy=str(campaign / arm / f"s{s}" / "model.zip"),
                                    env_arm=arm, overrides=[f"success_radius={radius}", f"hold_s={hold}"],
                                    seed0=100000, stochastic=False))
    for step in (80000, 90000):                                     # F4
        for arm in ARMS:
            for s in SEEDS:
                out.append(dict(cell=f"checkpoint_{step}", arm=arm, seed=s,
                                policy=str(campaign / arm / f"s{s}" / "checkpoints" / f"sac_{step}_steps.zip"),
                                env_arm=arm, overrides=[], seed0=100000, stochastic=False))
    for arm in ARMS:
        for s in SEEDS:
            model = str(campaign / arm / f"s{s}" / "model.zip")
            out.append(dict(cell="stochastic", arm=arm, seed=s, policy=model, env_arm=arm, overrides=[],
                            seed0=100000, stochastic=True))                                     # F5
            out.append(dict(cell="fresh_scenes", arm=arm, seed=s, policy=model, env_arm=arm, overrides=[],
                            seed0=200000, stochastic=False))                                    # F6
    for s in SEEDS:                                                 # D1 (and P1 on its 0-obstacle scenes)
        out.append(dict(cell="ts_qp_policy_through_dls", arm="ts_qp", seed=s,
                        policy=str(campaign / "ts_qp" / f"s{s}" / "model.zip"), env_arm="ts_dls", overrides=[],
                        seed0=100000, stochastic=False))
    return out


def run(job, out_root):
    import numpy as np
    import torch
    from stable_baselines3 import SAC
    from common import config_from_overrides, provenance, write_json
    from envs.reach_env import ReachEnv

    d = Path(out_root) / job["cell"] / job["arm"] / f"s{job['seed']}"
    if (d / "episodes.jsonl").exists() and (d / "meta.json").exists():
        return job["cell"], job["arm"], job["seed"], "skipped"
    d.mkdir(parents=True, exist_ok=True)
    try:
        torch.set_num_threads(1)
        cfg = config_from_overrides(job["overrides"])
        env = ReachEnv(job["env_arm"], cfg)
        actor = SAC.load(job["policy"], device="cpu").policy.actor
        rows, t0 = [], time.time()
        for i in range(EPISODES):
            seed = job["seed0"] + i
            torch.manual_seed(seed * 10 + job["seed"])
            obs, _ = env.reset(seed=seed)
            done = False
            while not done:
                with torch.no_grad():
                    a = actor(torch.as_tensor(obs[None]), deterministic=not job["stochastic"])[0].numpy()
                obs, _, term, trunc, info = env.step(a)
                done = term or trunc
            rows.append(dict(info["episode_stats"], episode=i, seed=seed))
        with open(d / "episodes.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=float) + "\n")
        write_json(d / "meta.json", provenance(cfg, job=job, wall_s=time.time() - t0))
        return job["cell"], job["arm"], job["seed"], f"ok {time.time() - t0:.0f}s"
    except Exception:
        write_json(d / "failed.json", dict(job=job, error=traceback.format_exc()))
        return job["cell"], job["arm"], job["seed"], "FAILED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    js = jobs(Path(args.campaign).expanduser())
    missing = [j["policy"] for j in js if not Path(j["policy"]).exists()]
    cells = sorted({j["cell"] for j in js})
    per_job_s = 90                                   # measured: campaign final phase, ~90 s per 200-episode policy
    print(f"{len(js)} jobs x {EPISODES} episodes in {len(cells)} new cells (+1 base cell from the campaign); "
          f"about {len(js) * per_job_s / args.workers / 60:.0f} min on {args.workers} workers")
    for c in cells:
        print(f"  {c}: {sum(j['cell'] == c for j in js)} jobs")
    print(f"missing policy files: {len(missing)}")
    if args.dry_run or missing:
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Pool(args.workers) as pool:
        for res in pool.starmap(run, [(j, args.out) for j in js], chunksize=1):
            print(*res, flush=True)


if __name__ == "__main__":
    main()
