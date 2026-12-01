"""Record rollouts as a video, for watching on any device (no display needed).

The scene i is seed seed0 + i, the same scene every arm sees in evaluation. Each episode
is drawn with a caption: arm, scene seed, time, distance to target, and the outcome.

    MUJOCO_GL=egl python scripts/render.py --arm ts_qp --policy field --episodes 3 --out videos/field_qp.mp4
    MUJOCO_GL=egl python scripts/render.py --arm ts_qp --policy runs/campaign/ts_qp/s0/model.zip --out videos/ts_qp_s0.mp4
    MUJOCO_GL=egl python scripts/render.py --arm ts_qp --policy field --scenes scenes/traps_v1.json --episodes 2 --out videos/traps.mp4

Rendering only reads the simulation; trajectories are identical to scripts/rollout.py.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from common import config_from_overrides  # noqa: E402
from envs.reach_env import ReachEnv  # noqa: E402
from rollout import make_policy  # noqa: E402

LABEL = {"e2e": "E2E", "ts_dls": "TS-DLS", "ts_qp": "TS-QP"}


def caption(img, lines):
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, im.width, 18 * len(lines) + 8], fill=(20, 20, 20))
    for i, line in enumerate(lines):
        draw.text((10, 5 + 18 * i), line, fill=(240, 240, 236))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["e2e", "ts_dls", "ts_qp"])
    ap.add_argument("--policy", required=True, help="field | random | zero | path to SAC .zip")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--scenes", help="frozen scene file (scripts/make_traps.py output)")
    ap.add_argument("--out", required=True, help=".mp4 or .gif")
    ap.add_argument("--fps", type=int, default=25, help="one frame per policy decision = real time")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = config_from_overrides(args.set)
    env = ReachEnv(args.arm, cfg, visual=True)
    act = make_policy(args.policy, env)
    scenes = json.loads(Path(args.scenes).read_text())["scenes"] if args.scenes else None
    renderer = mujoco.Renderer(env.model, args.height, args.width)
    name = "Field-QP" if args.policy == "field" else LABEL[args.arm]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=args.fps) if out.suffix == ".mp4" else None
    gif_frames = []

    for i in range(min(args.episodes, len(scenes)) if scenes else args.episodes):
        seed = args.seed0 + i
        options = {"scene": scenes[i]} if scenes else None
        obs, _ = env.reset(seed=seed, options=options)
        done, outcome = False, ""
        while True:
            renderer.update_scene(env.data, camera="view")
            dist = np.linalg.norm(env.ee - env.tgt)
            frame = caption(renderer.render(), [
                f"{name}   scene {'trap ' + str(i) if scenes else seed}   t = {env.t * cfg.ctrl_dt:4.2f} s",
                f"distance to target {dist * 100:5.1f} cm   contacts so far {env.stats['contact_substeps']}"
                + (f"   {outcome}" if outcome else "")])
            (writer.append_data(frame) if writer else gif_frames.append(frame))
            if done:
                for _ in range(args.fps):              # hold the last frame for 1 s
                    (writer.append_data(frame) if writer else gif_frames.append(frame))
                break
            obs, _, term, trunc, info = env.step(act(obs))
            done = term or trunc
            if done:
                s = info["episode_stats"]
                outcome = "SUCCESS" if s["success"] else ("held, but touched" if s["held"] else "timed out")
        print(f"episode {i} seed {seed}: {outcome}", flush=True)

    if writer:
        writer.close()
    else:
        imageio.mimsave(out, gif_frames, duration=1 / args.fps, loop=0)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
