# Structure vs End-to-End in Reactive Control

**Status (2026-11-14): code, tests and a first latency result exist. No comparison between arms has been run yet.**

One controlled MuJoCo experiment asking what a constraint layer between a learned
policy and a robot's joints buys (learning speed, safety) and what it costs (CPU time
per control tick). A 7-DoF Franka Panda follows a moving target to within 2 cm while
avoiding up to two spheres, some of them moving.

| Arm | Upper layer | Lower layer | Learns |
|---|---|---|---|
| E2E | SAC, 7-D joint velocity | clip | yes |
| TS-DLS | SAC, 3-D end-effector velocity | damped least squares | yes |
| TS-QP | SAC, 3-D end-effector velocity | joint-space QP (limits, collisions) | yes |
| Field-QP | hand-designed straight-line field | the same QP | no |

All arms share the observation, the reward, the scenes and the PD low level.
The plan, hypotheses and cut order are in [BLUEPRINT.md](BLUEPRINT.md); choices made
while building are in [docs/DECISIONS.md](docs/DECISIONS.md).

## Layout

```
envs/config.py       every constant, one place (PILOT values are provisional)
envs/model.py        Menagerie Panda + mocap obstacles + target marker
envs/reach_env.py    gymnasium env, scene sampler, three lower layers, counters
control/kinematics.py  controller-side FK, Jacobians, sphere collision model
control/qp.py        the constraint layer        control/dls.py   TS-DLS mapping
control/field.py     Field-QP's velocity field
scripts/train.py     SAC training, one run       scripts/rollout.py  evaluation + per-tick timing
scripts/render.py    rollouts as a captioned video
scripts/push_hub.py  publish a campaign's runs, checkpoints, logs and videos to Hugging Face
bench/chains.py      QP cost vs DoF and vs rows  bench/qp_latency_smoke.py  first smoke (2026-11-06)
analysis/report.py   tables and figures from run directories
tests/               controller and environment checks
runs/                run outputs (not tracked); each has meta.json with commit, config, versions, host
```

## Setup

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install mujoco qpsolvers[daqp,osqp,quadprog,proxqp] gymnasium stable-baselines3 scipy matplotlib pytest imageio imageio-ffmpeg tensorboard huggingface_hub
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie third_party/menagerie
git -C third_party/menagerie sparse-checkout set franka_emika_panda
python -m pytest -q
```

## Use

```sh
# straight-line field through the QP, 300 seeded scenes, with per-tick timing
python scripts/rollout.py --arm ts_qp --policy field --episodes 300 --out runs/eval/field_qp
# one training run
python scripts/train.py --arm ts_qp --seed 0 --steps 100000 --out runs/campaign/ts_qp/s0   # 100k decisions
# QP cost against DoF and collision rows (pin a core for timing)
taskset -c 3 python bench/chains.py --out bench/results/scaling_$(hostname)_$(date +%Y%m%d)
# tables and figures
python analysis/report.py --campaign runs/campaign --out results/campaign
# watch it: record rollouts as a video (works on a headless machine)
MUJOCO_GL=egl python scripts/render.py --arm ts_qp --policy field --episodes 3 --out videos/field_qp.mp4
```

Evaluation scene `i` is drawn from seed `100000 + i` and is the same for every arm.

## Learning process and Hugging Face

Each training run keeps its learning process with standard tools: TensorBoard logs (`tb/`,
SB3's training metrics plus success, contact, joint-limit and distance metrics), SB3
`CheckpointCallback` snapshots (`checkpoints/`), and a video of each checkpoint on two
held-out scenes (`videos/`). Watch locally with `tensorboard --logdir runs/campaign`.

`scripts/campaign.sh hub` publishes a campaign to one Hugging Face model repository
(private unless `HUB_PUBLIC=1`; log in first with `hf auth login`). The Hub shows the
TensorBoard logs under "Training metrics". Field-QP has nothing to train; its folder holds
its evaluations and videos.
