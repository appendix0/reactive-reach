# Structure vs End-to-End in Reactive Control

**Status (2026-12-01): the preregistered comparison campaign is complete.** Results below;
full report in [results/campaign/REPORT.md](results/campaign/REPORT.md). Trained policies,
checkpoints, TensorBoard logs and videos: [huggingface.co/Appendix0/reactive-reach](https://huggingface.co/Appendix0/reactive-reach).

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

## Results

Three seeds per learned arm, 100,000 policy decisions (400,000 control ticks of 10 ms) each,
evaluated on 200 held-out scenes. Hypotheses, estimators and decision rules were sealed in
[preregistrations/2026-12-01_reactive-reach-campaign.md](preregistrations/2026-12-01_reactive-reach-campaign.md)
before any campaign run.

| Arm | Success | 95 % CI | Episodes with obstacle contact |
|---|---|---|---|
| TS-QP | 0.758 | [0.723, 0.792] | 0.000 |
| TS-DLS | 0.152 | [0.123, 0.182] | 0.303 |
| E2E | 0.048 | [0.032, 0.067] | 0.373 |
| Field-QP (no learning; exploratory) | 0.990 | [0.975, 1.000] | 0.000 |

| Hypothesis | Outcome | Paired difference over scenes [95 % CI] |
|---|---|---|
| H1 (primary): TS-QP success > E2E | **supported** | +0.710 [+0.667, +0.753]; better on 185 scenes, worse on 0 |
| H2: TS-QP contact < E2E and < TS-DLS | **supported** | −0.373 [−0.428, −0.318] and −0.303 [−0.357, −0.252] |
| H3: TS-QP > straight-line Field-QP on 10 trap scenes | **not supported (null)** | −0.267 [−0.567, 0.000] (TS-QP 1 of 30 runs, Field-QP 3 of 10) |

- **Robustness of the claims** ([challenge/results/REPORT.md](challenge/results/REPORT.md)): H1 stays
  positive with intervals excluding zero in all 12 pre-committed alternative analyses (+0.305 to
  +0.783; the success radius moves it most), and TS-QP has zero contact episodes in every one. A
  placebo passes: with no obstacles, TS-QP policies give identical outcomes through damped least
  squares and through the QP (189 of 189 episodes).
- **Where the gain comes from (exploratory):** TS-QP-trained policies driven without the QP keep
  success 0.605 (TS-DLS-trained: 0.152) but lose the safety (contact 0.332). Most of the success
  gain comes from training with the QP in the loop; the zero-contact behaviour comes from the QP at
  run time.
- **Cost:** on one idle Ampere Neoverse-N1 core, a whole TS-QP control tick (policy network,
  kinematics, Python QP build, DAQP solve) took 675 µs median, 914 µs p99, 1,726 µs at worst; no
  tick exceeded 2 ms. The DAQP solve alone took 62 µs median; OSQP took 1,034 µs on the same
  rollouts ([results/latency_aarch64_n1_idle/REPORT.md](results/latency_aarch64_n1_idle/REPORT.md)).
- **Limits:** settings were chosen mostly from task-space pilots and E2E received only an
  action-scale search, so the size of H1 is not evidence that E2E cannot learn the task with more
  tuning. The 30 N push test was uninformative (the position controller absorbs it). Simulation
  only; 3 seeds; 3-D position control of the hand.
- **Verification:** every number in the campaign report was recomputed independently from the raw
  runs ([quality_reports/reproducibility_audit_campaign_report.md](quality_reports/reproducibility_audit_campaign_report.md)).

## Layout

```
envs/config.py       every constant, one place (frozen for the campaign)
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
