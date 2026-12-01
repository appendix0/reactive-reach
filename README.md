<div align="center">

<img src="docs/images/banner.webp" alt="A trained TS-QP policy moving a Franka Panda's hand past two red obstacles toward the green target, rendered from evaluation scene 100024" width="640">

# Structure vs End-to-End in Reactive Control

**What a constraint layer under a learned policy buys, and what it costs.**

A controlled MuJoCo experiment on reactive reaching with a 7-DoF Franka Panda.

[Getting started](#getting-started) · [Design](BLUEPRINT.md#as-built-2026-11-14) · [Report a bug](https://github.com/appendix0/reactive-reach/issues)

</div>

## Contents

- [About the project](#about-the-project)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Project status](#project-status)
- [Contributing](#contributing)
- [License and acknowledgments](#license-and-acknowledgments)

## About the project

A robot reacting to a moving target must respond every control tick and never
break a joint limit or hit an obstacle. A common design puts a learned policy on
top of an optimisation-based constraint layer. This project measures, in one
controlled experiment, what that layer buys in learning speed and safety and what
it costs in CPU time per control tick.

A Franka Panda follows a moving target to within 2 cm for 0.5 s while up to two
spheres, some moving, are in the way. Four arms differ only in how the upper
layer's command becomes joint motion:

| Arm | Upper layer | Lower layer | Learns |
|---|---|---|---|
| E2E | SAC, 7-D joint velocity | clip | yes |
| TS-DLS | SAC, 3-D hand velocity | damped least squares | yes |
| TS-QP | SAC, 3-D hand velocity | joint-space QP: joint limits, speed limits, collision avoidance | yes |
| Field-QP | straight-line hand-designed field | the same QP | no |

The arms share the observation, reward, scenes, network and the PD low level. The
policy decides at 25 Hz; the lower layer runs every 10 ms. Hypotheses, estimators
and decision rules were [sealed before the campaign](preregistrations/2026-12-01_reactive-reach-campaign.md).
In short: the QP arm succeeded in 76 % of held-out episodes and never touched an
obstacle, the end-to-end arm in 5 % while touching obstacles in 37 %, and a whole
QP-arm control tick took 675 µs at the median on one CPU core.

Built with MuJoCo and the MuJoCo Menagerie Panda model, Stable-Baselines3 SAC on
PyTorch, and qpsolvers with DAQP. Every design choice is logged in
[docs/DECISIONS.md](docs/DECISIONS.md).

## Getting started

Use Python 3.12 and git. Rendering videos on a machine without a display needs an
EGL or OSMesa OpenGL library.

```bash
git clone https://github.com/appendix0/reactive-reach.git
cd reactive-reach
python3 -m venv .venv && . .venv/bin/activate
pip install mujoco "qpsolvers[daqp,osqp,quadprog,proxqp]" gymnasium stable-baselines3 \
  scipy matplotlib pytest imageio imageio-ffmpeg tensorboard huggingface_hub
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/google-deepmind/mujoco_menagerie third_party/menagerie
git -C third_party/menagerie sparse-checkout set franka_emika_panda
python -m pytest -q
```

The robot model is fetched at setup and is not part of this repository.

## Usage

### Watch an arm

Run the hand-designed field through the QP on seeded scenes, with per-tick timing,
then record a few episodes as a captioned video:

```bash
python scripts/rollout.py --arm ts_qp --policy field --episodes 100 --out runs/eval/field_qp
MUJOCO_GL=egl python scripts/render.py --arm ts_qp --policy field --episodes 3 --out videos/field_qp.mp4
```

Evaluation scene `i` comes from seed `100000 + i` and is the same for every arm.

### Load a trained policy

The nine trained policies, their checkpoints, TensorBoard logs and videos are on
[Hugging Face](https://huggingface.co/Appendix0/reactive-reach):

```bash
POLICY=$(python -c "from huggingface_hub import hf_hub_download as d; print(d('Appendix0/reactive-reach', 'ts_qp/s0/model.zip'))")
MUJOCO_GL=egl python scripts/render.py --arm ts_qp --policy "$POLICY" --episodes 3 --out videos/ts_qp_s0.mp4
```

The same path works with `scripts/rollout.py --policy` for a timed evaluation.

### Reproduce the study

The campaign trains three seeds of each learned arm for 100,000 decisions, about
3.5 hours on three CPU cores, then evaluates, reports and publishes:

```bash
scripts/campaign.sh train
scripts/campaign.sh final && scripts/campaign.sh traps && scripts/campaign.sh robust
scripts/campaign.sh report
```

Each run keeps its learning process: TensorBoard logs, checkpoints every 10,000
decisions and a video per checkpoint. Latency and QP scaling need no training:
`CORE=3 scripts/latency.sh`. After a campaign, `challenge/run_forks.py` and
`challenge/analyze.py` re-evaluate the trained policies under the alternative
analyses fixed in [the challenge plan](challenge/2026-12-01_forks.md).

## Project status

The preregistered campaign is complete: three seeds per learned arm, 400,000
control ticks of 10 ms each, evaluated on 200 held-out scenes.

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
| H3: TS-QP > straight-line Field-QP on 10 trap scenes | **not supported (null)** | −0.267 [−0.567, 0.000]; TS-QP 1 of 30 runs, Field-QP 3 of 10 |

<p align="center">
  <img src="results/campaign/learning_curves.png" alt="Held-out success during training for E2E, TS-DLS and TS-QP, three seeds each" width="640">
</p>

H1 stays positive with intervals excluding zero in all 12 alternative analyses
fixed before they ran (+0.305 to +0.783; the success radius moves it most), and
TS-QP has no contact episode in any of them. A placebo passes: without
obstacles, TS-QP policies give identical outcomes through damped least squares
and through the QP in 189 of 189 episodes ([challenge report](challenge/results/REPORT.md)).
Driven without the QP, TS-QP-trained policies keep success 0.605 but lose the
safety (contact 0.332), so most of the gain comes from training with the QP in
the loop and the safety from the QP at run time.

On one idle Ampere Neoverse-N1 core, a whole TS-QP control tick (policy network,
kinematics, Python QP build, DAQP solve) took 675 µs median, 914 µs p99 and
1,726 µs at worst; no tick exceeded 2 ms. The DAQP solve alone took 62 µs median,
OSQP 1,034 µs on the same rollouts ([latency report](results/latency_aarch64_n1_idle/REPORT.md)).

Current limits:

- **Tuning favoured the task-space arms.** Settings were chosen mostly from
  task-space pilots, and E2E received only an action-scale search. The size of H1
  is not evidence that E2E cannot learn the task with more tuning.
- **Narrow scope.** Simulation only, three seeds, 3-D control of the hand
  position, at most two spherical obstacles.
- **Field-QP is a straight-line field.** It is not the path-optimised field of
  the work that motivated this design, and H3 says nothing about such fields.
- **The 30 N push test was uninformative.** The position controller absorbs it.

The [full report](results/campaign/REPORT.md) has every table; each of its numbers
was [recomputed independently from the raw runs](quality_reports/reproducibility_audit_campaign_report.md).
The [blueprint](BLUEPRINT.md#as-built-2026-11-14) records the plan and how the
built experiment departs from it.
Use [issues](https://github.com/appendix0/reactive-reach/issues) for bugs and proposals.

## Contributing

Keep changes focused and include reproduction steps for bugs: the code revision,
the command, the seed and the observed outcome. Run the tests before opening a
pull request and include the result:

```bash
python -m pytest -q
```

Changes to files sealed by the [preregistration](preregistrations/2026-12-01_reactive-reach-campaign.md)
change the experiment, not just the code; propose them as a new study rather than
an edit to the recorded one.

## License and acknowledgments

No license has been chosen yet; until one is added, all rights are reserved.

Built on [MuJoCo](https://mujoco.org) (Apache-2.0) and the
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) Franka
Panda model (Apache-2.0), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
(MIT), [qpsolvers](https://github.com/qpsolvers/qpsolvers) (LGPL-3.0) and
[DAQP](https://github.com/darnstrom/daqp) (MIT). The task-space policy over a
joint-space QP follows Lee et al.,
[2025](https://arxiv.org/abs/2509.01044) and [2026](https://arxiv.org/abs/2605.03363).
README structure adapted from
[Best-README-Template](https://github.com/othneildrew/Best-README-Template).
