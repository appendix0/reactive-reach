# Preregistration — Structure vs End-to-End in Reactive Control: comparison campaign

- **Style:** `agent` (local adaptation of /preregister). The agents are reinforcement-learning
  policies, not language models; fields written for language models are mapped to their
  RL equivalent or marked not applicable, with the reason.
- **Author:** Joonsuh Yoon. Drafted with Claude Code (Opus 5.5).
- **Date / version:** 2026-12-01, v1.
- **Source specification:** `BLUEPRINT.md` v0.8 and `docs/DECISIONS.md` (decisions 1–27), at
  commit `fe983e9`.
- **Registry:** none external; the git commit that adds this file with its SEAL block is the
  timestamp authority.
- **Status at writing:** no campaign run exists. Training seeds 0, 1, 2 have never been used.

Annotations: **MUST** = required for the seal, **SHOULD** = expected, **MAY** = optional.

---

## 1. Research question — MUST

In one controlled MuJoCo experiment, what does a constraint layer between a learned policy and
a robot's joints buy (end-of-training success, safety) relative to end-to-end learning?

## 2. Hypotheses — MUST (directional)

- **H1 (primary).** At the end of training, **TS-QP has a higher success rate than E2E** on the
  200 held-out evaluation scenes.
- **H2 (secondary, confirmatory).** **TS-QP has a lower rate of evaluation episodes with
  robot-obstacle contact than E2E, and lower than TS-DLS**, on the same 200 scenes.
- **H3 (secondary, confirmatory).** On the frozen trap set (10 static scenes), **TS-QP has a
  higher success rate than Field-QP**, the straight-line hand-designed field driving the same QP.

Field-QP is a straight-line, speed-profiled attractor with target-velocity feed-forward,
closest to the linear baseline of Lee et al. 2025 (arXiv 2509.01044) and **not** that paper's
path-optimised field. H3 is a statement about this straight-line field only.

## 3. Model identity — MUST (RL mapping)

No language model is in the loop. Every learned component:

| Item | Value |
|---|---|
| Algorithm | Soft Actor-Critic, Stable-Baselines3 2.9.2 (`stable_baselines3.SAC`, `MlpPolicy`) |
| Network | actor and two critics, MLP 256×256, SB3 defaults otherwise |
| Hyper-parameters | learning rate 3e-4, buffer 300,000, learning starts 2,000, batch 256, τ 0.005, γ 0.96 per decision, train_freq 1, gradient steps 1, entropy coefficient auto with initial value 0.1 (`scripts/train.py` `SAC_KWARGS`) |
| Framework | PyTorch 2.15.0, CPU, `torch.set_num_threads(1)`, one core per run (`taskset`) |
| Simulator | MuJoCo 3.17.0; MuJoCo Menagerie Franka Panda `panda_nohand.xml` (hashed in SEAL) |
| QP solver | DAQP 0.11.0 via qpsolvers 4.13.0 |
| Other | Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, Gymnasium 1.4.0 |
| Host | OCI VM, Ampere Neoverse-N1, aarch64, 4 vCPU |

Field-QP has no learned component (`control/field.py`).

## 4. Decoding settings — MUST (RL mapping)

- **Training:** SAC's stochastic tanh-squashed Gaussian policy. Seeds 0, 1, 2 seed both SAC
  (`seed=`) and the environment (`env.reset(seed=)`).
- **Evaluation:** deterministic action (the actor's mean), computed by the actor's forward pass.
- **Rates:** the policy decides every 40 ms (25 Hz) and its command is held for 4 control ticks;
  the lower layer (clip / DLS / QP) runs every 10 ms; physics every 2 ms.
- **Action interface:** E2E outputs 7 joint velocities scaled to 0.3 × the joint speed limits;
  TS-DLS and TS-QP output a 3-D hand velocity scaled to 0.5 m/s. The replay buffer stores the
  raw policy command in every arm; the lower layer is part of the environment.
- **Tool set:** not applicable (no tools are exposed to the agents).
- **Determinism:** single-threaded CPU; reruns with the same seed are expected but not
  guaranteed to be bit-identical across library builds.

## 5. Configuration provenance — MUST (replaces "prompt provenance")

There are no prompts. The equivalent researcher degrees of freedom are environment, reward and
training settings. All are frozen in `envs/config.py`, config digest **`b053159fb88a`**:

```
physics_dt 0.002, substeps 5, policy_repeat 4, episode_s 8.0, success_radius 0.02, hold_s 0.5,
workspace [0.30,-0.30,0.25]..[0.60,0.30,0.65], target_speed U(0,0.15), init_q_noise 0.25,
obstacles: count P(0)=P(1)=P(2)=1/3, radius U(0.04,0.08), on-path prob 0.5, moving prob 0.5,
speed <= 0.10, spawn_clearance 0.06; v_max 0.5, dls_lambda 0.01, e2e_scale 0.3;
QP: horizon 0.10, margin 0.03, joint_margin 0.05, slack weights 1e4 / 1e2, slack_tol 1e-4,
solver daqp, spheres per link (0,3,3,2,2,3,2,2); field: speed 0.30, slow radius 0.10,
feed-forward on; observation scaling on (pos_scale 0.3);
reward per tick: -distance + 100 x distance closed - 1 x contact - 0.005 x ||delta qd||^2
+ 5 on success (held 0.5 s with no contact in the episode).
```

Settings explored before this document, and why each was kept or discarded, are recorded in
`docs/DECISIONS.md` decisions 14–21 and the pilot table. They were chosen by inspecting pilot
learning curves, mostly of TS-DLS; E2E received only an action-scale search (0.3 / 0.5 / 1.0).
No setting was tuned per arm.

## 6. Pilot history — MUST

Every run before this document, with whether outcomes were inspected:

| Run | Seeds / scenes | Conditions | N | Outcomes inspected |
|---|---|---|---|---|
| Pilots p1–p7 (`runs/pilot/`) | training seed 999; learning-curve scenes 50000–50019 | p1 all arms, 25k steps; p2 TS-DLS; p3 all arms, 25k decisions; p4 TS-DLS; p5 four variants, 10k; p6 all arms, 60k; p7 E2E action scales, 30k | 1 run per condition | **yes**. p6 showed the direction of H1 and H2 on seed 999 (TS-QP 50–70 % success, no contact; TS-DLS 5–15 %; E2E 0 %) |
| Throughput / smoke trainings | seeds 7, 8, 999; scenes 50000+ | all arms, 1k–6k decisions | 9 runs | yes (near-zero success, uninformative) |
| Field-QP development evaluations (`runs/dev/field_qp_300`, `field_qp_frozen_100`, latency rollouts) | **evaluation scenes 100000–100299** | Field-QP | 300 + 100 + 6×300 episodes | **yes** (297/300 and 98/100 success, no contact) |
| Untrained-policy latency rollouts | evaluation scenes 100000–100059 | E2E, TS-DLS, TS-QP with untrained weights | 60 episodes each | timing inspected; success not informative |
| `runs/dev/campaign_smoke` | evaluation scenes 100000–100005; a development trap file (not `traps_v1`) | all arms, 2,500-decision policies | 6 episodes per phase | yes (all learned arms 0 %) |
| **`runs/dev/smoke_v08`** (partial run, stopped by the author) | evaluation scenes 100000–100005; **`scenes/traps_v1.json`** | E2E, TS-DLS, TS-QP at 1,000 decisions (seeds 7, 8) and **Field-QP on the trap set** | 6 episodes / 10 trap scenes | **no**. Nobody has read these outcomes. They are moved unread to `runs/quarantine/` at sealing and are excluded from every analysis |
| Pre-campaign arm review (2026-12-01) | evaluation scenes 100000–100059 | Field-QP and random actions through the QP | 60 + 20 episodes | yes (how often the QP alters commands; not success) |

Consequences, pre-committed:
- H1 and H2 involve only learned arms on seeds 0, 1, 2, which have never been run. They are
  confirmatory, with the disclosed caveat that pilot p6 (seed 999) already showed their direction.
- H3's trap set has never been inspected for any controller. H3 is confirmatory provided the
  quarantined `smoke_v08` outcomes stay unread until the campaign's trap phase has run.
- Field-QP's results on the evaluation scenes were seen. **Any Field-QP comparison on those
  scenes is exploratory.** Field-QP is therefore not part of H2.

## 7. Condition grid — MUST

| Arm | Upper layer | Lower layer (every 10 ms) | Trained runs |
|---|---|---|---|
| `e2e` | SAC, 7 joint velocities | clip to 0.3 × joint speed limits | seeds 0, 1, 2 |
| `ts_dls` | SAC, 3-D hand velocity | damped least squares, λ 0.01 | seeds 0, 1, 2 |
| `ts_qp` | SAC, 3-D hand velocity | joint-space QP: tracking + λ‖q̇‖², joint-limit and speed bounds, one collision row per robot sphere × obstacle including obstacle velocity, one penalised slack | seeds 0, 1, 2 |
| `field_qp` | straight-line field, no learning | the same QP | none (deterministic) |

Shared across arms: observation (46-D, scaled), reward, scenes, network, hyper-parameters,
budget, and the low level (joint velocity integrated to a position target, Menagerie PD actuators).

## 8. Task and seed set — MUST

- **Training:** seeds 0, 1, 2 for each learned arm; scenes drawn from the environment's generator
  seeded by the training seed.
- **Learning curve (secondary measure):** scenes from seeds 50000–50029, evaluated every 5,000
  decisions.
- **Primary evaluation:** scenes from seeds **100000–100199** (200 episodes per policy), the same
  scenes for every arm.
- **Trap set:** `scenes/traps_v1.json` (10 static "gate" scenes, generator seed 20261114, each with
  an independent witness path), hashed in the SEAL.
- **Robustness (exploratory):** seeds 100000–100199 with `push_force=30`, `target_speed_override=0.3`,
  or `delay_steps=2`.
- The commands are `scripts/campaign.sh train | final | traps | robust | report` with defaults
  `STEPS=100000 SEEDS="0 1 2" EPISODES=200 EVAL_EVERY=5000 EVAL_EPISODES=30`.

## 9. Referee protocol — MUST

No human or model assigns labels. Outcomes are computed by code:
- **Success:** the hand within 0.02 m of the target for 0.5 s (50 consecutive control ticks), with
  zero robot-obstacle contacts at any physics substep of the episode (`envs/reach_env.py`, `_tick`).
- **Contact (`collided`):** any MuJoCo contact between an obstacle geom and a robot link body at
  any 2 ms physics substep.
Blinding is not applicable because no judgement is subjective. Disagreement: not applicable.

## 10. Stopping rule — MUST

Fixed budget: 100,000 policy decisions (400,000 control ticks) per run, 3 seeds per learned arm,
9 runs. No early stopping, no extra seeds, no change of budget conditional on results. Each
final policy is evaluated on exactly 200 episodes.

## 11. Primary outcome and estimator — MUST

- **Primary outcome:** `success` of each evaluation episode on scenes 100000–100199.
- **Estimator (H1):** for each scene, success averaged over an arm's 3 seeds; the mean over the 200
  scenes of the per-scene difference TS-QP − E2E; 95 % percentile bootstrap interval over scenes
  (10,000 resamples, generator seed 0), as implemented in `analysis/report.py` `paired()`.
- **Decision rule:** H1 is supported if the interval's lower bound is above 0. If the upper bound is
  below 0, the reversal is reported. Otherwise the result is a null.
- **H2:** the same estimator on `collided`, for TS-QP − E2E and TS-QP − TS-DLS. H2 is supported if
  both upper bounds are below 0.
- **H3:** the same estimator on `success` over the 10 trap scenes, TS-QP − Field-QP (Field-QP is
  deterministic: one evaluation). H3 is supported if the lower bound is above 0.
- **Multiplicity:** one primary hypothesis (H1). H2 and H3 are each judged at their own 95 %
  interval, with no correction, and are reported as secondary.
- **Precision (approximate, no formal power analysis):** with 200 paired scenes and a per-scene
  difference standard deviation of 0.6 or less, the 95 % half-width is about 0.08; smaller true
  differences may not be resolved. With 10 trap scenes, H3 can resolve only large differences.
  Seed-to-seed variation is averaged within scenes, not resampled; per-seed success rates are
  reported alongside.

## 12. What a null means — MUST

- **H1 null:** under this budget and these frozen settings, routing a task-space policy through
  the constraint layer did not raise end-of-training success over end-to-end learning by a
  resolvable margin. Because settings were tuned mostly on TS-DLS pilots and E2E had only an
  action-scale search, a null is not evidence that end-to-end learning is better in general,
  and a positive result is not evidence that E2E cannot learn the task with more budget or tuning.
- **H2 null:** the QP layer did not reduce contact episodes measurably relative to that arm. Since
  the QP constrains predicted distances with a 3 cm margin, a null would point to the sphere
  model, the linearisation over 0.1 s, PD tracking lag or moving obstacles, and these are examined
  (exploratory) before any interpretation.
- **H3 null:** on these 10 traps, a learned upper layer did not solve more scenes than the
  straight-line field. Either the traps do not trap the field (reported from the scene table)
  or the learned policy stalls in the same places. It says nothing about path-optimised fields.

## 13. Exclusions — MUST (ex ante)

- **No evaluation episode is excluded.** Timeouts, contacts, slack events and QP solver failures
  (on failure the lower layer outputs zero joint velocity and the episode continues) all count.
- **Training runs:** a run that crashes is restarted once from scratch with the same seed, and
  both attempts are logged. If it crashes again, that seed is reported as missing; the analyses
  use the remaining seeds, and the gap is stated. No replacement seeds.
- **Quarantined data:** `runs/dev/smoke_v08` (moved to `runs/quarantine/smoke_v08_unread`) and all
  pilot and development runs are excluded from every confirmatory analysis.

## 14. Exploratory analyses — SHOULD (labelled, not hypothesis tests)

E1: how the TS-QP − E2E gap splits into TS-DLS − E2E and TS-QP − TS-DLS. Learning curves and control
ticks to 50 % and 80 % success. Contact steps per episode, joint-limit touches (the QP arms keep
0.05 rad from every limit by construction), held rate, distance, slack events and solver failures.
Every Field-QP comparison on scenes 100000–100199. Robustness (push, fast target, delay). M4:
per-tick latency and scaling, already measured during development and therefore reported as a
measurement, not a hypothesis.

## 15. Deviations — SHOULD

Any change to a file in the sealed set after sealing aborts the campaign and requires an
amendment under /preregister Change 4, recording whether outcomes had been inspected. Files
outside the sealed set (README, rendering, Hugging Face upload, tests) may change without
affecting the seal.

## 16. Other — MAY

- Learning process kept for every run: TensorBoard logs, checkpoints every 10,000 decisions, a
  video per checkpoint. Published to the Hugging Face model repository `Appendix0/reactive-reach`
  (private unless made public). Publication does not affect any analysis.
- Departures from the original blueprint (25 Hz policy, Stable-Baselines3 SAC instead of the
  author's own SAC, progress reward, observation scaling, H4 demoted to a measurement) are listed
  in BLUEPRINT.md "As built".

## Sealed file set (declared)

The runner and analysis path only: `envs/config.py`, `envs/model.py`, `envs/reach_env.py`,
`control/kinematics.py`, `control/qp.py`, `control/dls.py`, `control/field.py`,
`scripts/train.py`, `scripts/rollout.py`, `scripts/common.py`, `scripts/campaign.sh`,
`analysis/report.py`, `scenes/traps_v1.json`, and the robot model
`third_party/menagerie/franka_emika_panda/panda_nohand.xml` with its `assets/` tree (outside git;
hashed here).

## SEAL
preregistration_sha256: 1b8a5100db3bed902c116e74c477c2f66465677d949f1bb52b2eaa3547cacb3b
sealed_file_set:
  - path: envs/config.py    sha256: 2ef15367f13a739677ae3704442eb0a23324d3bd85b191165a1dafac2c2ff07d
  - path: envs/model.py    sha256: c8af36a33f8f7897a05f9a192ab7d5b69f3352946bd9438552a23d890c245c76
  - path: envs/reach_env.py    sha256: c7c2e0d32ca3dc1bd33d7964c5f0d4b75c8666b785ad36a1db68f8298630c3f0
  - path: control/kinematics.py    sha256: 7639c627d2e10c1d18d82bdc46528bf08cd92db0f8e6cdc3593f42118b3396b8
  - path: control/qp.py    sha256: c0f6ea5a0a9ac915de8225727df45c339ca3e6ba01aa21cdd5a1edcaddcc2f58
  - path: control/dls.py    sha256: c806fde390c0a061e93e2bb5ceba2c58bfe93679ee5d554384d3025f3cfd3569
  - path: control/field.py    sha256: e16e838fd65b468fd95fefce75a36d96431ff4d8fde28e24a62b56bbc7a1e181
  - path: scripts/train.py    sha256: 19f04d083effaa4768a8d3dd7e1c0c14d53989a0532ebf9e9e2fa08519826948
  - path: scripts/rollout.py    sha256: c3932f276a4a5dbf6d3a95a39d85c4279e2877ceffb553f4d94571726a630831
  - path: scripts/common.py    sha256: 290536d44c0237644b63415595d9b0556083db5daaa30948c04f1c84501cf318
  - path: scripts/campaign.sh    sha256: 84f62e63b447a9ed9289eedb1ac71d94a8077f4a67523596ca00774ee7f65005
  - path: analysis/report.py    sha256: 6114c6adb6f9918d884d6c0116f5bba32a221e63aeab8177141e51dad68206fd
  - path: scenes/traps_v1.json    sha256: cb8e9b8bd392980c0d40ac69bc52172dc5ea4321ea8401e0989cac35e3bd72a9
  - path: third_party/menagerie/franka_emika_panda/panda_nohand.xml    sha256: f05c9674dbc6081c8f096133d8537bdd977f87ec8eeb6264a77a9295ae88af09
  - path: third_party/menagerie/franka_emika_panda/assets/ (sha256 of the sorted '<sha256>  assets/<file>' listing)    sha256: 8d39633f25a433968478139aebdc727e2381ad97e6fcbf1522df972c49eaadf7
sealed_at: 2026-12-01T05:23:46Z
sealed_commit: fe983e918f720185bfaac47184dd62cf0fe5c879
