# Decision log

Choices made while implementing BLUEPRINT.md v0.6 that the blueprint left open, and
every deviation from it. Newest last. Values marked PILOT in `envs/config.py` are
provisional until the preregistration freezes them.

## 2026-11-14 — implementation kick-off

| # | Decision | Why | Where |
|---|---|---|---|
| 1 | **Robot-obstacle contact does not end the episode.** It costs `w_collision` per control step in contact and voids success. | With a `-distance` reward, ending the episode on contact would *reward* crashing (it stops the negative reward). Counting contacts per episode also needs episodes that continue. | `envs/reach_env.py` |
| 2 | **Holding the target for 0.5 s ends the episode** (terminated, with a bonus). `success` = held and zero contact substeps in the episode. | Keeps the task Markov; "time to success" is the episode length. | `envs/reach_env.py` |
| 3 | **Joint limits are enforced by the simulator**, so a "violation" cannot occur. The logged event is a joint within 0.01 rad of its limit (`limit_steps`). | Menagerie joints are range-limited and the position target is clipped to the range. | `Config.limit_touch` |
| 4 | **Joint and velocity limits are box bounds on q̇**, not rows: `max(-q̇max, (q_min+δ-q)/H) ≤ q̇ ≤ min(q̇max, (q_max-δ-q)/H)`. | Same constraint as the blueprint's rows, fewer rows for the solver. | `control/qp.py` |
| 5 | **One shared slack variable** for all collision rows, penalised `1e4·s² + 1e2·s`; `s > 1e-4 m` is a logged slack event. | Always feasible with one extra variable instead of one per row. | `control/qp.py` |
| 6 | **Collision spheres are fitted to the convex hulls** of the Menagerie collision meshes (17 spheres, links 1–7; k-means over hull surface samples). | MuJoCo collides with mesh convex hulls. A first fit to mesh vertices under-covered them by up to 24 mm; the hull fit is within 2.1 mm over 6000 random poses. A test guards this. | `control/kinematics.py`, `tests/test_control.py` |
| 7 | **Link 0 (the fixed base) has no spheres.** Obstacles are sampled away from it. | The QP cannot move the base, so rows for it only add slack. | `Config.spheres_per_link` |
| 8 | **Obstacles are placed on the EE–target path with probability 0.5**, otherwise uniformly in the workspace box. | Uniform placement rarely puts an obstacle between the arm and the target. | `sample_scene` |
| 9 | **Stable-Baselines3 SAC is the learner for now.** | Roy's CS285 SAC is not on this machine. The blueprint's rule applies: the own implementation is gated against SB3 before it is used; until then SB3 runs every arm. | `scripts/train.py` |
| 10 | **Actor forward pass is called directly** (PyTorch, CPU, one thread) for evaluation and for the "policy" latency component. | Times the network, not a library wrapper. | `scripts/rollout.py` |
| 11 | **Training runs use one core each** (`torch.set_num_threads(1)`, `taskset`). | Three runs fit the 4-core host side by side; measured 37 steps/s per run for every arm. | `scripts/train.py` |
| 12 | **The controller keeps its own kinematics state** and recomputes it from measured joint positions each tick. | Its cost belongs in the timed tick; the controller does not read simulator internals. | `control/kinematics.py` |
| 13 | **Per-tick timing is recorded inside the lower layer** (kinematics, build, solve) and around the policy call, on the same tick. | The blueprint requires paired per-tick timings for any deadline statement. | `ReachEnv.lower_layer`, `scripts/rollout.py` |

## 2026-11-14 — training pilots (seed 999, never a campaign seed)

No arm learned under the first settings. Each pilot changed the setup for **all arms alike**;
none is a result. Outputs are under `runs/pilot/` (not tracked), each with `meta.json`.

| Pilot | Settings | Length | What it showed |
|---|---|---|---|
| p1 | 100 Hz policy, SB3 default entropy start (1.0), γ 0.99 | stopped at 25k steps | No arm approached the target (mean distance 0.24–0.45 m). Only 31 episodes fit in 25k steps. |
| p2 | p1 + entropy start 0.1, TS-DLS only | stopped at 15k steps | No improvement. |
| p3 | 25 Hz policy (command held 4 ticks), entropy start 0.1, γ 0.99, all arms | 25k decisions | Every arm plateaued 0.17–0.28 m from the target: "go to the workspace centre", target ignored. |
| p4 | p3 + γ 0.96, TS-DLS only | stopped at 15k decisions | No change from p3. |
| p5 | p4 + observation scaling / + progress term / both (TS-DLS), both (E2E) | 10k decisions | Both together: TS-DLS ended a median 4.7 cm from the target on obstacle-free scenes and began to hold it; either alone did less. |
| p6 | p5 "both", all three arms | 60k decisions | Arms separate: TS-QP 50–70 % success in the last third with no contact; TS-DLS 5–15 % with contact in 20–45 % of episodes; E2E 0 %, about 0.17 m from the target, 300+ ticks per episode against a joint limit. |
| p7 | p6 settings, E2E only, action scale 0.3 and 0.5 of joint speed limits | 30k decisions | Distance to target unchanged by scale (0.17–0.18 m at 30k for 0.3, 0.5 and 1.0). Ticks against a joint limit per episode: 44, 165, 299. |

| # | Decision | Why | Where |
|---|---|---|---|
| 14 | **Policy decides at 25 Hz; the lower layer still runs every 10 ms** (`policy_repeat = 4`). Deviates from the blueprint's single 100 Hz loop. | At 100 Hz one decision moves the hand at most 5 mm, and an 8 s episode is 800 decisions, so little is learned per update. The slower upper layer over a faster constraint layer is also the rate structure of the source papers. Field-QP's field is evaluated at the same 25 Hz. | `Config.policy_repeat`, `ReachEnv.step` |
| 15 | **γ = 0.96 per decision.** | Keeps the 1 s horizon that γ 0.99 gave at 100 Hz (0.99⁴ ≈ 0.96). | `scripts/train.py` |
| 16 | **Entropy coefficient starts at 0.1** (still auto-tuned). | SB3 starts at 1.0, an entropy bonus of about 2 per step against rewards of about 0.3. | `scripts/train.py` |
| 17 | **Observations are scaled by fixed constants**: joint angles to their range, velocities to their limits, positions about the workspace centre divided by 0.3 m. Absent obstacle slots stay zero. | Unscaled, target and hand positions varied ten times less than joint angles and the policies ignored them. Scaling adds no information and is the same for every arm. | `Config.normalize_obs`, `ReachEnv._obs` |
| 18 | **Reward gains a progress term**, `w_progress × (distance closed this tick)`, with `w_progress = 100` per metre. | With `-distance` alone the reward difference between a good and a bad action was small against the size of the value estimate. | `Config.w_progress` |
| 19 | **Budgets are counted in control ticks** (10 ms of robot time), not policy decisions. | Stays comparable if the policy rate changes. | `analysis/report.py` |
| 21 | **E2E commands 30 % of the joint speed limits at full action** (`e2e_scale = 0.3`). | The pilot gave E2E the same distance at every scale and far less joint-limit contact at 0.3; 0.3 also gives about the same top hand speed as the task-space arms' 0.5 m/s cap. Chosen as the setting kindest to the baseline. | `Config.e2e_scale` |
| 20 | **H4 (latency) is no longer preregistrable.** It is reported as a measurement. | Latency numbers were seen during development (the 2026-11-06 smoke and the 2026-11-14 field rollouts) before any seal. | — |

Caveat on 14–18: they were chosen by looking at pilot learning curves, mostly of TS-DLS. They
are frozen before the campaign and identical across arms, but they were not tuned per arm
and E2E was not given a separate search.

## 2026-12-01 — keeping the learning process

| # | Decision | Why | Where |
|---|---|---|---|
| 22 | **Every training run keeps its learning process with standard tools**: TensorBoard event files (SB3's `tensorboard_log` plus `episode/*` and `eval/*` metrics), SB3 `CheckpointCallback` every 10k decisions, and a video of each checkpoint on held-out scenes 50000–50001. | Roy asked to keep each arm's learning process with well-known tools and save it to his Hugging Face. Checkpoints let any point of a curve be re-evaluated or watched later. | `scripts/train.py` |
| 23 | **One Hugging Face model repository per campaign**, `Appendix0/reactive-reach` by default, **private** unless `HUB_PUBLIC=1`. | Private until the results are checked; it can be made public with one click. The Hub renders the TensorBoard logs. | `scripts/push_hub.py`, `campaign.sh hub` |

## 2026-12-01 — pre-campaign arm review (approved by Roy)

| # | Decision | Why | Where |
|---|---|---|---|
| 24 | **The success bonus is paid only on success** (held for 0.5 s with no contact in the episode), the same definition the evaluation uses. | It was paid on "held", so the unconstrained arms were trained on a looser goal than they are scored on. | `ReachEnv._tick`, test `test_success_bonus_is_paid_only_on_success_as_evaluated` |
| 25 | **H1's primary measure is end-of-training success, paired by scene** (200 held-out scenes, success averaged over seeds, bootstrap over scenes). Ticks to 50 % and 80 % are secondary. | Pilots stayed below 80 % at 60k decisions; a first-to-80 % test would likely censor every seed. | `analysis/report.py` (`paired`), BLUEPRINT §9 |
| 26 | **Field-QP is described as a straight-line field**, closest to Lee 2025's linear baseline, not its path-optimised method. | Trap results can only speak to the field actually built. | BLUEPRINT §3–4, §9; `control/field.py` |
| 27 | **The report now reads the trap and robustness phases.** | An earlier edit that added them never landed (a command was refused), so `campaign.sh traps` and `robust` wrote results nothing read. Found while applying 25. | `analysis/report.py` |

## Open before preregistration

- Frozen as code defaults at this commit: `policy_repeat` 4, `normalize_obs`, `w_progress` 100, γ 0.96, entropy start 0.1, `e2e_scale` 0.3, `dls_lambda` 0.01, `horizon` 0.1 s, `margin` 0.03 m, `w_collision` 1, `w_smooth` 0.005, bonus 5 (on success only, decision 24). The preregistration should cite the commit and `Config().digest()`.
- Campaign budget proposed, not sealed: 100k decisions (400k control ticks) per run, seeds 0, 1, 2, about 56 min per run at 30 decisions/s.
- Trap scenes (tier 3): `scenes/traps_v1.json` is frozen (10 scenes, witnesses logged). No controller has been run on it.
