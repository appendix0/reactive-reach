# Reactive Reach — Project Blueprint (DRAFT v0.1, 2026-11-06)

Target: RoPhi Lab (Robotics & Physical AI), Prof. Yonghyeon Lee, Yonsei AI.
Status: **draft for Roy + Codex review. Not a preregistration.** H1–H5 are sealed
separately (`/preregister`) before the first training run.

---

## 0. One-paragraph pitch

A small, controlled reproduction of the lab's own research line, from the
hand-designed task-space velocity field + joint-space QP (Lee et al. 2025) to RL
task-space planning + QP (Lee et al. 2026), on a reactive reaching task with
the Franka Panda in MuJoCo. It asks one question those papers leave open:
**what does the per-step QP cost on a CPU at deployment time, and where does
it stop fitting the control budget?** The 2026 paper parallelises the QP on GPU
for training and reports **no solve-time numbers**. On a real robot the QP runs
once per control tick on a CPU.

## 1. Question

> What does the model-based split (task-space policy + joint-space QP) buy over
> end-to-end RL, what does it cost, and is the per-step optimisation affordable
> on edge CPUs?

Decomposed so that each answer is attributable:

| Q | Question | Answered by |
|---|---|---|
| Q1 | Is the gain from the **task-space action space** or from the **QP constraint layer**? | 2×2 factorial (§3) |
| Q2 | Does learning fix the field's local minima (2025 paper's stated limitation)? | B vs C on trap scenes |
| Q3 | Robustness under disturbances it was not trained on | perturbation suite (§5.3) |
| Q4 | Per-step latency (median **and** p99/max) and how it scales with DoF and constraints | latency study (§6), independent of RL |

## 2. Source papers: what we copy, what we change

| | Lee et al. 2025 (arXiv 2509.01044) | Lee et al. 2026 (arXiv 2605.03363) | **This project** |
|---|---|---|---|
| Upper layer | Hand-designed field (path-opt fingertip field, speed profile) | PPO, multi-agent (arm/hand), IsaacLab 4096 envs | SAC (own CS285 impl., cross-checked vs SB3) |
| Action | — | 6-D palm twist (+ fingertip vels) | 3-D EE linear velocity (6-D as ablation) |
| QP objective | weighted ‖ẋ_des − Jq̇‖² terms | ‖tracking‖² + λ‖q̇‖² | same as 2026 |
| Constraints | Γ+(dΓ/dq)q̇H ≥ ε; q_min ≤ q+q̇H ≤ q_max; |q̇| ≤ q̇_max | same form | same form, + optional obstacle-velocity term |
| Solver | OSQP | custom IPM (CusADi, GPU); OSQP in MuJoCo validation | DAQP / quadprog / ProxQP / OSQP compared |
| Rates | plan 100 Hz, control 500 Hz | policy 100 Hz, QP 500 Hz | policy+QP 100 Hz in training; latency judged vs 10 ms and 2 ms |
| Task | grasping, 15-DoF arm-hand | dexterous grasping, 7+20 DoF | **reaching**, 7-DoF Panda, moving target, moving spheres |
| Solve time reported | no | **no** | **yes: the contribution** |
| Admitted limits | local minima in narrow passages; fails moving targets (no prediction) | rank-deficient fingers; thin/slippery objects | — |

The 2026 paper already shows end-to-end losing badly (5F success 13.2 ± 12.8 %
vs 81.4 ± 3.3 %). **So "B beats A" is a replication, not a finding.** What we
add is the attribution (Q1), the trap test (Q2) and the cost (Q4).

Fidelity note: the 2025 field has **no explicit repulsive term**. Obstacles enter
only as QP constraints (and in its path optimisation). C follows that, so the
draft's "target attraction + obstacle repulsion" field becomes the C-rep ablation only.

## 3. Conditions: 2×2 factorial + non-learning reference

Same task, reward, SAC hyper-parameters, network, env-step budget, seeds, and
the same low-level joint interface (q̇ → integrated position target → Menagerie
PD actuators) for every arm.

| | No constraint layer | Joint-space QP layer |
|---|---|---|
| **Joint action (7-D q̇)** | **A**: end-to-end. q̇ clipped to q̇_max; joint-limit + collision penalties in reward | **A+F**: same policy output, then QP *safety filter* min ‖q̇ − q̇_π‖² s.t. constraints |
| **Task action (3-D v_ee)** | **B0**: damped pseudo-inverse q̇ = J⁺v (no constraints) | **B**: the 2026 structure, QP min ‖Jq̇ − v‖² + λ‖q̇‖² s.t. constraints |

- **C** (no learning): v_des = speed-profiled attractor to target (2025 profile)
  **+ target-velocity feed-forward** (fixes the 2025 moving-target failure, so C
  is a fair baseline rather than a strawman) → same QP as B.
- Ablations if time allows: C-rep (add a repulsive term), B6 (6-D twist), C-noFF.

Why this matters: Aljalbout et al. 2023 (arXiv 2312.03673, 250+ agents, 13 action
spaces) found Cartesian action spaces explore better in simulation, and
joint-velocity spaces transfer best sim-to-real. A plain A-vs-B comparison
cannot separate "task space explores better" from "QP enforces constraints".
The factorial can. The main effect of the action space comes from (A, A+F) vs
(B0, B), and the main effect of the QP from (A, B0) vs (A+F, B).

For A+F and B the critic is trained on the **executed** (post-QP) action, logged
alongside the raw action. This is a known subtlety for safety-filtered RL. We
state it and do not tune it per arm.

## 4. Task and environment

- **Robot:** `mujoco_menagerie/franka_emika_panda/panda_nohand.xml` (7-DoF, `general`
  position actuators with PD gains). EE point = last body plus an offset.
- **Physics:** dt 2 ms (500 Hz), control 100 Hz (5 substeps). Episode 10 s = 1000 steps.
- **Target:** spawned in a reachable workspace box. Moves on a random trajectory
  (linear-bounce or circle), speed U(0, 0.15) m/s in training.
- **Success:** ‖p_ee − p_target‖ < 2 cm held for 0.5 s continuously, with no collision
  in the episode. The episode ends on success.
- **Obstacles:** 0–2 spheres, radius 4–8 cm. Each moves with p = 0.5 at ≤ 0.1 m/s.
- **Robot collision model:** 2–3 spheres per link (≈ 16–20 points), analytic
  sphere-sphere distances. Self-collision is not modelled (stated limitation).
  `mj_geomDistance` is used as a cross-check.
- **Observation (identical across arms):** q, q̇, p_ee, p_target, v_target, sphere
  centres/radii/velocities (zero-padded to 2), previous action.
- **Reward (identical):** −‖p_ee − p_target‖ − w_c·1[collision] − w_s‖a_t − a_{t−1}‖²
  − w_l·(joint-limit proximity), + success bonus. Weights are fixed once on C/A pilot
  runs and then frozen for all arms.
- **Trap set (H4):** a fixed, held-out set of ~20 scenes built so a greedy
  Cartesian attractor stalls: target behind a sphere pair with a gap smaller than
  the forearm, a "U" of 3 spheres, target directly behind a sphere along the EE
  approach line. C failing here is checked **before** training (a scene where C
  succeeds is not a trap).

## 5. Evaluation

### 5.1 Learning efficiency
Success rate vs environment steps. 5 seeds per learned arm (3 is the minimum if
compute runs short). Report IQM with stratified-bootstrap 95 % CIs (rliable
protocol, Agarwal et al. 2021). Budget: 300 k env steps per run (to be revised
once the pilot measures throughput).

### 5.2 Constraint violations (per episode)
joint-limit violations, collisions (count and penetration depth), QP infeasibility /
slack-activation events (A+F, B, C), velocity-limit violations.

**QP infeasibility (seen in the smoke: 2/2000 random states).** Collision rows
get a slack s ≥ 0 with a large penalty, so the QP is always feasible. Any s > 0
is logged as a violation event, never hidden.

### 5.3 Robustness (train nominal → test perturbed, zero-shot)
| Perturbation | Levels |
|---|---|
| Push on a link (impulse at random link, random direction) | 10, 30, 60 N for 0.1 s |
| Target speed beyond training | 0.25, 0.35 m/s |
| EE payload | +0.5, +1, +2 kg |
| Actuator delay | 1, 2, 3 control steps |
| Observation noise (Gaussian on q, p_target) | σ = 1, 3 mm / mrad |
| Obstacle count beyond training | 3, 4 spheres |

Metrics: success, tracking error, recovery time after a push, violations.
Caveat (stated up front): all arms share the same PD low level, which absorbs much
of a push or payload change, so differences may show only in tracking error
and recovery time, not success.

### 5.4 Steerability (cheap, distinctive, from the 2026 paper's claim)
Change the safety margin ε at test time without retraining (B, A+F, C). Does
behaviour change as commanded? A and B0 cannot do this, which is part of what
the structure buys.

## 6. Latency and scaling study (Q4, the differentiator)

Independent of RL. Can start in week 1.

**Measured per control step:** obs → policy inference (MLP, torch vs numpy/ONNX)
→ QP build (Jacobians, distances, assembly) → QP solve. Report p50, p99,
max, and the fraction of steps over budget, for 10⁴+ steps sampled from real C/B
rollouts, not random states.

**Budgets:** 10 ms (100 Hz policy rate), 2 ms (500 Hz QP rate used by both papers),
1 ms (1 kHz, Franka FCI rate; stretch).

**Factors:**
- Solver: DAQP, quadprog, ProxQP, OSQP (cold vs warm start). Also qpOASES / HPIPM if
  they install on aarch64.
- Build path: Python vs compiled (mink/C++ or a small C extension). Smoke shows the
  build costs ~10× the DAQP solve.
- DoF: synthetic MJCF chains with 7 → 14 → 21 → 30 → 50 DoF, plus real models where
  Menagerie has them (e.g. a 14-DoF bimanual model, a humanoid upper body).
- Constraint rows: collision points × obstacles, 10 → 500.
- Hardware: OCI Ampere Altra (Neoverse-N1, aarch64, 4 vCPU) vs x86 (Codespaces).
  Raspberry Pi 5 / Jetson as stretch.

**Output:** a heat map over (DoF × constraint rows) per solver, with the contour
where p99 crosses each budget. That contour is the headline figure.

**Measurement hygiene:** pin to an isolated core (`taskset`), disable turbo where
possible, report an idle-loop noise floor, record machine/solver versions with
every result file. Shared VMs make p99 noisy, so ARM-vs-x86 is indicative,
not a CPU benchmark.

### Smoke result already in hand (2026-11-06, `bench/results/smoke_arm_20261106.txt`)
7-DoF Panda, 30 inequality rows (8 body-origin points × 2 spheres + 14 joint-limit rows) + velocity bounds,
2000 random states, qpsolvers wrapper, cold start, Neoverse-N1:

| | p50 | p99 | max |
|---|---|---|---|
| build (Python) | 206 µs | 241 µs | — |
| DAQP | 22 µs | 45 µs | 332 µs |
| quadprog | 45 µs | 72 µs | 238 µs |
| ProxQP | 53 µs | 116 µs | 360 µs |
| OSQP | 889 µs | 990 µs | 3293 µs |

Reading (provisional, single run, shared VM): at 7-DoF the QP fits easily (H5's
"within budget" half). But **solver choice matters ~40×**, and OSQP, the solver both
papers name for MuJoCo, can exceed the 2 ms budget at the tail. The Python build
path, not the solve, dominates. These are leads for the real study, not claims.

## 7. Hypotheses (to be sealed by `/preregister` before first training run)

- **H1 (efficiency):** B reaches 80 % success in fewer env steps than A.
  Factorial prediction: most of the gap is the action-space main effect.
- **H2 (safety):** A+F, B, C have ~0 collisions/limit violations (bounded by slack
  events). A and B0 do not.
- **H3 (robustness):** B ≥ A on push/payload/delay tracking error. Expected small,
  see the §5.3 caveat.
- **H4 (traps):** C fails most trap scenes. B solves a significantly larger fraction.
- **H5 (cost):** QP time grows super-linearly in DoF × rows. 7-DoF stays within
  2 ms at p99 with an active-set solver. The budget is crossed at some measurable
  (DoF, rows) point.

What counts as "A wins" (a valid, reportable outcome): e.g. B's 3-D action cannot
choose the elbow posture and gets stuck where A routes around. The preregistration
must state, for each H, the test, the threshold, and what a null means.

## 8. Implementation

```
reactive-reach/
  envs/        reach_env.py (gymnasium), scenes.py (trap set), perturb.py
  control/     qp.py (single QP builder used by A+F, B, C), field.py (C), pinv.py (B0)
  agents/      sac.py (Roy's CS285 SAC), sb3_wrap.py
  bench/       qp_latency_smoke.py, latency_study.py, scaling_chains.py
  analysis/    curves.py (rliable), violations.py, latency_plots.py
  configs/     one YAML per arm; shared base.yaml
  runs/        <arm>/<seed>/ with git SHA, config, versions (gitignored data)
```

- Stack (verified installed on aarch64, 2026-11-06): mujoco 3.17.0, mink, qpsolvers
  with daqp/osqp/proxqp/quadprog. Menagerie Panda fetched by sparse clone.
- **mink:** use it for the C/B reference implementation and to cross-check our
  QP builder. The experiment QP stays our own explicit builder, so all solvers and
  the timing path are under our control.
- **SAC correctness gate:** Roy's CS285 SAC and SB3 SAC must reach matching
  performance on (i) Pendulum/HalfCheetah reference and (ii) arm C-env pilot,
  before any comparison run. If they disagree, SB3 is used and the
  discrepancy is reported.
- **Provenance:** each run directory records git SHA, config hash, package versions,
  hostname/CPU, seed. The analysis reads only these directories.

### Compute estimate (to be replaced by measurement in week 1)
5 learned arms (A, A+F, B0, B + SB3 check) × 5 seeds × 300 k steps. If SAC on CPU
does about 100–200 updates/s, one run takes ~0.5–1 h, so 25 runs take ~5–10 h on 3
parallel workers. Fits on this box. Multi-core x86 is more useful than GPU, as
the draft says.

## 9. Six-week plan

| Week | Deliverable | Gate |
|---|---|---|
| W1 | env + QP builder + C working; latency study v1 (solvers × 7-DoF, real rollouts) | C reaches moving target; trap scenes verified to trap C |
| W2 | SAC vs SB3 gate; A and B pilots; reward weights frozen; **preregistration sealed** | gate passed; `/preflight` GO |
| W3 | full factorial campaign (A, A+F, B0, B × 5 seeds) | runs complete, provenance intact |
| W4 | robustness + trap + steerability eval; scaling study (DoF × rows × hw) | x86 numbers collected |
| W5 | analysis, figures; honest negative results | each number traceable to a run (`/audit-reproducibility`) |
| W6 | 4–6 page report + repo README + short email to Prof. Lee | `/challenge` on headline claims |

Stretch: grasp a sphere with the Menagerie Panda hand. 500 Hz QP / 100 Hz policy
split. Pi 5 / Jetson numbers.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| A never learns (too hard) → comparison degenerate | curriculum on target speed shared by all arms; report as-is if still flat (that is the 2026 paper's finding too) |
| Reward tuned for one arm | weights frozen on pilot before campaign, same for all |
| Trap set isn't a trap | verified against C before training (W1 gate) |
| QP infeasible states | slack + logging (§5.2) |
| Own SAC bug contaminates results | SB3 gate (§8) |
| Latency noise on shared VM | core pinning, noise floor, many samples, report as indicative |
| Scope creep (grasping, GPU/MJX) | out of scope until W5 |

## 11. Related work to cite and position against (verified to exist 2026-11-06)

- Lee, Lin, Alexiev, Kim. *Hierarchical Reactive Grasping via Task-Space Velocity Fields and Joint-Space QP.* arXiv 2509.01044 (2025).
- Lee, Lee, Alexiev, Lin, Jeon, Kim. *Learning Reactive Dexterous Grasping via Hierarchical Task-Space RL Planning and Joint-Space QP Control.* arXiv 2605.03363 (2026).
- Aljalbout et al. *On the Role of the Action Space in Robot Manipulation Learning and Sim-to-Real Transfer.* arXiv 2312.03673. **Motivates the factorial.**
- Martín-Martín et al. *Variable Impedance Control in End-Effector Space (VICES).* IROS 2019, arXiv 1906.08880. Task-space action spaces for RL.
- Van Wyk et al. *Geometric Fabrics: a Safe Guiding Medium for Policy Learning.* arXiv 2405.02250 (2024); Lum et al. *DextrAH-G* arXiv 2407.02274. **The main alternative "structured safe action space"; discuss, do not implement.**
- Huber et al. 2023, avoidance of concave obstacles via rotation of nonlinear dynamics (cited in 2026 paper). Model-based answer to H4's trap problem.
- Khatib 1986, artificial potential fields (origin of attractor/repulsor fields and their local minima).
- Arnström, Bemporad, Axehill. *A Dual Active-Set Solver for Embedded QP (DAQP).* IEEE TAC 2022, arXiv 2103.16236.
- Stellato et al. *OSQP.* Math. Prog. Comp. 2020.
- Dinh. *Real-Time QP Solvers: A Concise Review and Practical Guide Towards Legged Robots.* arXiv 2510.21773 (2025). Closest prior on solver latency; general, no RL-in-the-loop study.
- Jeon et al. *CusADi* (2024). The GPU QP path the 2026 paper uses.
- Agarwal et al. *Deep RL at the Edge of the Statistical Precipice* (NeurIPS 2021). Evaluation protocol.
- Safety-filter RL / CBF-QP on manipulators (e.g. McIlvanna et al. arXiv 2211.11391). Context for A+F.

**To do before the report:** run `/validate-bib` then `/verify-claims` on the final
bibliography. Read the full text of Aljalbout and Dinh (only abstracts read so far).

## 12. Positioning for the email

"I reproduced your lab's field→RL+QP structure at small scale on reaching, separated
the action-space and constraint-layer effects, and measured what the per-step QP
costs on CPU." Humble, reproduction-first. One figure (the latency contour) and
one table (the factorial).

## 13. Open decisions for Roy

1. 3-D vs 6-D task-space action for B (draft: 3-D primary, 6-D ablation).
2. Is A+F core or optional? (draft: core; it is cheap and makes the factorial complete)
3. Policy/QP rate: single 100 Hz loop (draft) vs the paper's 100/500 Hz split (stretch).
4. Week-1 start date and the email deadline relative to discharge (2026-12-09).
