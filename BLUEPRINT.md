# Structure vs End-to-End in Reactive Control — Project Blueprint

v0.8, 2026-12-01. W1 began 2026-11-12. Repo: `reactive-reach`.
**Hard limit: 3 weeks. A focused study, not a paper.**
Audience: RL, robot-learning and control labs. The first application is RoPhi Lab
(Yonsei AI). Lab-specific framing lives only in §15.
Status: Codex reviewed v0.1–v0.3 (Dispatch ae66722b, a44049eb, da5d5a6b). v0.4
applied the final review. v0.5 reframes the problem generally and renames the arms
by mechanism, with no change to the experiment. v0.6 states one primary objective
with a cut order, drops the "edge" claim, replaces lab-specific justifications with
general ones, splits H1 and moves the trap work to W2. v0.7 records the experiment as
built (next section). v0.8 applies the pre-campaign arm review: the success bonus
follows the success definition, H1's primary measure is end-of-training success paired by
scene, and Field-QP is named for what it is (a straight-line field). Not a preregistration. H1–H3 are sealed (`/preregister`) before
the comparison runs.

## As built (2026-11-14)

The code now exists and departs from the plan below in these ways. Each is explained in
[docs/DECISIONS.md](docs/DECISIONS.md); where this section and a later one disagree, this one is current.

| Plan | As built | Why |
|---|---|---|
| One 100 Hz loop for policy and lower layer | **Policy at 25 Hz, lower layer at 100 Hz** (a command is held for 4 control ticks) | at 100 Hz no arm learned in pilots; also the rate structure of the source papers |
| Reward: −distance − collision − smoothness + bonus | adds a **progress term** (100 × metres closed per tick) | the per-step signal was too weak against the value scale |
| Raw observations | **fixed-constant scaling** of every observation | unscaled, policies ignored target position |
| SAC defaults | γ 0.96 per decision (1 s horizon), entropy coefficient starts at 0.1 | pilots p1–p4 |
| Own CS285 SAC, gated against SB3 | **Stable-Baselines3 SAC for every arm** | the own implementation is not on the build machine; the gate has not run |
| Budget ≤ 200 k steps per run | **100 k decisions = 400 k control ticks** (4,000 s of robot time) per run, proposed | measured 30 decisions/s per run; 9 runs ≈ 3 h on three cores |
| Contact handling unspecified | contact **does not end** the episode; it costs reward and voids success, and the success bonus is paid only on success (held with no contact) | ending on contact would reward crashing under a −distance reward; a bonus paid on "held" would train the unconstrained arms on a looser goal than they are scored on |
| H1: first arm to 80 % success | **H1: higher end-of-training success, paired by scene**; ticks to 50 % / 80 % are secondary | pilots stayed below 80 % at 60 k decisions, so a threshold test would likely censor every seed |
| Field-QP = the 2025 paper's field | **Field-QP is a straight-line, speed-profiled attractor** (closest to the 2025 paper's linear baseline), not its path-optimised field | trap results can only speak to a straight-line field |
| H4 as a sealed hypothesis | **H4 is a reported measurement** | latency was observed during development, before any seal |
| Trap rule + witnesses in W2 | **done**: `scenes/traps_v1.json`, 10 scenes, no controller run on it | — |

State: environment, constraint layer, field arm, 22 tests, training/evaluation/campaign
scripts and the report generator are committed. Latency and scaling are measured
(`results/latency_aarch64_n1_idle/` and `_loaded/`). **No comparison run exists.** Pilot runs (seed 999)
were used only to make training work and are listed in the decision log.

---

## 0. The problem

A robot reacting to a moving target has to respond every control tick **and** never
violate joint limits or hit obstacles. Two families of controllers trade these off:

- **End-to-end learning** learns everything, kinematics included. It gives no
  constraint guarantee and needs more data.
- **Model-based control** (fields, QPs) guarantees constraints and is fast, but is
  myopic: it stalls in local minima such as obstacles between the arm and the target.

A growing line of work puts a **learned policy on top of an optimisation-based
constraint layer**: task-space RL + joint-space QP, safety filters, geometric
fabrics. That raises three questions, each of which matters beyond any single paper:

1. **Attribution.** When the structured controller wins, is it the change of
   action space or the constraints?
2. **Myopia.** Does a learned upper layer actually escape the local minima of the
   hand-designed one?
3. **Deployment cost.** The constraint layer solves an optimisation **every control
   tick, on a CPU, on the real robot**. Papers train it on GPUs in parallel and
   rarely report solve time. Does it fit the control budget, at the tail, and where
   does it stop fitting?

## 1. Objective and questions

**Primary objective.** In one controlled MuJoCo experiment, measure **what a
constraint layer between a learned policy and the joints buys (learning speed,
safety) and what it costs (CPU time per control tick).**

Everything else supports that statement. Priority, cut from the bottom:

| Tier | Work | Why it is here |
|---|---|---|
| **Core** | E2E / TS-DLS / TS-QP comparison (efficiency, safety) + per-tick latency on 7-DoF rollouts | the benefit and the cost |
| 2 | latency scaling sweeps (DoF, rows) | where the cost grows; cheap, needs no RL |
| 3 | trap scenes: TS-QP vs Field-QP | does learning beat a straight-line hand-designed upper layer |
| 4 | robustness tests, x86 host, warm-start sweep | breadth |

| Q | Answered by |
|---|---|
| Q1 Efficiency and safety. How much comes from the controller contrast (E2E→TS-DLS), how much from the constraints (TS-DLS→TS-QP)? | E2E vs TS-DLS vs TS-QP |
| Q2 Does RL escape the local minima of a straight-line field? | TS-QP vs Field-QP on frozen trap scenes |
| Q3 Per-step latency (p50 **and** p99) vs DoF and constraint count | latency study, no RL needed |

## 2. What this project demonstrates

| Claim to a reader | Evidence in the project |
|---|---|
| **Can build in MuJoCo**, not just run a gym env | own gymnasium env on the Menagerie Panda; collision model and distance gradients; moving obstacles; push/delay perturbations; synthetic MJCF chains |
| **Can implement and run an ML experiment end to end** | own SAC (CS285) gated against SB3; controlled multi-arm comparison; 3 seeds with per-seed curves; provenance for every run |
| **Can define an important problem and test it honestly** | §0 questions; confound handled by a matched arm; trap set frozen independently of results; preregistered hypotheses; negative results reported |

Skills trained:

| Skill | Where |
|---|---|
| Differential kinematics: Jacobians, damped least squares, null space | TS-DLS, QP builder (`control/`) |
| QP formulation: objective, linearised constraints, slack, infeasibility | `control/qp.py` (QP-based IK, a common first task for robotics-lab interns) |
| Collision geometry: signed distances and gradients | sphere model, distance Jacobians |
| Reactive control: velocity fields, feed-forward, local minima | Field-QP (`control/field.py`) |
| MuJoCo modelling: MJCF, actuators, PD, substeps | env, synthetic chains |
| Off-policy RL engineering: SAC, replay, reward design, action spaces | E2E / TS-DLS / TS-QP training, SB3 gate |
| Experimental design: confounds, paired evaluation, preregistration | §4, §7, §9 |
| Real-time measurement: tail latency, core pinning, noise floors | §8 |
| Reproducible research: run provenance, honest negatives | `runs/`, write-up |

## 3. Prior work and positioning (verified to exist 2026-11-06)

- **Action spaces for manipulation RL.** Aljalbout et al. (arXiv 2312.03673; 250+
  agents, 13 action spaces) found Cartesian spaces explore better in simulation and
  joint-velocity spaces transfer best sim-to-real. Martín-Martín et al., VICES
  (IROS 2019, arXiv 1906.08880), propose task-space impedance as an RL action space.
  **This is why TS-DLS exists.**
- **Learned policy + constraint layer.** The closest instance is Lee et al. 2026
  (arXiv 2605.03363): PPO task-space policy + joint-space QP on a 7-DoF arm with a
  20-DoF hand. It grew out of Lee et al. 2025 (arXiv 2509.01044), a hand-designed
  task-space field + the same QP. Geometric fabrics (Van Wyk et al., arXiv
  2405.02250; DextrAH-G, arXiv 2407.02274) are an alternative structured, safe action
  space (discussion only). CBF/QP safety filters on manipulators are related context
  (e.g. arXiv 2211.11391).
- **Local minima of reactive fields.** Khatib 1986 (potential fields). Huber et
  al. 2023 (concave obstacles via rotated dynamics) is a model-based answer to Q2.
- **Real-time QP.** DAQP (Arnström et al., IEEE TAC 2022, arXiv 2103.16236), OSQP
  (Stellato et al. 2020), the solver review by Dinh (arXiv 2510.21773). The review is
  general and does not study a QP inside an RL action loop.

**Gap this fills:** a controlled, small-scale test of the learned-policy +
constraint-layer pattern that (i) separates the action-space change from the
constraints, (ii) checks the myopia claim on frozen scenes, and (iii) measures
per-tick CPU cost, which the closest instance does not report.

### Mapping to the closest instance (Lee et al.)

| | Lee 2025 | Lee 2026 | **Here** |
|---|---|---|---|
| Upper layer | path-optimised field (obstacle-avoiding fingertip paths) | PPO, 4096 IsaacLab envs | SAC (CPU, sample-efficient); Field-QP is a straight-line field, closest to Lee 2025's *linear* baseline |
| Action | — | 6-D palm twist | 3-D EE linear velocity |
| QP | ‖ẋ_des − Jq̇‖² terms | ‖tracking‖² + λ‖q̇‖² | same as 2026 |
| Constraints | d + (∂d/∂q)q̇H ≥ ε; q_min ≤ q+q̇H ≤ q_max; \|q̇\| ≤ q̇_max | same | same + obstacle velocity in the collision row (§5) |
| Solver | OSQP | GPU IPM (CusADi); OSQP in MuJoCo | DAQP / quadprog / OSQP |
| Rates | 100 Hz plan / 500 Hz control | 100 Hz policy / 500 Hz QP | one 100 Hz loop; latency judged vs 10 ms and 2 ms |
| Solve time | not reported | not reported | **measured** |

For context, not as targets: on five-finger grasping, Lee 2026 reports
end-to-end 13.2 %, single-agent hierarchy 80.9 %, multi-agent 81.4 % (Table II).
TS-QP beating E2E here would confirm a known direction. The new parts are Q1's
split, Q2 and Q3.

## 4. Conditions (framework)

```
             upper layer (where to go)        lower layer (how to move)                 low level
E2E      : SAC ─ 7-D q̇ ──────────────────── clip to q̇_max ──────────────────────┐
TS-DLS   : SAC ─ 3-D v_ee ─── damped LS: q̇ = Jᵀ(JJᵀ+λI)⁻¹v ──────────────────────┤
TS-QP    : SAC ─ 3-D v_ee ─── QP: min‖Jq̇−v‖²+λ‖q̇‖² s.t. limits, collisions ────┼─► q_target += q̇·dt ─► PD ─► MuJoCo
Field-QP : field(target, v_target) ─ same QP as TS-QP ───────────────────────────┘
```

| Arm | Upper layer outputs | Joint command from | Learns |
|---|---|---|---|
| **E2E** end-to-end | 7-D q̇ | policy (clipped) | yes |
| **TS-DLS** task space, unconstrained | 3-D v_ee | damped least squares | yes |
| **TS-QP** task space + constraint layer | 3-D v_ee | joint-space QP | yes |
| **Field-QP** straight-line field + constraint layer | 3-D v_ee | joint-space QP | no |

**Controls that make the comparison interpretable:**
- Shared across arms: observation, reward, SAC hyper-parameters, network, step
  budget, seeds, low level.
- **TS-DLS and TS-QP share command scaling and λ.** With no active constraint, the
  QP's solution *is* the damped least-squares solution. A unit test checks they give
  the same q̇ on constraint-inactive states. TS-DLS vs TS-QP then isolates the constraints.
- **Critic sees the raw policy command in every arm.** The projection (clip / DLS /
  QP) is treated as part of the environment. The executed q̇ is logged for all arms.
- **Smoothness penalty in common physical units:** ‖Δq̇_executed‖² (rad/s) for
  every arm, never on the raw action.

E2E→TS-DLS is a **contrast between two controllers**: it changes action coordinates,
velocity mapping and clipping together, and is described as such, not as a pure
"action-space effect". TS-DLS→TS-QP estimates the added constraints under a matched
mapping. **Stated limitation:** with no QP-filtered E2E arm, we cannot say whether
constraints help a joint-action policy equally.

Field-QP has **no repulsive term and no path planning**: it points the hand straight at
the target with a speed profile, and the constraint layer owns obstacle avoidance. So
Field-QP and TS-QP differ in exactly one thing: a straight-line hand-designed versus a
learned upper layer. The field gets target-velocity feed-forward because a pure attractor
lags any moving target by construction, which would make it a strawman.

**Field-QP is not the Lee 2025 method.** That paper's field comes from a path optimisation
that routes each fingertip around obstacles; ours is closest to its *linear* baseline, which
it reports failing where the path-optimised field succeeds. Trap results (Q2, H3) therefore
speak only to a straight-line field and must not be described as beating the 2025 method.

## 5. Task

- Robot: Menagerie `panda_nohand.xml`, 7-DoF. Physics 500 Hz, lower layer 100 Hz, policy
  25 Hz, episode 8 s.
- Target: random linear-bounce trajectory, speed U(0, 0.15) m/s.
- Success: EE within 2 cm of target for 0.5 s (this ends the episode) with no
  robot-obstacle contact at any physics substep of the episode.
- **Obstacles: at most 2 spheres in every scene.** r 4–8 cm, half moving ≤ 0.1 m/s.
  Fixed encoding: 2 slots × (centre, velocity, radius, present-flag). Policy and QP
  see the same obstacles.
- Robot collision model: ~2 spheres per link, analytic distances. Self-collision out of scope.
- Observation (same for all arms): q, q̇, p_ee, p_target, v_target, obstacle slots,
  previous executed q̇.
- Reward (same for all arms): −distance − w_c·collision − w_s‖Δq̇_exec‖² + success
  bonus. Weights fixed on a pilot, then frozen.
- **Collision row with obstacle motion.** With n the outward normal from obstacle to
  robot point: d + H·nᵀ(J_p q̇ − v_obs) ≥ ε − s, s ≥ 0. Unit test: an approaching
  sphere where the static row passes but the relative-motion row detects danger.
- QP infeasibility (smoke: 2/2000 random states): collision rows get a heavily
  penalised slack s.
- **Three counts, kept separate:** (i) simulator contacts at **physics substeps**
  (ground truth for "collision"), (ii) slack above a declared tolerance, (iii)
  solver failures. H2 is judged on (i).

## 6. Robustness

Zero-shot, train nominal → test perturbed: push on a link (30 N, 0.1 s), target
speed 0.3 m/s, actuator delay 2 steps. Report success and tracking error.

## 7. Trap scenes (Q2, tier 3), frozen before training

- **Evaluation set:** ~10 scenes from a **frozen geometry rule** (e.g. target behind a
  2-sphere pair whose gap is narrower than the forearm sphere), drawn from fixed
  parameter ranges and seeds. **Not selected by whether Field-QP fails.**
- **Static:** target and obstacles frozen for this diagnostic. Motion is tested elsewhere.
- Each scene has an **independent collision-free witness** (offline joint-space RRT,
  ~100 lines), time-parameterised under velocity limits, within 8 s + 0.5 s hold.
  Scenes without a witness are replaced by the rule. **Timeouts and replacements are logged.**
- **All outcomes kept**, reported **paired per scene** (scene × arm table).
- Hand-picked stall scenes are **illustrations only**, never scored.

## 8. Latency study (Q3)

Runs without RL. Results: `results/latency_aarch64_n1_idle/REPORT.md` (idle host) and
`results/latency_aarch64_n1_loaded/REPORT.md` (measured
with three other cores busy training). Three timing classes,
kept separate:

1. **Field-QP controller step** (no network): obs → QP build → solve.
2. **TS-QP end-to-end step**: obs → policy inference → QP build → solve.
3. **Synthetic-chain scaling**: QP build + solve only.

- Classes 1–2 timed over **whole rollouts, failures included** (≥ 10⁴ steps).
- Report p50, p99, max, % of steps over budget. A budget is one loop period: 10 ms
  (this project's 100 Hz loop), with 2 ms (500 Hz) and 1 ms (1 kHz) drawn as
  stricter lines to show headroom for faster loops.
- **Solve time and build time are reported separately.** The build is Python here
  and would be compiled on a robot, so the solver time is the number that transfers.
- **Not an edge-hardware claim.** The ARM host is a datacentre VM (Neoverse-N1) on
  shared hardware. Results say what the QP costs on a CPU core, not on an embedded board.
- Solvers: DAQP, quadprog, OSQP.
- Scaling (timed path: Python build + solve, per solver), **two one-factor sweeps**:
  DoF 7 / 14 / 28 at fixed rows; rows 10 / 50 / 150 / 300 at fixed DoF. Full grid
  only if time allows.
- **Deadline claims use paired per-tick timings** (build + solve on the same tick).
- **If p99 never crosses a budget, report the observed range. No extrapolated crossing.**
- Hygiene: `taskset` pinning, idle noise floor, versions + host in every result file.
- **Priority:** 7-DoF ARM rollouts first (core). Cut order in §1.

### Smoke result already in hand (`bench/results/smoke_arm_20261106.txt`)
Component timing only, 7-DoF Panda, 30 rows, 2000 random states, cold start,
Neoverse-N1, one shared VM:

| | p50 | p99 | max |
|---|---|---|---|
| build (Python) | 206 µs | 241 µs | — |
| DAQP | 22 µs | 45 µs | 332 µs |
| quadprog | 45 µs | 72 µs | 238 µs |
| ProxQP | 53 µs | 116 µs | 360 µs |
| OSQP | 889 µs | 990 µs | 3293 µs |

Leads, not claims: 7-DoF fits easily. Solver choice matters ~40×. OSQP has a tail
over 2 ms. The Python build (206 µs, on **one repeated state**) exceeds DAQP's solve
but is well below OSQP's. The two are unpaired. W1 rollout timing replaces this.

## 9. Hypotheses (sealed before the comparison runs)

- **H1 (primary):** at the end of training, TS-QP has a higher success rate than E2E on the
  200 held-out evaluation scenes (seeds 100000–100199). Per scene, success is averaged over
  each arm's 3 seeds; the test statistic is the mean paired difference over scenes with a
  95 % bootstrap interval over scenes. H1 holds if the interval lies above zero.
- **Secondary:** control ticks to 50 % and to 80 % success on the 30 learning-curve scenes;
  seeds that never reach a level are **censored at the budget** ("not reached").
  Individual seed curves are always shown.
- **E1 (exploratory, not a hypothesis test):** how the E2E→TS-QP gap splits between
  E2E→TS-DLS and TS-DLS→TS-QP. Three seeds cannot test this, so it is reported
  descriptively.
- **H2:** TS-QP and Field-QP have ~0 episodes with robot-obstacle contact at any physics
  substep; E2E and TS-DLS do not. (Joint limits: the QP arms keep 0.05 rad from every limit
  by construction, so the joint-limit count is reported but is not evidence for H2.)
- **H3 (tier 3, dropped with the trap scenes if they are cut):** On the frozen static
  trap set, TS-QP succeeds on more scenes than Field-QP, the straight-line field (paired by
  scene, success averaged over TS-QP's seeds).
- **M4 (measurement, not a sealed hypothesis; was H4):** on the timed path (§8), how QP
  time grows with DoF (rows fixed) and with rows (DoF fixed), and whether 7-DoF rollouts
  stay within 2 ms at p99 with an active-set solver. The first measurement did **not**
  show super-linear growth of solve time in the swept range.

"E2E wins somewhere" is a valid outcome. For example, a 3-D task-space action cannot
choose the elbow posture, so TS-QP may stall where E2E routes around.

## 10. Evaluation (3-week size)

- Efficiency: success vs env steps, **3 seeds**, ≤ 200 k steps per run, mean ± 95 %
  bootstrap CI. No claims beyond what 3 seeds support.
- Safety: the three counts in §5.
- Robustness: §6. Traps: §7.

## 11. Implementation

```
reactive-reach/
  envs/reach_env.py     gymnasium env, scene sampler, frozen trap rule, perturbations
  envs/witness.py       joint-space RRT witness for trap scenes
  control/qp.py         one QP builder (TS-QP, Field-QP)
  control/dls.py        TS-DLS;  control/field.py  Field-QP's field
  scripts/              train.py (SB3 SAC), rollout.py (evaluation + per-tick timing),
                        campaign.sh, latency.sh, make_traps.py
  bench/                qp_latency_smoke.py, chains.py, noise_floor.py
  analysis/report.py    curves, outcome tables, latency and scaling figures
  scenes/traps_v1.json  frozen trap set with witnesses
  tests/                DLS == QP on inactive constraints; approaching sphere; distance gradients
  runs/<arm>/<seed>/    git SHA, config, versions, host (gitignored)
```

- Installed and working on aarch64: mujoco 3.17.0, mink, qpsolvers (daqp, osqp,
  proxqp, quadprog). Menagerie Panda in `third_party/`.
- mink is a cross-check for the QP builder only. The experiment QP stays explicit.
- **SAC gate (≤ 1 day):** own SAC vs SB3 SAC, one seed each on an E2E pilot. If they
  disagree materially, use SB3 for all arms and note it. *Not run yet; SB3 is used.*
- **Time a real TS-QP pilot before committing the 9 runs** (3 learned arms × 3 seeds).
  It pays a QP every step, so it is the slowest arm. If the runs don't fit two
  nights, cut steps, not arms.

## 12. Three-week plan

| Week | Deliverable | Gate |
|---|---|---|
| **W1** (11/12–11/18) | env, QP builder + tests, TS-DLS mapping, Field-QP on moving targets; per-tick rollout timing on ARM (Field-QP, and TS-QP with an untrained policy) | DLS==QP and approaching-sphere tests pass; Field-QP reaches moving targets |
| **W2** (11/19–11/25) | SAC gate; TS-QP pilot timed; reward frozen; trap rule + witnesses frozen (tier 3); **`/preregister` + `/preflight`**; 9 runs; chain scaling sweep | runs complete with provenance; trap set frozen before preregistration, or dropped |
| **W3** (11/26–12/02) | core analysis first; then trap eval and robustness if time; figures, 2–4 page write-up, public README, per-lab emails | every number traces to a run |

Out of scope (binding): grasping, GPU/MJX, 500 Hz split, 6-D action, QP-filtered E2E arm, >2 obstacles.

**Successor projects (not this one):** the same benefit-against-cost question on GPU
(a batched QP inside parallel simulation for training, and GPU solve cost at
deployment); grasping; a QP-filtered E2E arm.

## 13. Risks

| Risk | Mitigation |
|---|---|
| E2E never learns | report it (prior work reports the same direction); shared target-speed curriculum |
| Trap rule yields no real traps | still report paired outcomes. "The field rarely stalls under this rule" is itself the answer to Q2 |
| Own SAC bug | 1-day SB3 gate |
| TS-QP training too slow on CPU | pilot timed first; reduce steps, keep arms |
| Noisy p99 on shared VMs | pinning, noise floor, many samples, "indicative" wording |

Before the write-up: `/validate-bib`, then `/verify-claims`. Only abstracts of
Aljalbout and Dinh have been read so far.

## 14. Deliverables (identical for every lab)

- Public repo: env, controllers, tests, one-command reproduction of each figure.
- 2–4 page report with two headline items: **the arm table** (efficiency, safety;
  traps and robustness if completed) and **the latency figure** (per-tick p99 on
  rollouts; scaling vs DoF and vs rows, with budget lines).

## 15. Per-lab framing (only this section changes per application)

| Lab type | Lead with | One-line framing |
|---|---|---|
| **RoPhi** (learning + physics/optimisation/control) | arm table + latency figure | "I adapted your field → RL+QP hierarchy to Panda reaching, separated the controller contrast from the constraint effect, and measured per-tick QP cost on CPU." |
| RL / robot-learning labs | arm table (Q1) | "A controlled test of where structure helps an RL policy: action space vs constraint layer, with preregistered hypotheses." |
| Control / optimisation labs | traps (Q2) + latency (Q3) | "When does a learned upper layer beat a reactive field, and what does the per-tick QP cost at the tail?" |
| Systems / embedded / deployment labs | latency figure (Q3) | "Tail latency of optimisation-in-the-loop control on ARM vs x86, and where it leaves the budget." |
| Simulation / MuJoCo-centric labs | env + reproducibility | "A from-scratch MuJoCo env with moving obstacles, perturbations and a frozen evaluation set, fully reproducible." |

Tone everywhere: reproduction-first and humble. Results are what they are.

## 16. Schedule

- W1 starts **2026-11-12**. W3 ends 2026-12-02, one week before discharge (2026-12-09).
- Emails go out after W3 by default.
