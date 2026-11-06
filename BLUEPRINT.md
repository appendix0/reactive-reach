# Reactive Reach — Project Blueprint (v0.4, 2026-11-06 — ready for W1 on 2026-11-12)

Target: RoPhi Lab (Robotics & Physical AI), Prof. Yonghyeon Lee, Yonsei AI.
**Hard limit: 3 weeks. A small reproduction plus a latency study, not a paper.**
Status: Codex reviewed v0.1, v0.2, v0.3 (Dispatch ae66722b, a44049eb, da5d5a6b);
v0.4 applies the final review. No further blueprint round planned. Not a preregistration. H1–H4 are sealed (`/preregister`)
before the comparison runs.

---

## 0. Pitch

A small reproduction of the lab's own research line, from the hand-designed
task-space field + joint-space QP (Lee et al. 2025) to RL task-space policy +
QP (Lee et al. 2026), on reactive reaching with the MuJoCo Panda. It adds one
question the papers leave open: **what does the per-step QP cost on a CPU, and
where does it stop fitting the control budget?** The 2026 paper runs the QP on
GPU for training and reports **no solve times**.

## 1. Question

> What does task-space RL + joint-space QP buy over end-to-end RL, what does it
> cost, and is the per-step QP affordable on edge CPUs?

| Q | Answered by |
|---|---|
| Q1 Efficiency and safety: structure vs end-to-end. How much is the controller contrast (A→P), how much the constraints (P→B)? | A vs P vs B |
| Q2 Does RL escape the field's local minima (2025 paper's stated limitation)? | B vs C on frozen trap scenes |
| Q3 Per-step latency (p50 **and** p99) vs DoF and constraint count | latency study, no RL needed |

For context, not as numerical targets: on five-finger grasping, the 2026 paper
reports end-to-end at 13.2 %, its single-agent hierarchy at 80.9 % and its
multi-agent hierarchy at 81.4 % success (Table II). We **adapt the lab's
hierarchy to Panda reaching**. B outperforming A would confirm a known direction.
The new parts are Q1's split, Q2 and Q3.

## 2. Skills this project trains (and where)

| Skill | Where in the project |
|---|---|
| Differential kinematics: Jacobians, damped least squares, null space | P and the QP builder (`control/`) |
| Formulating a QP: objective, linearised constraints, slack, infeasibility | `control/qp.py`. This is the lab interns' first task (QP-based IK). |
| Collision geometry: signed distances and their gradients | sphere model + distance Jacobians |
| Reactive control: velocity fields, feed-forward, local minima | C (`control/field.py`) |
| MuJoCo modelling: MJCF, actuators, PD, substeps | env, synthetic chains |
| Off-policy RL engineering: SAC, replay, reward design, action spaces | A / P / B training, SAC-vs-SB3 gate |
| Experimental design: controlled comparisons, confounds, paired evaluation, preregistration | §4, §6, §8 |
| Real-time systems measurement: tail latency, core pinning, noise floors | §7 |
| Reproducible research: provenance per run, honest negative results | `runs/`, write-up |

## 3. What we copy from the papers, what we change

| | Lee 2025 (2509.01044) | Lee 2026 (2605.03363) | **Here** |
|---|---|---|---|
| Upper layer | hand-designed field | PPO, 4096 IsaacLab envs | SAC (CPU, sample-efficient) |
| Action | — | 6-D palm twist | 3-D EE linear velocity |
| QP | ‖ẋ_des − Jq̇‖² terms | ‖tracking‖² + λ‖q̇‖² | same as 2026 |
| Constraints | d + (∂d/∂q)q̇H ≥ ε; q_min ≤ q+q̇H ≤ q_max; \|q̇\| ≤ q̇_max | same | same + obstacle velocity in the collision row (§5) |
| Solver | OSQP | GPU IPM (CusADi); OSQP in MuJoCo | DAQP / quadprog / OSQP |
| Rates | 100 Hz plan / 500 Hz control | 100 Hz policy / 500 Hz QP | one 100 Hz loop; latency judged vs 10 ms and 2 ms |
| Solve time | not reported | **not reported** | **measured** |

C follows the 2025 paper: **no repulsive term**, obstacles enter only as QP
constraints. We add target-velocity feed-forward, because the 2025 paper's
moving-target failure came from having no prediction, and C should not be a strawman.

## 4. Conditions (framework)

```
             upper layer                      lower layer                       low level
A  : SAC ─ 7-D q̇ ──────────────────────────── clip to q̇_max ──────────────┐
P  : SAC ─ 3-D v_ee ── damped LS: q̇ = Jᵀ(JJᵀ+λI)⁻¹v ─────────────────────┤
B  : SAC ─ 3-D v_ee ── QP: min‖Jq̇−v‖²+λ‖q̇‖² s.t. limits, collisions ───┼─► q_target += q̇·dt ─► Menagerie PD ─► MuJoCo
C  : field(target, v_target) ── same QP as B ─────────────────────────────┘
```

| Arm | Policy outputs | Joint command from | Learns |
|---|---|---|---|
| **A** end-to-end | 7-D q̇ | policy (clipped) | yes |
| **P** task space, no constraints | 3-D v_ee | damped least squares | yes |
| **B** RL + QP (2026) | 3-D v_ee | joint-space QP | yes |
| **C** field + QP (2025) | — | joint-space QP | no |

**Controls that make the comparison interpretable:**
- Shared across arms: observation, reward, SAC hyper-parameters, network, step
  budget, seeds, low level.
- **P and B share command scaling and λ.** With no active constraint, the QP's
  solution *is* the damped least-squares solution. A unit test checks that P and B
  give the same q̇ on constraint-inactive states. P vs B then isolates the constraints.
- **Critic sees the raw policy command in every arm.** The projection (clip / DLS /
  QP) is treated as part of the environment. The executed q̇ is logged for all arms.
- **Smoothness penalty in common physical units:** ‖Δq̇_executed‖² (rad/s) for
  every arm, never on the raw action, whose units differ per arm.

Why P: Aljalbout et al. (arXiv 2312.03673) found Cartesian action spaces explore
better in simulation, so A→B alone mixes "task space helps" with "QP helps".
A→P is the contrast between two controllers. It changes the action coordinates,
the velocity mapping and the clipping behaviour together, and is described as
such, not as a pure "action-space effect". P→B estimates the added constraints
under the matched task-space mapping.
**Limitation (stated):** with no QP-filtered A arm, we cannot say whether
constraints help a joint-action policy equally.

## 5. Task

- Robot: Menagerie `panda_nohand.xml`, 7-DoF. Physics 500 Hz, control 100 Hz, episode 8 s.
- Target: random linear-bounce trajectory, speed U(0, 0.15) m/s.
- Success: EE within 2 cm of target for 0.5 s, no collision.
- **Obstacles: at most 2 spheres in every scene, training and evaluation.** r 4–8 cm,
  half of them moving ≤ 0.1 m/s. Fixed encoding: 2 slots × (centre, velocity,
  radius, present-flag). Policy and QP see the same obstacles.
- Robot collision model: ~2 spheres per link, analytic distances. Self-collision out of scope.
- Observation (same for all arms): q, q̇, p_ee, p_target, v_target, obstacle slots,
  previous executed q̇.
- Reward (same for all arms): −distance − w_c·collision − w_s‖Δq̇_exec‖² + success
  bonus. Weights fixed on a pilot, then frozen.
- **Collision row with obstacle motion.** With n the outward normal from obstacle to
  robot point: d + H·nᵀ(J_p q̇ − v_obs) ≥ ε − s, s ≥ 0. Unit test: an approaching
  sphere where the static row (v_obs = 0) passes but the relative-motion row
  detects danger.
- QP infeasibility (smoke: 2/2000 random states): collision rows get a heavily
  penalised slack s.
- **Three counts, kept separate:** (i) simulator contacts at **physics substeps**
  (the ground truth for "collision"), (ii) slack above a declared tolerance, (iii)
  solver failures. Zero slack at a control tick does not bound collisions between
  ticks or under PD lag, so (i) is what H2 is judged on.

## 6. Trap scenes (Q2): frozen before training

- **Evaluation set:** ~10 scenes from a **frozen geometry rule**, e.g. a target behind
  a 2-sphere pair whose gap is smaller than the forearm sphere. Sampled from fixed
  parameter ranges and seeds. **Not selected by whether C fails.**
- **Trap scenes are static:** target and obstacles are frozen for this diagnostic.
  Motion is tested in the other evaluations. A snapshot witness then genuinely
  proves feasibility.
- Each scene gets an **independent collision-free witness trajectory** (offline
  joint-space RRT, ~100 lines), time-parameterised under the velocity limits and
  checked against the 8 s deadline + 0.5 s hold. Scenes without a witness are
  replaced by the rule, not by hand. **Witness timeouts and replacements are logged**,
  so the selection is reproducible.
- **All outcomes kept**, including C successes. Reported **paired per scene**
  (scene × arm table), so 10 scenes stay interpretable.
- Hand-picked scenes where C stalls are **illustrations only**, shown separately and
  never scored.

## 7. Latency study (Q3, the differentiator)

Runs without RL, in parallel during weeks 1–2. Three timing classes are kept separate:

1. **C controller step** (no network): obs → QP build → solve.
2. **B end-to-end step**: obs → policy inference → QP build → solve.
3. **Synthetic-chain scaling**: QP build + solve only.

- Classes 1–2 are timed over **whole rollouts, failures included** (≥ 10⁴ steps), not random states.
- Report p50, p99, max, % of steps over budget. Budgets: 10 ms (policy rate), 2 ms
  (papers' 500 Hz QP rate).
- Solvers: DAQP, quadprog, OSQP.
- Scaling (timed path: QP build + solve, Python, per solver): **two one-factor sweeps**,
  (a) DoF 7 / 14 / 28 at fixed rows, (b) rows 10 / 50 / 150 / 300 at fixed DoF, plus
  the full grid as a heat map only if time allows.
- **Deadline claims use paired per-tick rollout timings** (build + solve on the same
  tick), never components summed from different states.
- **If p99 never crosses a budget, report the observed range. Do not extrapolate a crossing.**
- Hygiene: `taskset` core pinning, idle noise floor, versions + host in every result file.
- **Priority:** real 7-DoF ARM rollouts first. Cut order if time is short:
  x86 second host → warm-start sweep → (only then) anything else. P is never cut for these.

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
over 2 ms. The Python build (206 µs, measured on **one repeated state**) exceeds
DAQP's solve but is well below OSQP's. Solves were on random states, so the two are
not paired. The rollout timing in W1 replaces this.

## 8. Hypotheses (sealed before the comparison runs)

- **H1:** B reaches 80 % success in fewer steps than A. Most of the gap appears
  in the A→P controller contrast. Seeds that never reach 80 % within budget are
  **censored at the budget** and reported as "not reached". Individual seed curves
  are always shown.
- **H2:** B and C have ~0 substep collisions and limit violations. A and P do not.
- **H3:** On the frozen static trap set, B succeeds on more scenes than C (paired per scene).
- **H4:** On the timed path (§7), QP time grows super-linearly in DoF (rows fixed)
  and in rows (DoF fixed). 7-DoF Panda rollouts stay within 2 ms at p99 with an
  active-set solver.

"A wins somewhere" is a valid outcome. For example, B's 3-D action cannot choose
the elbow posture, so B may stall where A routes around.

## 9. Evaluation (3-week size)

- Efficiency: success vs env steps, **3 seeds**, ≤ 200 k steps per run, mean ± 95 %
  bootstrap CI. No claims beyond what 3 seeds support.
- Safety: per-episode collisions, joint-limit violations, slack events.
- Robustness (zero-shot, 3 perturbations): push on a link (30 N, 0.1 s), target speed
  0.3 m/s, actuator delay 2 steps. Report success and tracking error.
- Traps: the paired scene × arm table (§6).

## 10. Implementation

```
reactive-reach/
  envs/reach_env.py     gymnasium env, scene sampler, frozen trap rule, perturbations
  envs/witness.py       joint-space RRT witness for trap scenes
  control/qp.py         one QP builder (B, C);  control/dls.py  P;  control/field.py  C
  agents/               Roy's CS285 SAC + SB3 wrapper
  bench/                qp_latency_smoke.py, rollout_timing.py, chains.py
  analysis/             curves, violations, trap table, latency heat map
  tests/                P == B on inactive constraints; QP feasibility; distance gradients
  runs/<arm>/<seed>/    git SHA, config, versions, host (gitignored)
```

- Installed and working on aarch64: mujoco 3.17.0, mink, qpsolvers (daqp, osqp,
  proxqp, quadprog). Menagerie Panda in `third_party/`.
- mink is a cross-check for the QP builder only. The experiment QP stays explicit.
- **SAC gate (≤ 1 day):** Roy's SAC vs SB3 SAC, one seed each on an A pilot. If they
  disagree materially, use SB3 for all arms and note it.
- **Time a real B pilot before committing the 9 runs** (3 arms × 3 seeds). B pays a
  QP every env step, so it is the slowest arm. If the 9 runs don't fit two nights,
  cut steps, not arms.

## 11. Three-week plan

| Week | Deliverable | Gate |
|---|---|---|
| **W1** (11/12–11/18) | env, QP builder + tests, C on moving targets; trap rule + witnesses frozen; C and B-shaped rollout timing on ARM | P==B and approaching-sphere tests pass; every trap scene has a logged witness |
| **W2** (11/19–11/25) | SAC gate; B pilot timed; reward frozen; **`/preregister` + `/preflight`**; 9 runs; chain scaling sweep | runs complete with provenance |
| **W3** (11/26–12/02) | robustness + trap eval, figures, 2–4 page write-up, README, email draft | every number traces to a run |

Out of scope (binding): grasping, GPU/MJX, 500 Hz split, 6-D action, QP-filtered A arm, >2 obstacles.

## 12. Risks

| Risk | Mitigation |
|---|---|
| A never learns | report it (matches the 2026 paper); shared target-speed curriculum |
| Trap rule yields no real traps | still report paired outcomes. "C rarely stalls on this rule" is itself the answer to Q2 |
| Own SAC bug | 1-day SB3 gate |
| B training too slow on CPU | pilot timed first; reduce steps, keep arms |
| Noisy p99 on shared VMs | core pinning, noise floor, many samples, "indicative" wording |

## 13. Key references (verified to exist 2026-11-06)

- Lee, Lin, Alexiev, Kim. arXiv 2509.01044 (2025): field + QP.
- Lee, Lee, Alexiev, Lin, Jeon, Kim. arXiv 2605.03363 (2026): RL + QP.
- Aljalbout et al. arXiv 2312.03673: action spaces in manipulation RL. Motivates P.
- Martín-Martín et al. VICES, IROS 2019 (arXiv 1906.08880): task-space RL actions.
- Van Wyk et al. Geometric Fabrics, arXiv 2405.02250: alternative structured safe action space (discussion only).
- Khatib 1986: potential fields and their local minima.
- Arnström et al. DAQP, IEEE TAC 2022 (arXiv 2103.16236); Stellato et al. OSQP, 2020.
- Dinh, arXiv 2510.21773 (2025): real-time QP solver review. Closest prior on latency; no RL-in-the-loop study.

Before the write-up: `/validate-bib`, then `/verify-claims`. Only abstracts of
Aljalbout and Dinh have been read so far.

## 14. Email framing

"I adapted your lab's field → RL+QP hierarchy to Panda reaching at small scale,
separated the controller contrast from the constraint effect, and measured what the
per-step QP costs on CPU." Humble, reproduction-first. One figure (latency heat map),
one table (arms).

## 15. Schedule

- W1 starts **2026-11-12**. W3 ends 2026-12-02, one week before discharge (2026-12-09).
- Still open: when the email goes out (after W3 by default).
