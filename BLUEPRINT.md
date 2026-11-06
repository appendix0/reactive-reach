# Reactive Reach — Project Blueprint (DRAFT v0.2, 2026-11-06)

Target: RoPhi Lab (Robotics & Physical AI), Prof. Yonghyeon Lee, Yonsei AI.
**Hard limit: 3 weeks. This is a small reproduction plus a latency study, not a paper.**
Status: draft for Roy + Codex review. Not a preregistration. H1–H4 get sealed
(`/preregister`) before the first comparison run.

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
| Q1 Learning efficiency and safety: structure vs end-to-end, and how much of it is just the action space | A vs B0 vs B |
| Q2 Does RL escape the field's local minima (2025 paper's stated limitation)? | B vs C on ~10 trap scenes |
| Q3 Per-step latency (p50 **and** p99) vs DoF and constraint count | latency study, no RL needed |

The 2026 paper already shows end-to-end RL losing badly (5F success 13.2 % vs
81.4 %). **"B beats A" is a replication.** The new parts are Q2's trap test and Q3.

## 2. What we copy from the papers, what we change

| | Lee 2025 (2509.01044) | Lee 2026 (2605.03363) | **Here** |
|---|---|---|---|
| Upper layer | hand-designed field | PPO, 4096 IsaacLab envs | SAC (CPU, sample-efficient) |
| Action | — | 6-D palm twist | 3-D EE linear velocity |
| QP | ‖ẋ_des − Jq̇‖² terms | ‖tracking‖² + λ‖q̇‖² | same as 2026 |
| Constraints | d + (∂d/∂q)q̇H ≥ ε; q_min ≤ q+q̇H ≤ q_max; \|q̇\| ≤ q̇_max | same | same |
| Solver | OSQP | GPU IPM (CusADi); OSQP in MuJoCo | DAQP / quadprog / OSQP |
| Rates | 100 Hz plan / 500 Hz control | 100 Hz policy / 500 Hz QP | one 100 Hz loop; latency judged vs 10 ms and 2 ms |
| Solve time | not reported | **not reported** | **measured** |

C follows the 2025 paper: **no repulsive term**, obstacles enter only as QP
constraints. We add target-velocity feed-forward, because the 2025 paper's
moving-target failure came from having no prediction, and C should not be a strawman.

## 3. Conditions (three learned arms + one non-learned)

Shared across arms: task, reward, SAC hyper-parameters, network, step budget,
seeds, and the low level (q̇ → integrated position target → Menagerie PD).

| Arm | Policy outputs | Joint command from | Learns |
|---|---|---|---|
| **A** end-to-end | 7-D q̇ (clipped to q̇_max) | policy | yes |
| **B0** task space, no QP | 3-D v_ee | damped pseudo-inverse J⁺v | yes |
| **B** RL + QP (2026) | 3-D v_ee | joint-space QP | yes |
| **C** field + QP (2025) | attractor + target feed-forward | joint-space QP | no |

**Why B0 is the only extra arm.** Aljalbout et al. (arXiv 2312.03673) found
Cartesian action spaces explore better in simulation. Without B0, a B-over-A gain
cannot be split into "task space helps" (A→B0) and "QP helps" (B0→B). B0 costs ~20
lines. The full 2×2 (adding a QP safety filter on A) is **cut**: future work.

## 4. Task

- Robot: Menagerie `panda_nohand.xml`, 7-DoF. Physics 500 Hz, control 100 Hz, episode 8 s.
- Target: random linear-bounce trajectory, speed U(0, 0.15) m/s.
- Success: EE within 2 cm of target for 0.5 s, no collision.
- Obstacles: 0–2 spheres (r 4–8 cm), half of them moving ≤ 0.1 m/s.
- Robot collision model: ~2 spheres per link, analytic distances. Self-collision out of scope.
- Observation (same for all arms): q, q̇, p_ee, p_target, v_target, obstacle
  centres/radii/velocities (padded to 2), previous action.
- Reward (same for all arms): −distance − w_c·collision − w_s·‖Δa‖² + success
  bonus. Weights fixed on a C/A pilot, then frozen.
- QP infeasibility (smoke: 2/2000 random states): collision rows get a heavily
  penalised slack. Slack > 0 is logged as a violation event.
- **Trap set:** ~10 fixed scenes (target behind a sphere pair with a narrow gap,
  "U" of 3 spheres). **Each one is checked to actually trap C before any training.**

## 5. Evaluation (kept to what fits 3 weeks)

- **Efficiency:** success vs env steps. **3 seeds**, ≤ 200 k steps per run. Mean ±
  95 % bootstrap CI. No claims of significance beyond what 3 seeds support.
- **Safety:** per-episode collisions, joint-limit violations, slack events.
- **Robustness (zero-shot, 3 perturbations only):** push on a link (30 N, 0.1 s),
  target speed 0.3 m/s, actuator delay 2 steps. Metrics: success and tracking error.
  Cut: payload, observation noise, more obstacles.
- **Traps:** success rate of C vs B (vs A, B0) on the trap set.

## 6. Latency and scaling study (the differentiator)

Runs without RL, so it is done in parallel in week 1–2.

- **Per step:** policy inference + QP build (Python) + QP solve. Report p50, p99,
  max over ≥ 10⁴ steps from **real C rollouts**, not random states.
- **Solvers:** DAQP, quadprog, OSQP (warm start on/off).
- **Scaling:** synthetic MJCF chains at 7 / 14 / 28 DoF × collision rows
  {10, 50, 150, 300}. One heat map per solver, with the p99 = 2 ms and 10 ms contours.
- **Hardware:** this OCI Ampere (Neoverse-N1, aarch64) vs x86 Codespaces. Pin
  the core (`taskset`) and report an idle noise floor. Results are indicative
  because both machines are shared VMs.
- Cut: compiled build path, real high-DoF Menagerie models, Pi/Jetson.

### Smoke result already in hand (`bench/results/smoke_arm_20261106.txt`)
7-DoF Panda, 30 inequality rows + velocity bounds, 2000 random states, qpsolvers
wrapper, cold start, Neoverse-N1, single run:

| | p50 | p99 | max |
|---|---|---|---|
| build (Python) | 206 µs | 241 µs | — |
| DAQP | 22 µs | 45 µs | 332 µs |
| quadprog | 45 µs | 72 µs | 238 µs |
| ProxQP | 53 µs | 116 µs | 360 µs |
| OSQP | 889 µs | 990 µs | 3293 µs |

Provisional reading: 7-DoF fits easily. **Solver choice matters ~40×.** OSQP, the
solver both papers name for MuJoCo, has a tail over 2 ms. The Python build, not
the solve, dominates. These are leads, not claims.

## 7. Hypotheses (sealed before the comparison runs)

- **H1:** B reaches 80 % success in fewer steps than A. Most of the gap is A→B0 (action space).
- **H2:** B and C have ~0 collisions/limit violations (bounded by slack events). A and B0 do not.
- **H3:** C fails most trap scenes. B solves more of them.
- **H4:** QP time grows super-linearly in DoF × rows. 7-DoF is within 2 ms at p99 with
  an active-set solver. A budget-crossing point appears inside the sweep.

"A wins somewhere" is a valid outcome to report. For example, B's 3-D action
cannot choose the elbow posture, so B may stall where A routes around.

## 8. Implementation

```
reactive-reach/
  envs/reach_env.py     gymnasium env, scenes (incl. trap set), perturbations
  control/qp.py         one QP builder shared by B and C
  control/field.py      C;  control/pinv.py  B0
  agents/               Roy's CS285 SAC + SB3 wrapper
  bench/                qp_latency_smoke.py, latency_study.py, chains.py
  analysis/             curves, violations, latency heat map
  runs/<arm>/<seed>/    git SHA, config, versions, host (gitignored)
```

- Installed and working on aarch64 (2026-11-06): mujoco 3.17.0, mink, qpsolvers
  (daqp, osqp, proxqp, quadprog). Menagerie Panda in `third_party/` (sparse clone).
- mink is a cross-check for our QP builder only. The experiment QP stays explicit,
  so solver and timing are under our control.
- **SAC gate (1 day max):** Roy's SAC vs SB3 SAC, one seed each on the A pilot.
  If they disagree materially, SB3 is used for all arms and the difference is noted.
- Compute: 3 arms × 3 seeds × ≤ 200 k steps = 9 runs, ~0.5–1 h each (to be measured).
  Overnight on this box.

## 9. Three-week plan

| Week | Deliverable | Gate to pass |
|---|---|---|
| **W1** | env, QP builder, C working on moving targets; trap set verified to trap C; latency study on 7-DoF real rollouts | C succeeds on easy scenes and fails on traps |
| **W2** | SAC gate; reward frozen; **preregistration sealed + `/preflight`**; 9 runs (A, B0, B × 3 seeds) overnight; scaling sweep + x86 numbers | runs complete with provenance |
| **W3** | eval (robustness, traps), figures, 2–4 page write-up, README, email draft | every number traces to a run |

Slack: if W1 slips, drop B0 robustness, then x86. Keep traps and the latency heat map.
Out of scope: grasping, GPU/MJX, 500 Hz split, 6-D action, the safety-filter arm.

## 10. Risks

| Risk | Mitigation |
|---|---|
| A never learns | report it (it matches the 2026 paper); shared target-speed curriculum |
| Trap scenes don't trap C | verified in W1 before training |
| Own SAC bug | 1-day SB3 gate |
| Noisy p99 on shared VMs | core pinning, noise floor, many samples, "indicative" wording |
| Scope creep | §9 out-of-scope list is binding |

## 11. Key references (verified to exist 2026-11-06)

- Lee, Lin, Alexiev, Kim. arXiv 2509.01044 (2025): field + QP.
- Lee, Lee, Alexiev, Lin, Jeon, Kim. arXiv 2605.03363 (2026): RL + QP.
- Aljalbout et al. arXiv 2312.03673: action spaces in manipulation RL. Motivates B0.
- Martín-Martín et al. VICES, IROS 2019 (arXiv 1906.08880): task-space RL actions.
- Van Wyk et al. Geometric Fabrics, arXiv 2405.02250: alternative structured safe action space (discussion only).
- Khatib 1986: potential fields and their local minima.
- Arnström et al. DAQP, IEEE TAC 2022 (arXiv 2103.16236); Stellato et al. OSQP, 2020.
- Dinh, arXiv 2510.21773 (2025): real-time QP solver review. Closest prior on latency; no RL-in-the-loop study.

Before the write-up: `/validate-bib`, then `/verify-claims`. Only abstracts of
Aljalbout and Dinh have been read so far.

## 12. Email framing

"I reproduced your lab's field → RL+QP structure at small scale on reaching,
separated the action-space effect from the QP's, and measured what the per-step QP
costs on CPU." Humble, reproduction-first. One figure (latency heat map), one table (arms).

## 13. Open decisions for Roy

1. Keep B0 (recommended, ~20 lines) or run the minimal A/B/C only?
2. Start date for W1. Is the email due before or after discharge (2026-12-09)?
