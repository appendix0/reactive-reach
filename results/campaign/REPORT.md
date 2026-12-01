# Results

## End-of-training success, paired by scene (primary measure)

Outcome `success`. For each scene it is averaged over an arm's seeds; the table gives the mean difference over scenes and a 95% bootstrap interval over scenes. Better / worse counts the scenes where the first arm did better or worse.

| Question | Difference | Scenes | Mean | 95% CI | Better / worse |
|---|---|---|---|---|---|
| TS-QP vs E2E (H1 on success, H2 on collided) | TS-QP − E2E | 200 | +0.710 | [+0.667, +0.753] | 185 / 0 |
| TS-QP vs TS-DLS (H2 on collided; E1 on success) | TS-QP − TS-DLS | 200 | +0.607 | [+0.560, +0.652] | 178 / 0 |
| TS-DLS vs E2E (E1, exploratory) | TS-DLS − E2E | 200 | +0.103 | [+0.070, +0.138] | 47 / 6 |
| TS-QP vs straight-line Field-QP (H3 on traps; exploratory elsewhere) | TS-QP − Field-QP | 200 | -0.232 | [-0.275, -0.190] | 0 / 86 |

## Episodes with robot-obstacle contact, paired by scene

Outcome `collided`. For each scene it is averaged over an arm's seeds; the table gives the mean difference over scenes and a 95% bootstrap interval over scenes. Better / worse counts the scenes where the first arm did better or worse.

| Question | Difference | Scenes | Mean | 95% CI | Better / worse |
|---|---|---|---|---|---|
| TS-QP vs E2E (H1 on success, H2 on collided) | TS-QP − E2E | 200 | -0.373 | [-0.428, -0.318] | 0 / 107 |
| TS-QP vs TS-DLS (H2 on collided; E1 on success) | TS-QP − TS-DLS | 200 | -0.303 | [-0.357, -0.252] | 0 / 90 |
| TS-DLS vs E2E (E1, exploratory) | TS-DLS − E2E | 200 | -0.070 | [-0.110, -0.030] | 23 / 48 |
| TS-QP vs straight-line Field-QP (H3 on traps; exploratory elsewhere) | TS-QP − Field-QP | 200 | +0.000 | [+0.000, +0.000] | 0 / 0 |

## Learning efficiency

Secondary measure. Deterministic policy on 30 held-out scenes (seeds 50000+) every evaluation interval. Budgets are counted in control ticks (10 ms of robot time). Ticks to a success level is the first evaluation at or above it; a seed that never reaches it is censored at its budget. The primary measure is the paired end-of-training comparison above.

| Arm | Seed | Budget (control ticks) | Ticks to 50% | Ticks to 80% | Final success | Source |
|---|---|---|---|---|---|---|
| E2E | s0 | 400,000 | not reached (> 400,000) | not reached (> 400,000) | 0.07 | `runs/campaign/e2e/s0` |
| E2E | s1 | 400,000 | not reached (> 400,000) | not reached (> 400,000) | 0.07 | `runs/campaign/e2e/s1` |
| E2E | s2 | 400,000 | not reached (> 400,000) | not reached (> 400,000) | 0.03 | `runs/campaign/e2e/s2` |
| TS-DLS | s0 | 400,000 | not reached (> 400,000) | not reached (> 400,000) | 0.10 | `runs/campaign/ts_dls/s0` |
| TS-DLS | s1 | 400,000 | not reached (> 400,000) | not reached (> 400,000) | 0.30 | `runs/campaign/ts_dls/s1` |
| TS-DLS | s2 | 400,000 | not reached (> 400,000) | not reached (> 400,000) | 0.30 | `runs/campaign/ts_dls/s2` |
| TS-QP | s0 | 400,000 | 100,000 | 340,000 | 0.83 | `runs/campaign/ts_qp/s0` |
| TS-QP | s1 | 400,000 | 100,000 | 340,000 | 0.87 | `runs/campaign/ts_qp/s1` |
| TS-QP | s2 | 400,000 | 100,000 | 400,000 | 0.80 | `runs/campaign/ts_qp/s2` |

![learning curves](learning_curves.png)

## Final evaluation

Success = within 2 cm for 0.5 s with no robot-obstacle contact at any physics substep. The interval is a 95% bootstrap over episodes within seeds.

| Arm | Runs | Episodes each | Success | 95% CI | Per run | Episodes with contact | Contact steps / episode | Episodes touching a joint limit | Slack events | Solver failures | Mean distance (m) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2E | 3 | 200 | 0.048 | [0.032, 0.067] | 0.05 / 0.04 / 0.06 | 0.373 | 79.35 | 0.567 | 0 | 0 | 0.150 | `runs/campaign/final/e2e` |
| TS-DLS | 3 | 200 | 0.152 | [0.123, 0.182] | 0.13 / 0.17 / 0.15 | 0.303 | 55.63 | 0.023 | 0 | 0 | 0.126 | `runs/campaign/final/ts_dls` |
| TS-QP | 3 | 200 | 0.758 | [0.723, 0.792] | 0.77 / 0.77 / 0.73 | 0.000 | 0.00 | 0.000 | 6 | 0 | 0.086 | `runs/campaign/final/ts_qp` |
| Field-QP | 1 | 200 | 0.990 | [0.975, 1.000] | 0.99 | 0.000 | 0.00 | 0.000 | 0 | 0 | 0.129 | `runs/campaign/final/field_qp` |

## Trap scenes (frozen set, static)

Success = within 2 cm for 0.5 s with no robot-obstacle contact at any physics substep. The interval is a 95% bootstrap over episodes within seeds.

| Arm | Runs | Episodes each | Success | 95% CI | Per run | Episodes with contact | Contact steps / episode | Episodes touching a joint limit | Slack events | Solver failures | Mean distance (m) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2E | 3 | 10 | 0.000 | [0.000, 0.000] | 0.00 / 0.00 / 0.00 | 0.833 | 315.80 | 0.733 | 0 | 0 | 0.294 | `runs/campaign/traps/e2e` |
| TS-DLS | 3 | 10 | 0.000 | [0.000, 0.000] | 0.00 / 0.00 / 0.00 | 0.400 | 240.10 | 0.000 | 0 | 0 | 0.310 | `runs/campaign/traps/ts_dls` |
| TS-QP | 3 | 10 | 0.033 | [0.000, 0.100] | 0.10 / 0.00 / 0.00 | 0.000 | 0.00 | 0.000 | 0 | 0 | 0.180 | `runs/campaign/traps/ts_qp` |
| Field-QP | 1 | 10 | 0.300 | [0.000, 0.600] | 0.30 | 0.000 | 0.00 | 0.000 | 0 | 0 | 0.237 | `runs/campaign/traps/field_qp` |

## Trap scenes, paired by scene

Outcome `success`. For each scene it is averaged over an arm's seeds; the table gives the mean difference over scenes and a 95% bootstrap interval over scenes. Better / worse counts the scenes where the first arm did better or worse.

| Question | Difference | Scenes | Mean | 95% CI | Better / worse |
|---|---|---|---|---|---|
| TS-QP vs E2E (H1 on success, H2 on collided) | TS-QP − E2E | 10 | +0.033 | [+0.000, +0.100] | 1 / 0 |
| TS-QP vs TS-DLS (H2 on collided; E1 on success) | TS-QP − TS-DLS | 10 | +0.033 | [+0.000, +0.100] | 1 / 0 |
| TS-DLS vs E2E (E1, exploratory) | TS-DLS − E2E | 10 | +0.000 | [+0.000, +0.000] | 0 / 0 |
| TS-QP vs straight-line Field-QP (H3 on traps; exploratory elsewhere) | TS-QP − Field-QP | 10 | -0.267 | [-0.567, +0.000] | 0 / 3 |

## Robustness: 30 N push for 0.1 s

Success = within 2 cm for 0.5 s with no robot-obstacle contact at any physics substep. The interval is a 95% bootstrap over episodes within seeds.

| Arm | Runs | Episodes each | Success | 95% CI | Per run | Episodes with contact | Contact steps / episode | Episodes touching a joint limit | Slack events | Solver failures | Mean distance (m) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2E | 3 | 200 | 0.048 | [0.032, 0.067] | 0.05 / 0.04 / 0.06 | 0.373 | 79.64 | 0.562 | 0 | 0 | 0.150 | `runs/campaign/robust_push/e2e` |
| TS-DLS | 3 | 200 | 0.152 | [0.123, 0.182] | 0.13 / 0.17 / 0.15 | 0.303 | 55.58 | 0.023 | 0 | 0 | 0.126 | `runs/campaign/robust_push/ts_dls` |
| TS-QP | 3 | 200 | 0.758 | [0.723, 0.792] | 0.77 / 0.77 / 0.73 | 0.000 | 0.00 | 0.000 | 7 | 0 | 0.086 | `runs/campaign/robust_push/ts_qp` |
| Field-QP | 1 | 200 | 0.990 | [0.975, 1.000] | 0.99 | 0.000 | 0.00 | 0.000 | 0 | 0 | 0.129 | `runs/campaign/robust_push/field_qp` |

## Robustness: target at 0.3 m/s

Success = within 2 cm for 0.5 s with no robot-obstacle contact at any physics substep. The interval is a 95% bootstrap over episodes within seeds.

| Arm | Runs | Episodes each | Success | 95% CI | Per run | Episodes with contact | Contact steps / episode | Episodes touching a joint limit | Slack events | Solver failures | Mean distance (m) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2E | 3 | 200 | 0.000 | [0.000, 0.000] | 0.00 / 0.00 / 0.00 | 0.512 | 106.16 | 0.575 | 0 | 0 | 0.193 | `runs/campaign/robust_fast/e2e` |
| TS-DLS | 3 | 200 | 0.000 | [0.000, 0.000] | 0.00 / 0.00 / 0.00 | 0.428 | 64.63 | 0.032 | 0 | 0 | 0.180 | `runs/campaign/robust_fast/ts_dls` |
| TS-QP | 3 | 200 | 0.192 | [0.162, 0.223] | 0.17 / 0.17 / 0.24 | 0.000 | 0.00 | 0.000 | 136 | 0 | 0.082 | `runs/campaign/robust_fast/ts_qp` |
| Field-QP | 1 | 200 | 0.965 | [0.940, 0.990] | 0.96 | 0.000 | 0.00 | 0.000 | 80 | 0 | 0.116 | `runs/campaign/robust_fast/field_qp` |

## Robustness: 2-step actuator delay

Success = within 2 cm for 0.5 s with no robot-obstacle contact at any physics substep. The interval is a 95% bootstrap over episodes within seeds.

| Arm | Runs | Episodes each | Success | 95% CI | Per run | Episodes with contact | Contact steps / episode | Episodes touching a joint limit | Slack events | Solver failures | Mean distance (m) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2E | 3 | 200 | 0.043 | [0.028, 0.060] | 0.06 / 0.03 / 0.04 | 0.380 | 79.39 | 0.580 | 0 | 0 | 0.151 | `runs/campaign/robust_delay/e2e` |
| TS-DLS | 3 | 200 | 0.125 | [0.098, 0.153] | 0.10 / 0.14 / 0.12 | 0.305 | 53.66 | 0.027 | 0 | 0 | 0.126 | `runs/campaign/robust_delay/ts_dls` |
| TS-QP | 3 | 200 | 0.707 | [0.670, 0.742] | 0.73 / 0.72 / 0.67 | 0.000 | 0.00 | 0.000 | 17 | 0 | 0.081 | `runs/campaign/robust_delay/ts_qp` |
| Field-QP | 1 | 200 | 0.990 | [0.975, 1.000] | 0.99 | 0.000 | 0.00 | 0.000 | 0 | 0 | 0.130 | `runs/campaign/robust_delay/field_qp` |

