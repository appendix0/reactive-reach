# Results

## Learning efficiency

Deterministic policy on the held-out evaluation scenes. Steps to 80% success is the first evaluation at or above the threshold; a seed that never reaches it is censored at its budget.

| Arm | Seed | Budget (steps) | Steps to 80% | Final success | Source |
|---|---|---|---|---|---|
| E2E | s7 | 2,500 | not reached (> 2,500) | 0.00 | `runs/dev/campaign_smoke/e2e/s7` |
| TS-DLS | s7 | 2,500 | not reached (> 2,500) | 0.00 | `runs/dev/campaign_smoke/ts_dls/s7` |
| TS-QP | s7 | 2,500 | not reached (> 2,500) | 0.00 | `runs/dev/campaign_smoke/ts_qp/s7` |

![learning curves](learning_curves.png)

## Final evaluation

Success = within 2 cm for 0.5 s with no robot-obstacle contact at any physics substep. The interval is a 95% bootstrap over episodes within seeds.

| Arm | Runs | Episodes each | Success | 95% CI | Per run | Episodes with contact | Contact steps / episode | Episodes touching a joint limit | Slack events | Solver failures | Mean distance (m) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2E | 1 | 6 | 0.000 | [0.000, 0.000] | 0.00 | 0.167 | 14.33 | 0.667 | 0 | 0 | 0.253 | `runs/dev/campaign_smoke/final/e2e` |
| TS-DLS | 1 | 6 | 0.000 | [0.000, 0.000] | 0.00 | 0.167 | 5.33 | 0.000 | 0 | 0 | 0.286 | `runs/dev/campaign_smoke/final/ts_dls` |
| TS-QP | 1 | 6 | 0.000 | [0.000, 0.000] | 0.00 | 0.000 | 0.00 | 0.000 | 0 | 0 | 0.292 | `runs/dev/campaign_smoke/final/ts_qp` |
| Field-QP | 1 | 6 | 1.000 | [1.000, 1.000] | 1.00 | 0.000 | 0.00 | 0.000 | 0 | 0 | 0.108 | `runs/dev/campaign_smoke/final/field_qp` |

