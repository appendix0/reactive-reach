# Constraint-layer latency on aarch64_n1_idle

## Per-tick latency on rollouts

Each row is every control tick of whole rollouts, failures included. `total` = policy + kinematics + QP build + QP solve, summed per tick. Times in microseconds.

| Run | Ticks | Component | p50 | p99 | max | > 1 ms | > 2 ms | > 10 ms | Host |
|---|---|---|---|---|---|---|---|---|---|
| `e2e_untrained_policy` | 48,000 | policy | 259 | 308 | 988 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `e2e_untrained_policy` | 48,000 | total | 269 | 318 | 1008 | 0.002% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | policy | 19 | 46 | 125 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | kinematics | 14 | 37 | 115 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | QP build | 269 | 478 | 846 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | QP solve | 58 | 93 | 623 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | total | 387 | 606 | 1036 | 0.002% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | policy | 21 | 49 | 124 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | kinematics | 15 | 39 | 89 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | QP build | 277 | 477 | 726 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | QP solve | 1034 | 1116 | 2025 | 71.796% | 0.002% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | total | 1369 | 1637 | 2630 | 75.837% | 0.003% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | policy | 19 | 45 | 121 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | kinematics | 14 | 35 | 137 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | QP build | 266 | 470 | 746 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | QP solve | 75 | 111 | 1691 | 0.002% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | total | 400 | 619 | 1999 | 0.002% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_dls_untrained_policy` | 48,000 | policy | 262 | 312 | 974 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_dls_untrained_policy` | 48,000 | kinematics | 24 | 53 | 117 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_dls_untrained_policy` | 48,000 | total | 345 | 394 | 1143 | 0.002% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | policy | 267 | 315 | 955 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | kinematics | 24 | 51 | 155 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | QP build | 268 | 492 | 606 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | QP solve | 62 | 100 | 185 | 0.000% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | total | 675 | 914 | 1726 | 0.023% | 0.000% | 0.000% | Neoverse-N1 (aarch64) |

![tick latency](tick_latency.png)

## QP layer scaling (synthetic chains)

Source `bench/results/scaling_aarch64_n1_idle_20261114`, host Neoverse-N1 (aarch64), commit `348a9f8`. Times in microseconds. The build step is Python.

| DoF | Rows | Solver | Build p50 | Solve p50 | Solve p99 | Solve max | Total p99 | Failures |
|---|---|---|---|---|---|---|---|---|
| 7 | 10 | daqp | 163 | 43 | 73 | 94 | 260 | 0 |
| 7 | 10 | osqp | 186 | 997 | 1116 | 1302 | 1318 | 0 |
| 7 | 10 | quadprog | 160 | 61 | 94 | 162 | 272 | 0 |
| 7 | 50 | daqp | 542 | 54 | 83 | 93 | 654 | 0 |
| 7 | 50 | osqp | 569 | 1139 | 1469 | 1974 | 2054 | 0 |
| 7 | 50 | quadprog | 540 | 71 | 103 | 166 | 678 | 0 |
| 7 | 150 | daqp | 1473 | 66 | 100 | 113 | 1614 | 0 |
| 7 | 150 | osqp | 1496 | 1619 | 3113 | 4571 | 4621 | 0 |
| 7 | 150 | quadprog | 1464 | 82 | 117 | 143 | 1618 | 0 |
| 7 | 300 | daqp | 2863 | 82 | 119 | 138 | 3017 | 0 |
| 7 | 300 | osqp | 2880 | 2420 | 5967 | 24079 | 8848 | 1 |
| 7 | 300 | quadprog | 2855 | 95 | 137 | 160 | 3026 | 0 |
| 14 | 50 | daqp | 551 | 60 | 93 | 114 | 675 | 0 |
| 14 | 50 | osqp | 576 | 1257 | 1615 | 2165 | 2185 | 0 |
| 14 | 50 | quadprog | 547 | 78 | 116 | 151 | 692 | 0 |
| 28 | 50 | daqp | 562 | 77 | 114 | 147 | 707 | 0 |
| 28 | 50 | osqp | 585 | 1557 | 2194 | 2539 | 2784 | 0 |
| 28 | 50 | quadprog | 562 | 102 | 216 | 327 | 779 | 0 |

![qp scaling](qp_scaling.png)

