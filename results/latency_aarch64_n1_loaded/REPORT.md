# Constraint-layer latency on aarch64_n1_loaded (three other cores busy training)

## Per-tick latency on rollouts

Each row is every control tick of whole rollouts, failures included. `total` = policy + kinematics + QP build + QP solve, summed per tick. Times in microseconds.

| Run | Ticks | Component | p50 | p99 | max | > 1 ms | > 2 ms | > 10 ms | Host |
|---|---|---|---|---|---|---|---|---|---|
| `e2e_untrained_policy` | 48,000 | policy | 266 | 394 | 12343 | 0.154% | 0.077% | 0.002% | Neoverse-N1 (aarch64) |
| `e2e_untrained_policy` | 48,000 | total | 277 | 406 | 12357 | 0.165% | 0.081% | 0.002% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | policy | 18 | 76 | 2666 | 0.006% | 0.002% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | kinematics | 14 | 68 | 16091 | 0.010% | 0.006% | 0.003% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | QP build | 298 | 571 | 19544 | 0.226% | 0.100% | 0.006% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | QP solve | 60 | 123 | 6094 | 0.046% | 0.027% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_daqp` | 62,713 | total | 417 | 754 | 19729 | 0.469% | 0.163% | 0.010% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | policy | 21 | 82 | 20016 | 0.005% | 0.005% | 0.002% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | kinematics | 15 | 73 | 7096 | 0.002% | 0.002% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | QP build | 316 | 571 | 9222 | 0.139% | 0.062% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | QP solve | 1084 | 1319 | 13321 | 76.109% | 0.305% | 0.011% | Neoverse-N1 (aarch64) |
| `field_qp_osqp` | 62,711 | total | 1475 | 1906 | 21387 | 82.639% | 0.678% | 0.021% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | policy | 18 | 74 | 2045 | 0.003% | 0.002% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | kinematics | 14 | 67 | 5697 | 0.005% | 0.005% | 0.000% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | QP build | 295 | 541 | 14530 | 0.115% | 0.057% | 0.005% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | QP solve | 76 | 138 | 10254 | 0.018% | 0.018% | 0.002% | Neoverse-N1 (aarch64) |
| `field_qp_quadprog` | 62,713 | total | 429 | 689 | 14790 | 0.212% | 0.094% | 0.006% | Neoverse-N1 (aarch64) |
| `ts_dls_untrained_policy` | 48,000 | policy | 266 | 394 | 7474 | 0.123% | 0.044% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_dls_untrained_policy` | 48,000 | kinematics | 25 | 88 | 11569 | 0.010% | 0.002% | 0.002% | Neoverse-N1 (aarch64) |
| `ts_dls_untrained_policy` | 48,000 | total | 353 | 487 | 11949 | 0.171% | 0.056% | 0.002% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | policy | 270 | 400 | 11638 | 0.077% | 0.046% | 0.002% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | kinematics | 25 | 89 | 3231 | 0.008% | 0.008% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | QP build | 273 | 580 | 9586 | 0.092% | 0.027% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | QP solve | 65 | 133 | 6971 | 0.013% | 0.013% | 0.000% | Neoverse-N1 (aarch64) |
| `ts_qp_untrained_policy` | 48,000 | total | 715 | 1024 | 11934 | 1.552% | 0.112% | 0.004% | Neoverse-N1 (aarch64) |

![tick latency](tick_latency.png)

## QP layer scaling (synthetic chains)

Source `bench/results/scaling_aarch64_n1_loaded_20261114`, host Neoverse-N1 (aarch64), commit `14f9c21`. Times in microseconds. The build step is Python.

| DoF | Rows | Solver | Build p50 | Solve p50 | Solve p99 | Solve max | Total p99 | Failures |
|---|---|---|---|---|---|---|---|---|
| 7 | 10 | daqp | 165 | 45 | 100 | 230 | 333 | 0 |
| 7 | 10 | osqp | 187 | 1044 | 1657 | 12301 | 1995 | 0 |
| 7 | 10 | quadprog | 161 | 62 | 126 | 1648 | 362 | 0 |
| 7 | 50 | daqp | 569 | 57 | 109 | 204 | 736 | 0 |
| 7 | 50 | osqp | 599 | 1195 | 1564 | 2266 | 2195 | 0 |
| 7 | 50 | quadprog | 562 | 73 | 127 | 432 | 738 | 0 |
| 7 | 150 | daqp | 1511 | 71 | 119 | 145 | 1736 | 0 |
| 7 | 150 | osqp | 1534 | 1700 | 3313 | 13866 | 4910 | 0 |
| 7 | 150 | quadprog | 1502 | 85 | 140 | 169 | 1800 | 0 |
| 7 | 300 | daqp | 2924 | 89 | 144 | 437 | 3971 | 0 |
| 7 | 300 | osqp | 2951 | 2568 | 6188 | 25376 | 9266 | 1 |
| 7 | 300 | quadprog | 2914 | 102 | 162 | 388 | 3276 | 0 |
| 14 | 50 | daqp | 575 | 62 | 120 | 5121 | 756 | 0 |
| 14 | 50 | osqp | 607 | 1327 | 1803 | 8493 | 2458 | 0 |
| 14 | 50 | quadprog | 570 | 81 | 144 | 2770 | 773 | 0 |
| 28 | 50 | daqp | 592 | 79 | 141 | 227 | 779 | 0 |
| 28 | 50 | osqp | 619 | 1661 | 2703 | 13984 | 5113 | 0 |
| 28 | 50 | quadprog | 587 | 102 | 221 | 1354 | 873 | 0 |

![qp scaling](qp_scaling.png)

