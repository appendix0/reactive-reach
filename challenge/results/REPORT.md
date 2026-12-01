# Challenge results — H1 and H2

Plan and pre-committed interpretation: `challenge/2026-12-01_forks.md` (commit 1b83da4). Every cell is a full 200-episode evaluation of the 9 trained final policies (3 seeds per arm), except the checkpoint cell. Intervals: 95 % bootstrap over scenes, 10,000 resamples.

## Specification table

H1 = TS-QP − E2E success. F3 is an estimand fork: "contact voids" is the preregistered outcome; "contact ignored" counts any held episode. The two are never averaged.

| Cell | Success TS-QP / TS-DLS / E2E | H1, contact voids | H1, contact ignored | TS-QP − TS-DLS, contact voids | H2 TS-QP − E2E | H2 TS-QP − TS-DLS | Contact rate TS-QP / TS-DLS / E2E |
|---|---|---|---|---|---|---|---|
| base (r 2 cm, hold 0.5 s) | 0.758 / 0.152 / 0.048 | +0.710 [+0.667, +0.753] | +0.705 [+0.660, +0.748] | +0.607 [+0.560, +0.652] | -0.373 [-0.428, -0.318] | -0.303 [-0.357, -0.252] | 0.000 / 0.303 / 0.373 |
| r 2 cm, hold 0.25 s | 0.813 / 0.203 / 0.077 | +0.737 [+0.698, +0.773] | +0.727 [+0.687, +0.765] | +0.610 [+0.565, +0.655] | -0.370 [-0.425, -0.315] | -0.303 [-0.357, -0.252] | 0.000 / 0.303 / 0.370 |
| r 2 cm, hold 1.0 s | 0.635 / 0.092 / 0.020 | +0.615 [+0.563, +0.667] | +0.615 [+0.563, +0.667] | +0.543 [+0.493, +0.592] | -0.373 [-0.428, -0.318] | -0.305 [-0.358, -0.252] | 0.000 / 0.305 / 0.373 |
| r 1 cm, hold 0.5 s | 0.395 / 0.025 / 0.000 | +0.395 [+0.338, +0.452] | +0.395 [+0.338, +0.452] | +0.370 [+0.317, +0.425] | -0.375 [-0.432, -0.320] | -0.305 [-0.358, -0.252] | 0.000 / 0.305 / 0.375 |
| r 1 cm, hold 0.25 s | 0.450 / 0.052 / 0.003 | +0.447 [+0.393, +0.500] | +0.445 [+0.392, +0.498] | +0.398 [+0.350, +0.448] | -0.375 [-0.432, -0.320] | -0.305 [-0.358, -0.252] | 0.000 / 0.305 / 0.375 |
| r 1 cm, hold 1.0 s | 0.305 / 0.015 / 0.000 | +0.305 [+0.255, +0.357] | +0.305 [+0.255, +0.357] | +0.290 [+0.242, +0.340] | -0.375 [-0.432, -0.320] | -0.305 [-0.358, -0.252] | 0.000 / 0.305 / 0.375 |
| r 3 cm, hold 0.5 s | 0.915 / 0.288 / 0.132 | +0.783 [+0.745, +0.820] | +0.773 [+0.733, +0.812] | +0.627 [+0.577, +0.677] | -0.372 [-0.427, -0.317] | -0.298 [-0.350, -0.247] | 0.000 / 0.298 / 0.372 |
| r 3 cm, hold 0.25 s | 0.943 / 0.350 / 0.202 | +0.742 [+0.698, +0.783] | +0.725 [+0.682, +0.767] | +0.593 [+0.542, +0.647] | -0.362 [-0.415, -0.308] | -0.293 [-0.345, -0.242] | 0.000 / 0.293 / 0.362 |
| r 3 cm, hold 1.0 s | 0.837 / 0.215 / 0.075 | +0.762 [+0.722, +0.800] | +0.757 [+0.715, +0.797] | +0.622 [+0.573, +0.670] | -0.373 [-0.428, -0.318] | -0.303 [-0.357, -0.252] | 0.000 / 0.303 / 0.373 |
| checkpoints 80k-100k mean | 0.718 / 0.124 / 0.045 | +0.673 [+0.634, +0.712] | +0.672 [+0.632, +0.711] | +0.594 [+0.558, +0.630] | -0.374 [-0.427, -0.322] | -0.312 [-0.364, -0.261] | 0.000 / 0.312 / 0.374 |
| stochastic actions | 0.670 / 0.112 / 0.035 | +0.635 [+0.587, +0.683] | +0.633 [+0.583, +0.682] | +0.558 [+0.513, +0.605] | -0.360 [-0.415, -0.307] | -0.298 [-0.352, -0.247] | 0.000 / 0.298 / 0.360 |
| fresh scenes 200000+ | 0.777 / 0.178 / 0.050 | +0.727 [+0.683, +0.770] | +0.727 [+0.683, +0.770] | +0.598 [+0.557, +0.642] | -0.330 [-0.383, -0.275] | -0.238 [-0.288, -0.188] | 0.000 / 0.238 / 0.330 |

## Distribution (contact-voids branch, the preregistered outcome)

- H1 Δ over 12 cells: min +0.305, median +0.692, max +0.783.
- Same sign as the baseline: 12/12. Interval excluding 0: 12/12.
- Baseline percentile in its own distribution: 58th.
- Spread by fork (range of H1 Δ when only that fork varies, others at base):
  - F1 success radius: 0.388 (base (r 2 cm, hold 0.5 s): +0.710, r 1 cm, hold 0.5 s: +0.395, r 3 cm, hold 0.5 s: +0.783)
  - F2 hold time: 0.122 (base (r 2 cm, hold 0.5 s): +0.710, r 2 cm, hold 0.25 s: +0.737, r 2 cm, hold 1.0 s: +0.615)
  - F4 checkpoint: 0.037 (base (r 2 cm, hold 0.5 s): +0.710, checkpoints 80k-100k mean: +0.673)
  - F5 action sampling: 0.075 (base (r 2 cm, hold 0.5 s): +0.710, stochastic actions: +0.635)
  - F6 scene set: 0.017 (base (r 2 cm, hold 0.5 s): +0.710, fresh scenes 200000+: +0.727)
- Largest mover: **F1 success radius**.

## Unit of independence (I1, base cell, H1)

- Scene bootstrap (preregistered): +0.710 [+0.667, +0.753].
- Episode bootstrap (scene × seed): +0.710 [+0.673, +0.747].
- Seed level: per-seed Δ +0.720, +0.730, +0.680 (n = 3; range only).
- Hierarchical (seeds, then scenes): [+0.650, +0.767].

## Seed and task sensitivity (base cell)

| Left-out seed | H1 Δ (others) |
|---|---|
| s0 | +0.705 [+0.655, +0.752] |
| s1 | +0.700 [+0.650, +0.750] |
| s2 | +0.725 [+0.675, +0.772] |

| Obstacles in scene | Scenes | H1 Δ | H2 Δ (TS-QP − E2E contact) | H1 Δ leaving this stratum out |
|---|---|---|---|---|
| 0 | 63 | +0.862 [+0.810, +0.910] | +0.000 [+0.000, +0.000] | +0.640 [+0.584, +0.693] |
| 1 | 71 | +0.784 [+0.718, +0.845] | -0.455 [-0.545, -0.366] | +0.669 [+0.612, +0.726] |
| 2 | 66 | +0.485 [+0.409, +0.561] | -0.641 [-0.722, -0.551] | +0.821 [+0.779, +0.861] |

## Placebo P1 (harness check)

TS-QP policies driven through DLS instead of the QP, on the 189 zero-obstacle episodes (3 seeds): outcomes differing from the QP run in **0** episodes. P1 **PASSES** (pre-committed: pass only if identical).

## Decomposition D1 (exploratory, estimand-changing)

Same TS-QP policies through DLS on all 200 base scenes: success 0.605, contact-episode rate 0.332; through the QP (campaign): success 0.758, contact 0.000. TS-DLS-trained policies through DLS: success 0.152, contact 0.303.

## Verdict against the pre-committed interpretation

- H1: **SUPPORTED** — every contact-voids cell Δ > 0 with interval excluding 0: True; I1 intervals exclude 0 and every seed positive: True; no stratum or left-out seed reverses or loses it: True.
- H2: **SUPPORTED** — TS-QP contact below both arms with intervals excluding 0 in every cell: True.
- P1: **PASS**.
- Identifying assumption (tuning fairness): describe-and-cite only; not bounded here.

![specification curve](spec_curve_h1.png)

