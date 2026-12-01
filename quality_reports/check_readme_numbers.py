"""Horizontal check: every number the README quotes must appear, as shown, in the audited reports."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
camp = (ROOT / "results/campaign/REPORT.md").read_text()
chal = (ROOT / "challenge/results/REPORT.md").read_text()
lat = (ROOT / "results/latency_aarch64_n1_idle/REPORT.md").read_text()
checks = {
    "TS-QP 0.758 [0.723, 0.792], contact 0.000": "| TS-QP | 3 | 200 | 0.758 | [0.723, 0.792] | 0.77 / 0.77 / 0.73 | 0.000 |" in camp,
    "TS-DLS 0.152 [0.123, 0.182], contact 0.303": "| TS-DLS | 3 | 200 | 0.152 | [0.123, 0.182] | 0.13 / 0.17 / 0.15 | 0.303 |" in camp,
    "E2E 0.048 [0.032, 0.067], contact 0.373": "| E2E | 3 | 200 | 0.048 | [0.032, 0.067] | 0.05 / 0.04 / 0.06 | 0.373 |" in camp,
    "Field-QP 0.990 [0.975, 1.000], contact 0.000": "| Field-QP | 1 | 200 | 0.990 | [0.975, 1.000] | 0.99 | 0.000 |" in camp,
    "H1 +0.710 [+0.667, +0.753], 185/0": "+0.710 | [+0.667, +0.753] | 185 / 0" in camp,
    "H2 -0.373 [-0.428, -0.318]": "-0.373 | [-0.428, -0.318]" in camp,
    "H2 -0.303 [-0.357, -0.252]": "-0.303 | [-0.357, -0.252]" in camp,
    "H3 -0.267 [-0.567, 0.000]": "-0.267 | [-0.567, +0.000]" in camp,
    "traps TS-QP 0.033 (1 of 30), Field-QP 0.300 (3 of 10)": "| TS-QP | 3 | 10 | 0.033 |" in camp and "| Field-QP | 1 | 10 | 0.300 |" in camp,
    "challenge 12 cells, +0.305 to +0.783": "over 12 cells: min +0.305" in chal and "max +0.783" in chal,
    "placebo 189 of 189": "189 zero-obstacle episodes" in chal and "**0** episodes" in chal,
    "D1 0.605 / 0.332": "success 0.605, contact-episode rate 0.332" in chal,
    "tick 675 / 914 / 1,726 us, none over 2 ms": "| `ts_qp_untrained_policy` | 48,000 | total | 675 | 914 | 1726 | 0.023% | 0.000% |" in lat,
    "DAQP solve 62 us": "| `ts_qp_untrained_policy` | 48,000 | QP solve | 62 |" in lat,
    "OSQP solve 1,034 us": "| `field_qp_osqp` | 62,711 | QP solve | 1034 |" in lat,
}
for k, v in checks.items():
    print("OK      " if v else "MISMATCH", k)
print("all README numbers traced:", all(checks.values()))
sys.exit(0 if all(checks.values()) else 1)
