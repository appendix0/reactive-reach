"""Timing noise floor of this host: a fixed small workload timed many times.

The spread of these times is what the machine adds to any per-tick measurement
(scheduler, other tenants, frequency scaling). Report it next to latency results.

    taskset -c 3 python bench/noise_floor.py --out runs/latency/<host>/noise_floor.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import provenance  # noqa: E402
from envs.config import Config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=200_000)
    args = ap.parse_args()
    a = np.random.default_rng(0).normal(size=(8, 8))
    a = a @ a.T + 8 * np.eye(8)
    b = np.ones(8)
    for _ in range(1000):
        np.linalg.solve(a, b)
    t = np.empty(args.samples)
    for i in range(args.samples):
        t0 = time.perf_counter()
        np.linalg.solve(a, b)
        t[i] = time.perf_counter() - t0
    us = t * 1e6
    result = dict(workload="numpy.linalg.solve 8x8", samples=args.samples,
                  p50_us=float(np.percentile(us, 50)), p99_us=float(np.percentile(us, 99)),
                  p999_us=float(np.percentile(us, 99.9)), max_us=float(us.max()),
                  over_100us=int((us > 100).sum()), over_1ms=int((us > 1000).sum()),
                  meta=provenance(Config()))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "meta"}, indent=1))


if __name__ == "__main__":
    main()
