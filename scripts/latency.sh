#!/usr/bin/env bash
# Per-tick latency of the constraint layer on whole 7-DoF rollouts (BLUEPRINT 8, core tier),
# plus the QP scaling sweeps (tier 2). Needs no trained policy and no campaign.
# Run on an otherwise idle machine; everything is pinned to one core.
# policy_repeat=1 here so that every timed tick carries the policy call as well as the QP:
# the worst tick of the 25 Hz design, measured on all ticks.
#
#   CORE=3 scripts/latency.sh            # writes runs/latency/<host>/ and bench/results/scaling_<host>_<date>/
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
CORE=${CORE:-3}
HOST=${HOST_TAG:-$(uname -m)_$(hostname -s)}
OUT=${OUT:-runs/latency/$HOST}
EPISODES=${EPISODES:-300}
mkdir -p "$OUT"

taskset -c "$CORE" "$PY" bench/noise_floor.py --out "$OUT/noise_floor.json"

# class 1: Field-QP controller step (no network), one run per solver
for solver in daqp quadprog osqp; do
  taskset -c "$CORE" "$PY" scripts/rollout.py --arm ts_qp --policy field --episodes "$EPISODES" \
    --set solver=$solver --set policy_repeat=1 --out "$OUT/field_qp_$solver" > "$OUT/field_qp_$solver.log" 2>&1
done

# class 2: TS-QP end-to-end step with a policy network in the loop (untrained weights:
# inference cost does not depend on them); E2E and TS-DLS for the cost without a QP
for arm in ts_qp ts_dls e2e; do
  taskset -c "$CORE" "$PY" scripts/rollout.py --arm "$arm" --policy untrained --episodes 60 \
    --set policy_repeat=1 --out "$OUT/${arm}_untrained_policy" > "$OUT/${arm}_untrained_policy.log" 2>&1
done

# class 3: synthetic-chain scaling
taskset -c "$CORE" "$PY" bench/chains.py --out "bench/results/scaling_${HOST}_$(date +%Y%m%d)" \
  > "$OUT/scaling.log" 2>&1

"$PY" analysis/report.py --latency "$OUT" --scaling "bench/results/scaling_${HOST}_$(date +%Y%m%d)" \
  --out "results/latency_$HOST" --title "Constraint-layer latency on $HOST"
