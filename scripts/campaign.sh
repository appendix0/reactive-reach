#!/usr/bin/env bash
# The comparison campaign, one phase at a time. Every phase writes under $OUT and is
# safe to re-run: finished runs (done.json / summary.json) are skipped.
#
#   scripts/campaign.sh train     3 learned arms x $SEEDS, $STEPS decisions each, 3 runs side by side
#   scripts/campaign.sh final     trained policies + Field-QP on the $EPISODES seeded scenes
#   scripts/campaign.sh traps     the frozen trap set (tier 3)
#   scripts/campaign.sh robust    push / fast target / actuator delay (tier 4)
#   scripts/campaign.sh report    tables and figures
#
# Do not start `train` before the preregistration is sealed and /preflight says GO.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
OUT=${OUT:-runs/campaign}
STEPS=${STEPS:-100000}          # policy decisions per run = 400k control ticks
SEEDS=${SEEDS:-"0 1 2"}
EPISODES=${EPISODES:-200}
EVAL_EVERY=${EVAL_EVERY:-5000}
EVAL_EPISODES=${EVAL_EPISODES:-30}
CORES=(${CORES:-0 1 2})
TRAPS=${TRAPS:-scenes/traps_v1.json}
ARMS=(e2e ts_dls ts_qp)

rollout() {   # rollout <core> <arm> <policy> <outdir> [extra args...]
  local core=$1 arm=$2 policy=$3 dir=$4; shift 4
  [ -f "$dir/summary.json" ] && return 0
  taskset -c "$core" "$PY" scripts/rollout.py --arm "$arm" --policy "$policy" --out "$dir" "$@" > "$dir.log" 2>&1
}

each_policy() {   # each_policy <subdir> [extra rollout args...]: every trained policy, 3 at a time, then Field-QP
  local sub=$1; shift
  for seed in $SEEDS; do
    local i=0
    for arm in "${ARMS[@]}"; do
      mkdir -p "$OUT/$sub/$arm"
      rollout "${CORES[$i]}" "$arm" "$OUT/$arm/s$seed/model.zip" "$OUT/$sub/$arm/s$seed" "$@" &
      i=$((i + 1))
    done
    wait
  done
  mkdir -p "$OUT/$sub/field_qp"
  rollout "${CORES[0]}" ts_qp field "$OUT/$sub/field_qp/s0" "$@"
}

case "${1:?phase}" in
  train)
    for seed in $SEEDS; do
      i=0
      for arm in "${ARMS[@]}"; do
        dir="$OUT/$arm/s$seed"
        if [ ! -f "$dir/done.json" ]; then
          mkdir -p "$dir"
          taskset -c "${CORES[$i]}" "$PY" scripts/train.py --arm "$arm" --seed "$seed" --steps "$STEPS" \
            --eval-every "$EVAL_EVERY" --eval-episodes "$EVAL_EPISODES" ${TRAIN_EXTRA:-} --out "$dir" > "$dir/train.log" 2>&1 &
        fi
        i=$((i + 1))
      done
      wait
    done ;;
  final)  each_policy final --episodes "$EPISODES" ;;
  traps)  each_policy traps --scenes "$TRAPS" ;;
  robust)
    each_policy robust_push   --episodes "$EPISODES" --set push_force=30
    each_policy robust_fast   --episodes "$EPISODES" --set target_speed_override=0.3
    each_policy robust_delay  --episodes "$EPISODES" --set delay_steps=2 ;;
  report) "$PY" analysis/report.py --campaign "$OUT" --out "results/$(basename "$OUT")" ;;
  *) echo "unknown phase $1" >&2; exit 2 ;;
esac
