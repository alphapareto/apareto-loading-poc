#!/usr/bin/env bash
# The budget study of docs/RESULTS.md: a problem list at several budgets and seeds, one run each, over the listed GPUs.
#
#   DEVICES="0 1" bash runners/lcb/budget_study.sh
#
#   BUDGETS="2970 3482 4301 5018 5734 6451"   seats kept per request (29% to 63% of 10,240); the default
#   SEEDS="42 1234 4158"                      the default
#   LCB_PROBLEMS=runners/lcb/flip24.json      the problem list; the default
#
# Each GPU takes the next (budget, seed) from one queue, on an equal share of the machine's cores, through
# runners/lcb/run_subset.sh: 18 runs of about 3 hours each with the defaults. A failed run is reported and the
# queue goes on. Afterwards:
#   ~/.apareto/venv-lcb/bin/python runners/lcb/summarize_subset.py ~/.apareto/results/lcb/lcb_flip24_b*
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
read -r -a DEVICES <<< "${DEVICES:-0}"
PROBLEMS="${LCB_PROBLEMS:-$HERE/flip24.json}"
QUEUE="$(mktemp)"; trap 'rm -f "$QUEUE" "$QUEUE.lock"' EXIT
for s in ${SEEDS:-42 1234 4158}; do for b in ${BUDGETS:-2970 3482 4301 5018 5734 6451}; do echo "$b $s"; done; done > "$QUEUE"
mapfile -t CORES < <(python3 -c 'import os; print("\n".join(map(str, sorted(os.sched_getaffinity(0)))))')
per=$(( ${#CORES[@]} / ${#DEVICES[@]} ))

take() {   # pop the queue's first line
  flock "$QUEUE.lock" sh -c 'head -n 1 "$1"; sed -i 1d "$1"' sh "$QUEUE"
}
pids=()
for i in "${!DEVICES[@]}"; do
  d=${DEVICES[$i]}
  cpus=$(IFS=,; echo "${CORES[*]:$((i * per)):$per}")
  ( failed=0
    while line="$(take)"; [ -n "$line" ]; do
      read -r b s <<< "$line"
      CPUS="$cpus" bash "$HERE/run_subset.sh" "$b" "$s" "$d" "$PROBLEMS" || { echo "FAILED budget=$b seed=$s device=$d"; failed=1; }
    done
    exit $failed ) &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
