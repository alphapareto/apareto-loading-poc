#!/usr/bin/env bash
# A subset of LiveCodeBench v6 at one budget: one seed, one GPU. runners/lcb/run.sh with a problem list and --budget.
#
#   bash runners/lcb/run_subset.sh <budget> <seed> [device] [problems.json]
#   e.g.  bash runners/lcb/run_subset.sh 3482 42 0            # the 24 problems of runners/lcb/flip24.json at 34%
#
# Boots scripts/serve.py --profile ${PROFILE:-code} -- --budget <budget>, runs lighteval on the listed problems only
# (runners/lcb/subset_task.py: lighteval's own task with a filter on the problem id), then stops the server.
# Everything lands in $APARETO_HOME/results/lcb/<tag>/ and the server's $APARETO_HOME/results/<tag>_server_* files;
# the tag is lcb_<list name>_b<budget>_s<seed>_<UTC time>, with _<profile> after the list name when PROFILE is
# set. runners/lcb/summarize_subset.py reads them.
#
#   PROFILE=code-8gb-q4int              the serving profile (config/profiles.json; default code)
#   SERVER_ARGS='--gpu-experts 3600'   further options for scripts/serve.py after `--`
#   CPUS=0-3                           the cores this run's server may use (budget_study.sh splits the machine per GPU)
set -uo pipefail
USAGE="usage: run_subset.sh <budget> <seed> [device] [problems.json]"
BUDGET="${1:?$USAGE}"; SEED="${2:?$USAGE}"; DEVICE="${3:-0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LCB_PROBLEMS="$(readlink -f "${4:-$HERE/flip24.json}")"; export LCB_PROBLEMS
ROOT="$(cd "$HERE/../.." && pwd)"; PORT=$((8000 + DEVICE))
cd "$ROOT" || exit 1
. scripts/local_env.sh
LIGHTEVAL="$APARETO_HOME/venv-lcb/bin/lighteval"; PY="$APARETO_HOME/venv/bin/python"
[ -x "$LIGHTEVAL" ] || { echo "run runners/lcb/install.sh first"; exit 1; }
NAME="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$LCB_PROBLEMS")" || exit 1

# A run with PROFILE set carries it in its tag (lcb_<list>_<profile>_b<budget>_s<seed>_<time>).
TAG="lcb_${NAME}${PROFILE:+_$PROFILE}_b${BUDGET}_s${SEED}_$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$APARETO_HOME/results/lcb/$TAG"; mkdir -p "$(dirname "$OUT")"; mkdir "$OUT" || exit 1
STAG="${TAG}_server"; READY="$APARETO_HOME/results/${STAG}_ready.json"
echo "RUN_START $TAG profile=${PROFILE:-code} device=$DEVICE port=$PORT $(date -Is)"

# shellcheck disable=SC2086
${CPUS:+taskset -c "$CPUS"} "$PY" scripts/serve.py --profile "${PROFILE:-code}" --device "$DEVICE" --port "$PORT" \
    --tag "$STAG" -- --budget "$BUDGET" ${SERVER_ARGS:-} > "$OUT/server_stdout.log" 2>&1 &
SRV=$!
stop_server() {
  if kill -0 "$SRV" 2>/dev/null; then
    kill -TERM "$SRV"
    for _ in $(seq 1 90); do kill -0 "$SRV" 2>/dev/null || break; sleep 2; done
    kill -0 "$SRV" 2>/dev/null && kill -9 "$SRV"
  fi
}
trap stop_server EXIT; trap 'exit 143' INT TERM

for _ in $(seq 1 600); do
  [ -s "$READY" ] && break
  kill -0 "$SRV" 2>/dev/null || { echo "FATAL: server exited during boot"; tail -20 "$OUT/server_stdout.log"; exit 1; }
  sleep 5
done
[ -s "$READY" ] || { echo "FATAL: server not ready"; exit 1; }
echo "SERVER READY"
CONC="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("max_num_seqs", 1))' "$READY")"

sed -e "s|@SERVED_MODEL_NAME@|qwen3.6-35b|" -e "s|@BASE_URL@|http://127.0.0.1:${PORT}/v1|" \
    -e "s|@CONCURRENT_REQUESTS@|${CONC}|" -e "s|@SEED@|${SEED}|" -e "s|@CACHE_DIR@|${OUT}/lighteval_cache|" \
    "$HERE/litellm_config.template.yaml" > "$OUT/litellm_config.yaml"

# From the run's own directory, as in run.sh: litellm keeps its response cache in the working directory.
cd "$OUT" || exit 1
"$LIGHTEVAL" endpoint litellm "$OUT/litellm_config.yaml" "lcbsub:codegeneration_v6|0" \
    --custom-tasks "$HERE/subset_task.py" --output-dir "$OUT" --save-details 2>&1 | tee "$OUT/lighteval.log"
rc=${PIPESTATUS[0]}
echo "RUN_END $TAG lighteval rc=$rc $(date -Is)"
exit "$rc"
