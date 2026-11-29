#!/usr/bin/env bash
# Re-score one published run with lighteval, without a server or a GPU:
#
#   bash runners/lcb/rescore.sh results/lcb_v6/generations/b3482_s42.parquet [work dir]
#
# The file holds the model's reasoning and answer for every problem of one run (results/lcb_v6/README.md).
# lighteval reads them in place of generating, fetches LiveCodeBench's tests itself and scores as in the original
# run. Needs the harness (runners/lcb/install.sh). The work directory (default: a new one under
# $APARETO_HOME/results/rescore) receives lighteval's log, results and details; an existing one is refused.
#
# A run of the 24-problem subset (flip24_*) is recognised by its name and scored with the subset task.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$(dirname "$HERE")")"
[ $# -ge 1 ] || { sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 2; }
GEN="$(readlink -f "$1")"; NAME="$(basename "$GEN" .parquet)"
[ -s "$GEN" ] || { echo "no such generations file: $1"; exit 1; }
# shellcheck disable=SC1091
. "$ROOT/scripts/local_env.sh"
BIN="$APARETO_HOME/venv-lcb/bin"
[ -x "$BIN/lighteval" ] || { echo "the harness is not installed: bash runners/lcb/install.sh"; exit 1; }
WORK="${2:-$APARETO_HOME/results/rescore/${NAME}_$(date -u +%Y%m%dT%H%M%SZ)}"
[ -e "$WORK" ] && { echo "refusing an existing work directory: $WORK"; exit 1; }
mkdir -p "$WORK"; WORK="$(readlink -f "$WORK")"
SEED="${NAME##*_s}"
TASK="lcb:codegeneration_v6|0"; CUSTOM=()
if [[ "$NAME" == flip24_* ]]; then
  TASK="lcbsub:codegeneration_v6|0"; CUSTOM=(--custom-tasks "$HERE/subset_task.py")
  LCB_PROBLEMS="$HERE/flip24.json"; export LCB_PROBLEMS
fi
# Port 9 is closed: a problem missing from the file fails the run instead of being generated.
sed -e "s|@SERVED_MODEL_NAME@|qwen3.6-35b|" -e "s|@BASE_URL@|http://127.0.0.1:9/v1|" -e "s|@CONCURRENT_REQUESTS@|1|" \
    -e "s|@SEED@|${SEED}|" -e "s|@CACHE_DIR@|${WORK}/lighteval_cache|" "$HERE/litellm_config.template.yaml" > "$WORK/litellm_config.yaml"
# lighteval files a run's generations under a hash of its whole model configuration (the cache directory's path
# included) and of the task: ask lighteval itself where it will look, and put the file there.
DEST="$(cd "$WORK" && "$BIN/python" - "$WORK/litellm_config.yaml" "$TASK" "${CUSTOM[1]:-}" <<'PY'
import sys
from lighteval.models.endpoints.litellm_model import LiteLLMModelConfig
from lighteval.tasks.registry import Registry
from lighteval.tasks.requests import SamplingMethod
from lighteval.utils.cache_management import SampleCache
config, task, custom = sys.argv[1], sys.argv[2], sys.argv[3] or None
cache = SampleCache(LiteLLMModelConfig.from_path(config))
cache._init_registry(Registry(tasks=task, custom_tasks=custom))
print(cache.get_cache_path(cache.get_task_id(task, SamplingMethod.GENERATIVE)))
PY
)"
mkdir -p "$(dirname "$DEST")"; cp "$GEN" "$DEST"
cd "$WORK"
"$BIN/lighteval" endpoint litellm "$WORK/litellm_config.yaml" "$TASK" "${CUSTOM[@]}" --output-dir "$WORK" --save-details \
    > "$WORK/lighteval.log" 2>&1 || { echo "lighteval failed; see $WORK/lighteval.log"; tail -5 "$WORK/lighteval.log"; exit 1; }
sed 's/\x1b\[[0-9;]*m//g' "$WORK/lighteval.log" | grep -E "samples are cached|codegen_pass" | cut -c1-160
echo "details in $WORK"
