"""lighteval custom task: LiveCodeBench v6 restricted to the problems listed in $LCB_PROBLEMS.

    LCB_PROBLEMS=runners/lcb/flip24.json lighteval endpoint litellm cfg.yaml "lcbsub:codegeneration_v6|0" \
        --custom-tasks runners/lcb/subset_task.py

$LCB_PROBLEMS is a JSON file with "question_ids". Everything else (prompt, metric, generation size) is lighteval's
own lcb:codegeneration_v6 task, imported unchanged, so a problem gets the same prompt as in the full run.
runners/lcb/run_subset.sh is the caller.
"""
import json
import os

from lighteval.metrics.metrics import Metrics
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.tasks.lcb.main import lcb_codegeneration_prompt_fn

IDS = frozenset(json.load(open(os.environ['LCB_PROBLEMS']))['question_ids'])


def listed(line):
    return line['question_id'] in IDS


TASKS_TABLE = [LightevalTaskConfig(
    name='lcbsub:codegeneration_v6', prompt_function=lcb_codegeneration_prompt_fn,
    hf_repo='lighteval/code_generation_lite', hf_subset='v6', hf_avail_splits=['test'], evaluation_splits=['test'],
    hf_filter=listed, generation_size=32768, metrics=[Metrics.lcb_codegen_metric], stop_sequence=[], version=0)]
