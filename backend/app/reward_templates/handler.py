# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""RLVR custom-reward Lambda handler.

SageMaker's serverless RLVR loop invokes this Lambda once per rollout batch to
score each model response against its verifiable target. Contract (authoritative,
from model-customize-evaluation-preset-custom-scorers.html):

  input : {"batch": [{"id": str, "messages": [...], "reference_answer": {...}}]}
          - `messages` is the rollout conversation (the model's response is the
            last assistant turn).
          - `reference_answer` is the dataset row's reward_model.ground_truth
            (our VERL ground_truth arrives here).
  output: {"statusCode": 200, "body": json([
             {"id": str, "aggregate_reward_score": float,
              "metrics_list": [{"name": str, "value": float, "type": "reward"}]}
          ])}

The user's reward logic is in user_reward.py as `reward(response, ground_truth)
-> float` (generated from the snippet authored in the UI). It runs through the
SAME sandbox as the platform's dry run (POST /api/reward-functions/try):
sandbox_runner.py ships in this zip and executes the snippet in a short-lived
child interpreter with restricted builtins, the import allowlist, a wall-clock
limit and a memory cap - never in this Lambda's own process, where it would hold
the function's AWS credentials. `scoring` (eval.py's extraction + metrics) is
importable by that snippet through the sandbox's facade. One raising row scores
0.0 and is logged, so one bad row can never crash the GRPO loop (which would fail
the whole - billable - training job); a snippet that cannot LOAD, or a batch that
runs past its time limit, raises so the failure is loud and immediate rather than
a silent run on zero rewards.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger()
logger.setLevel(logging.INFO)

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:  # sandbox_runner.py and scoring.py ship beside this file
    sys.path.insert(0, str(_HERE))
import sandbox_runner  # noqa: E402

_SNIPPET_PATH = _HERE / "user_reward.py"
# Under the Lambda's own 60 s timeout; the loop invokes once per rollout batch.
_BATCH_TIMEOUT_SEC = float(os.environ.get("SLM_REWARD_TIMEOUT_SEC", "50"))


def _snippet() -> str:
    return _SNIPPET_PATH.read_text(encoding="utf-8")


def _response_text(messages) -> str:
    """The model's response = the content of the last assistant turn (VERL puts
    the rollout completion there). Falls back to the last turn's content."""
    if not isinstance(messages, list) or not messages:
        return ""
    for turn in reversed(messages):
        if isinstance(turn, dict) and turn.get("role") == "assistant":
            return str(turn.get("content", "") or "")
    last = messages[-1]
    return str(last.get("content", "") or "") if isinstance(last, dict) else str(last)


def _ground_truth(reference_answer) -> str:
    """Our VERL ground_truth comes through `reference_answer`. It's usually a bare
    string, but tolerate {"ground_truth": ...} / {"answer": ...} wrappers."""
    if isinstance(reference_answer, dict):
        for k in ("ground_truth", "answer", "value", "target"):
            if k in reference_answer:
                return str(reference_answer[k] or "")
        return json.dumps(reference_answer)
    return str(reference_answer if reference_answer is not None else "")


def _extract_batch(event):
    """Normalise the envelope shapes the RLVR loop may send into a flat list of
    per-row score items.

    Observed on a real GRPO job (qwen3-1.7b): the loop invokes the Lambda with the
    batch as a BARE JSON LIST (event == [{id, messages, reference_answer}, …]), NOT
    the {"batch": [...]} envelope the preset-scorer docs describe. The deploy-time
    validation invoke used the {"batch": …} shape, so this mismatch only surfaced
    once GRPO actually called it — and it crashed every reward call with
    'list' object has no attribute 'get'. Accept both (plus a few common wrappers)
    so an envelope quirk can never crash the — billable — training loop."""
    if event is None:
        return []
    if isinstance(event, list):
        return event
    if isinstance(event, dict):
        for key in ("batch", "records", "instances", "inputs", "items"):
            v = event.get(key)
            if isinstance(v, list):
                return v
        # A single un-wrapped row → score it alone.
        if "messages" in event or "id" in event:
            return [event]
    return []


def _row(rid, val: float) -> dict:
    if val != val or val in (float("inf"), float("-inf")):  # NaN/inf guard
        val = 0.0
    val = max(0.0, min(1.0, float(val)))
    return {
        "id": rid,
        "aggregate_reward_score": val,
        "metrics_list": [{"name": "custom_reward", "value": val, "type": "reward"}],
    }


def _timeout(context) -> float:
    """The batch's wall-clock budget: the configured limit, or what is left of
    the invocation minus a margin for the reply."""
    budget = _BATCH_TIMEOUT_SEC
    try:
        remaining = context.get_remaining_time_in_millis() / 1000.0 - 5.0
        if remaining > 0:
            budget = min(budget, remaining)
    except Exception:  # noqa: BLE001 - no context (deploy-time validation, tests)
        pass
    return max(1.0, budget)


def handler(event, context):  # noqa: ANN001 — Lambda signature
    items = [it for it in _extract_batch(event) if isinstance(it, dict)]
    pairs = [(_response_text(it.get("messages")), _ground_truth(it.get("reference_answer"))) for it in items]
    res = sandbox_runner.run_snippet(_snippet(), pairs, timeout=_timeout(context))
    if res.load_error:
        raise RuntimeError(f"the reward snippet could not run: {res.load_error}")
    if res.timed_out:
        raise RuntimeError(f"the reward snippet ran past its {_timeout(context):.0f} s limit for a batch of {len(pairs)}")
    results = []
    for it, out in zip(items, res.results):
        rid = it.get("id")
        if "error" in out:
            logger.warning("reward() raised for id=%s: %s", rid, out["error"])
            results.append(_row(rid, 0.0))
        else:
            results.append(_row(rid, out.get("score", 0.0)))
    return {"statusCode": 200, "body": json.dumps(results)}
